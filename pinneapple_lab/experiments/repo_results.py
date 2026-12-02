"""Results already produced in this repository, imported into the lab as validated runs and datasets.

Each source reads the artefacts a repository script wrote (benchmarks/_out, examples/*/results, ...), re-checks
them against their reference (exact solution, published value, solver baseline), and records metrics, figures and
datasets, so the lab database also holds the long runs that are too expensive to repeat on every sweep. The
scripts that produced the artefacts are snapshotted with each run (``code_files``).

    python -m pinneapple_lab sweep repo_results -g source=burgers_pinn,fin_inverse_2d,fin_inverse_3d,...

More sources (electric machines, electromagnetics, aero, rover, forecasting, design apps) live in
``repo_sources``, which also states what each check kind means for the curation.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from ..spec import Experiment, register
from . import repo_sources

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

SOURCES = {
    "burgers_pinn": "PINN for viscous Burgers (nu = 0.01) vs the exact Cole-Hopf solution",
    "fin_inverse_2d": "PINN inverse problem: heat-transfer coefficient of a plate from 8 noisy sensors",
    "fin_inverse_3d": "PINN inverse problem: heat-transfer coefficient of a 3D block from sensors",
    "lbm_strouhal": "Lattice-Boltzmann vortex shedding: Strouhal numbers vs the published cylinder value",
    "meshgraphnet": "MeshGraphNet rollouts (synthetic diffusion, DeepMind cylinder flow) vs frozen baseline",
    "concorde_aoa": "LBM-LES slender delta wing (parametric Concorde stand-in): CL/CD/CM vs angle of attack",
    "bh_forecast": "U-Net forecast of black-hole accretion flows: lead-time skill vs persistence",
    "heatsink_surrogate": "Heat-sink sizer surrogate (landing page): thermal resistance and pressure drop on held-out "
                          "designs, forced and natural convection",
    "airfoil_surrogate": "Airfoil surrogates trained on OpenFOAM (aircraft design optimizer): MLP and MeshGraphNet, "
                         "Cl / Cd / Cm on held-out shapes",
    "ahmed_body": "Ahmed body (25 deg slant) in OpenFOAM with a moving road: drag against the wind-tunnel value, "
                  "skin pressure, streamlines and wake renders",
}

_SCRIPTS = {
    "burgers_pinn": ["examples/benchmark_suite/03_pinn_burgers_full_pipeline.py"],
    "fin_inverse_2d": ["examples/use_cases/fin_convection_inverse/plate_2d.py",
                       "pinneapple_simulation/numerical_solvers/heat_fv_reference.py"],
    "fin_inverse_3d": ["examples/use_cases/fin_convection_inverse/block_3d.py"],
    "lbm_strouhal": ["benchmarks/lbm_vortex_shedding.py"],
    "meshgraphnet": ["examples/meshgraphnet/01_synthetic_diffusion.py",
                     "examples/meshgraphnet/02_cylinder_flow_deepmind.py"],
    "concorde_aoa": ["examples/use_cases/concorde_high_aoa/concorde_high_aoa_pipeline.py"],
    "bh_forecast": ["examples/black_hole_weather/evaluate.py"],
    "heatsink_surrogate": ["apps/heatsink_sizer/heatsink_sizer/surrogate.py", "apps/heatsink_sizer/heatsink_sizer/sizer.py"],
    "airfoil_surrogate": ["pinneapple_design/aero/optimize.py"],
    "ahmed_body": ["examples/studio/02_ahmed_body_cfd.py"],
}


def _p(rel: str) -> str:
    return os.path.join(_REPO, rel)


def _json(rel: str):
    with open(_p(rel)) as f:
        return json.load(f)


def _figures(ctx, pattern: str, prefix: str = "") -> None:
    for f in sorted(glob.glob(_p(pattern))):
        ctx.figure_file(f, prefix + os.path.basename(f))


def _burgers(ctx):
    from pinneapple_physics.closed_form.burgers import burgers_sine_exact
    d = "data/artifacts/examples/burgers_pinn/"
    u, x, t = (np.load(_p(d + n)) for n in ("u_pred.npy", "x_grid.npy", "t_grid.npy"))
    nu = 0.01
    X, T = np.meshgrid(x, t)                                  # u_pred is [t, x], as the script saves it
    ue = burgers_sine_exact(X, T, nu).astype(np.float32)
    rel = float(np.linalg.norm(u - ue) / np.linalg.norm(ue))
    hist = _json(d + "training_history.json")
    for k, v in hist.items():
        ctx.metric(f"final_loss_{k}", v[-1])
    ctx.metric("rel_l2_vs_exact", rel)
    ctx.metric("max_abs_error", float(np.abs(u - ue).max()))
    ctx.check("rel_l2_vs_exact", value=rel, max=0.1, detail="exact Cole-Hopf solution, nu = 0.01")
    ds = ctx.dataset("fields", description="Burgers u(t, x): PINN prediction and exact solution",
                     units={"x": "-", "t": "-", "u": "-"})
    ds.add(x=x, t=t, u_pred=u, u_exact=ue, nu=nu, model="pinn_mlp", source="burgers_pinn")
    _plot_pair(ctx, "burgers_pinn_vs_exact", u, ue, extent=[x[0], x[-1], t[0], t[-1]], xlabel="x", ylabel="t",
               cmap="RdBu_r", title=("PINN", "exact (Cole-Hopf)"))
    ctx.figure_file(_p(d + "burgers_pinn_results.png"))


def _fin(ctx, dim: str):
    d = f"examples/use_cases/fin_convection_inverse/results/{dim}/"
    s = _json(d + "summary.json")
    h_true = s["setup"]["h_true_W_m2K"]
    h = s["h_pinn"]["mean"]
    ctx.input("setup", s["setup"])
    ctx.metric("h_true", h_true)
    ctx.metric("h_pinn_mean", h)
    ctx.metric("h_pinn_std", s["h_pinn"]["std"])
    ctx.metric("h_fv_fit_mean", s["h_fv_fit"]["mean"])
    ctx.metric("h_initial_guess", s["setup"].get("h_initial_guess"))
    ctx.metric("max_field_error_C", s["max_field_error_C"])
    ctx.metric("source_seconds", s.get("seconds"))
    ctx.check("h_fv_refit", value=s["h_fv_fit"]["mean"], reference=h_true, rtol=0.05,
              detail="h from re-running the finite-volume model against the sensors")
    ctx.check("h_trainable", value=h, reference=h_true, rtol=0.1,
              detail="the network's own h; the README documents -7 % in 3D (weak flux constraint)")
    ctx.check("field_error", value=s["max_field_error_C"], max=2.0, detail="max |T_pinn - T_fv| in C")
    ref = np.load(_p(d + "field_reference.npy"))
    ds = ctx.dataset(f"temperature_fields_{dim}", description=f"{dim} temperature field: finite-volume reference and "
                     "PINN reconstructions from noisy sensors (one per noise draw)", units={"T": "C", "h": "W/m2K"})
    for i, f in enumerate(sorted(glob.glob(_p(d + "field_pinn_*.npy")))):
        run = s["runs"][i] if i < len(s.get("runs", [])) else {}
        ds.add(T_pinn=np.load(f), T_reference=ref, draw=i, h_pinn=float(run.get("h_pinn", np.nan)),
               h_true=h_true, case=s["case"])
    _figures(ctx, d + "*.png")


def _lbm(ctx):
    rows = []
    for f in sorted(glob.glob(_p("benchmarks/_out/lbm_vortex_shedding_*.json"))):
        r = json.load(open(f))
        tag = os.path.basename(f)[len("lbm_vortex_shedding_"):-5]
        rows.append((tag, r))
        ctx.metric(f"St_{tag}", r["St"])
        if r.get("reference_St"):
            ctx.check(f"St_{tag}", value=r["St"], reference=r["reference_St"], rtol=0.2,
                      detail=f"Re {r['Re']:g}, D = {r['length_scale_lattice']:g} cells; reference St 0.1647")
        else:
            ctx.check(f"St_{tag}_bluff_body_range", passed=0.12 <= r["St"] <= 0.25, detail=r.get("reference_note", ""))
    ds = ctx.dataset("strouhal", description="LBM vortex-shedding runs: Strouhal number, set-up and probe amplitude")
    for tag, r in rows:
        ds.add(case=r["case"], tag=tag, Re=float(r["Re"]), St=float(r["St"]),
               St_reference=float(r["reference_St"]) if r.get("reference_St") else None,
               length_scale_cells=float(r["length_scale_lattice"]), u_in=float(r["u_in"]),
               steps=int(r["steps"]), periods=float(r["periods_analysed"]),
               probe_uy_amplitude=float(r["probe_uy_amplitude"]))


def _mgn(ctx):
    sets = {"synthetic_diffusion": _json("examples/meshgraphnet/_out/synthetic_diffusion.json"),
            "cylinder_flow": _json("examples/meshgraphnet/_out/cylinder_flow/metrics.json")}
    ds = ctx.dataset("rollout_scores", description="MeshGraphNet rollout and one-step RMSE vs the frozen-initial-"
                     "condition baseline")
    for k, m in sets.items():
        ctx.metric(f"{k}_rollout_rmse", m["rollout_rmse"])
        ctx.metric(f"{k}_baseline_rmse", m["frozen_ic_baseline_rmse"])
        ctx.check(f"{k}_beats_baseline", value=m["rollout_rmse"], max=m["frozen_ic_baseline_rmse"])
        ds.add(case=k, rollout_rmse=m["rollout_rmse"], one_step_rmse=m["one_step_rmse"],
               baseline_rmse=m["frozen_ic_baseline_rmse"], n_steps=int(m["n_steps"]))
    _figures(ctx, "examples/meshgraphnet/_out/cylinder_flow/*.png")


def _concorde(ctx):
    m = _json("examples/use_cases/concorde_high_aoa/outputs/metrics.json")
    ctx.input("geometry", m["geometry"])
    ctx.input("lbm_config", m["lbm_config"])
    sweep = sorted(m["aoa_sweep"], key=lambda r: r["aoa_deg"])
    a = np.array([r["aoa_deg"] for r in sweep])
    cl = np.array([r["CL"] for r in sweep])
    slope = float(np.polyfit(np.radians(a), cl, 1)[0])
    v = m["validation"]
    ref = np.interp(a, v["reference_alpha_deg"], v["reference_CL"])
    ctx.metric("CL_slope_per_rad", slope)
    ctx.metric("CL_max", float(cl.max()))
    ctx.metric("CL_rms_vs_polhamus", float(np.sqrt(np.mean((cl - ref) ** 2))))
    ctx.check("lift_increases_with_aoa", passed=bool(np.all(np.diff(cl) > -0.02)))
    ctx.check("CL_within_polhamus_band", value=float(np.sqrt(np.mean((cl - ref) ** 2))), max=0.5,
              detail="low-fidelity cross-check vs the Polhamus slender-wing theory, not test data", kind="physics")
    ds = ctx.dataset("polar", description="LBM-LES aerodynamic coefficients vs angle of attack (Re 300, coarse)")
    for r, rcl in zip(sweep, ref, strict=True):
        ds.add(aoa_deg=r["aoa_deg"], CL=r["CL"], CD=r["CD"], CM=r["CM"], CY=r["CY"], Cp_min=r["Cp_min"],
               Cp_max=r["Cp_max"], enstrophy=r.get("enstrophy"), CL_polhamus=float(rcl))
    _figures(ctx, "examples/use_cases/concorde_high_aoa/outputs/*.png")


def _bh(ctx):
    ds = ctx.dataset("lead_time_skill", description="Mean absolute error vs lead time of the black-hole flow "
                     "forecasters and of persistence, in and out of distribution")
    for f in sorted(glob.glob(_p("examples/black_hole_weather/results/one_*.json"))):
        r = json.load(open(f))
        tag = os.path.basename(f)[4:-5]
        sc = r["scores"]
        mae, pers = np.asarray(sc["mae"]), np.asarray(sc["persistence"])
        lead = np.asarray(r["lead"], dtype=float)
        ctx.metric(f"{tag}_one_block_mae", r["one_block_mae"])
        ctx.metric(f"{tag}_one_block_persistence", r["one_block_persistence"])
        ctx.metric(f"{tag}_horizon_beats_persistence", r["horizon_mean"]["beats_persistence"])
        # the mass budget is the check that needs no truth: the solver's own per-frame rate is in the file, and the
        # lead at which the forecaster first breaks it is recorded per rollout. Recorded as a metric, not a pass/fail:
        # the faithful port is expected to break it (that is the finding), and the lab should report the number
        # rather than turn a documented negative result into a threshold nobody set.
        if "mass_rate_max" in r:
            ctx.metric(f"{tag}_mass_rate_solver", float(r["mass_rate_max"]))
        viol = [v for v in r.get("mass_check_first_violation", []) if v is not None]
        if viol:
            ctx.metric(f"{tag}_mass_check_first_violation_median", float(np.median(viol)))
        if r.get("mass_check_first_violation"):
            ctx.metric(f"{tag}_mass_check_never_fires", float(len(r["mass_check_first_violation"]) - len(viol)))
        r2 = np.asarray(sc["r2"], dtype=float) if "r2" in sc else None    # older runs predate the column
        ds.add(model=tag.split("_")[0], test=r["test"], lead=lead, mae=mae, persistence=pers,
               climatology=np.asarray(sc["climatology"]), acc=np.asarray(sc["acc"]),
               horizon_beats_persistence=float(r["horizon_mean"]["beats_persistence"]),
               **({} if r2 is None else {"r2": r2}))
        if tag.startswith("res"):
            ctx.check(f"{tag}_beats_persistence_first_block", value=r["one_block_mae"],
                      max=r["one_block_persistence"])
    for f in ("interstellar_forecast.gif", "twin_forecast.gif", "interstellar_frame.png"):
        ctx.figure_file(_p("docs/assets/blackhole/" + f))
    _figures(ctx, "docs/assets/blackhole/*skill*.png")


def _heatsink(ctx):
    ds = ctx.dataset("held_out_error", description="Surrogate error on held-out heat-sink designs, per output")
    for mode in ("forced", "natural"):
        r = _json(f"apps/heatsink_sizer/artifacts/surrogate_{mode}_report.json")
        err = r["error"]
        for out, e in err["per_output"].items():
            key = "Rth" if out.startswith("thermal") else "dp"
            ctx.metric(f"{mode}_{key}_mean_abs_pct", e["mean_abs_pct"])
            ctx.metric(f"{mode}_{key}_p95_abs_pct", e["p95_abs_pct"])
            ctx.metric(f"{mode}_{key}_within_5pct", e["pct_within_5pct"])
            ctx.check(f"{mode}_{key}_mean_error_below_2pct", value=e["mean_abs_pct"], max=2.0,
                      detail=f"{err['n_test_designs']} {err['measured_on']}")
            ds.add(mode=mode, output=out, n_test=int(err["n_test_designs"]), mean_abs_pct=e["mean_abs_pct"],
                   p95_abs_pct=e["p95_abs_pct"], max_abs_pct=e["max_abs_pct"], pct_within_5pct=e["pct_within_5pct"])
    for f in sorted(glob.glob(_p("docs/assets/apps/0[12]-*.jpg"))):
        ctx.figure_file(f)


def _airfoil(ctx):
    m = _json("apps/aero_optimizer/model/surrogate.metrics.json")
    ctx.input("counts", m["counts"])
    ds = ctx.dataset("test_points", description="Held-out airfoil cases: OpenFOAM coefficients and surrogate "
                     "predictions", units={"alpha": "deg"})
    for model in ("mlp", "gnn"):
        for c in ("Cl", "Cd", "Cm"):
            ctx.metric(f"{model}_{c}_r2", m[f"{model}_test"][c]["r2"])
            ctx.metric(f"{model}_{c}_mae", m[f"{model}_test"][c]["mae"])
        ctx.check(f"{model}_Cd_r2", value=m[f"{model}_test"]["Cd"]["r2"], min=0.97,
                  detail=f"{m['counts']['test_shapes']} unseen shapes")
        for pt in m.get(f"{model}_test_points", []):
            ds.add(model=model, case=pt["id"], alpha=float(pt["alpha"]), true=np.asarray(pt["true"]),
                   pred=np.asarray(pt["pred"]))
    for f in ("13-aircraft-render-flight.jpg", "13-aircraft-render-streamlines.jpg", "13-aircraft-render-pressure.jpg",
              "13-aircraft-render-friction.jpg"):
        ctx.figure_file(_p("docs/assets/apps/" + f), f.replace("13-aircraft-", "airliner_"))
    ctx.figure_file(_p("docs/assets/studio/airliner-cp.jpg"), "airliner_openfoam_cp.jpg")


def _ahmed(ctx):
    c = _json("examples/studio/_out/ahmed/coefficients_medium.json")
    for k in ("CD", "CL", "CD_pressure", "CD_friction", "cells"):
        ctx.metric(k, c[k])
    ctx.check("drag_vs_wind_tunnel", value=c["CD"], reference=0.285, rtol=0.08,
              detail="Ahmed, Ramm & Faltin (1984), 25 deg slant: CD about 0.285", kind="reference")
    ctx.check("pressure_drag_dominates", value=c["CD_pressure"] / c["CD"], min=0.7, kind="physics")
    ds = ctx.dataset("coefficients", description="Ahmed body force coefficients (OpenFOAM, medium mesh)")
    ds.add(CD=c["CD"], CL=c["CL"], CD_pressure=c["CD_pressure"], CD_friction=c["CD_friction"], cells=int(c["cells"]),
           CD_measured=0.285)
    for f in ("streamlines.jpg", "cp.jpg", "wake_vorticity.jpg", "mid_plane_speed.jpg"):
        ctx.figure_file(_p("examples/studio/_out/ahmed/" + f), "ahmed_" + f)


def _plot_pair(ctx, name, a, b, *, extent, xlabel, ylabel, cmap, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
    lo, hi = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
    for k, (z, tt) in enumerate(zip((a, b), title, strict=True)):
        im = ax[k].imshow(z, origin="lower", aspect="auto", extent=extent, cmap=cmap, vmin=lo, vmax=hi)
        ax[k].set_title(tt)
        ax[k].set_xlabel(xlabel)
        ax[k].set_ylabel(ylabel)
    fig.colorbar(im, ax=ax[:2], shrink=0.9)
    im = ax[2].imshow(np.abs(a - b), origin="lower", aspect="auto", extent=extent, cmap="magma")
    ax[2].set_title("|error|")
    ax[2].set_xlabel(xlabel)
    fig.colorbar(im, ax=ax[2], shrink=0.9)
    ctx.figure(name, fig)


SOURCES.update(repo_sources.SOURCES)
_SCRIPTS.update(repo_sources.SCRIPTS)

_RUN = {"burgers_pinn": _burgers, "fin_inverse_2d": lambda c: _fin(c, "2d"), "fin_inverse_3d": lambda c: _fin(c, "3d"),
        "lbm_strouhal": _lbm, "meshgraphnet": _mgn, "concorde_aoa": _concorde, "bh_forecast": _bh,
        "heatsink_surrogate": _heatsink, "airfoil_surrogate": _airfoil, "ahmed_body": _ahmed, **repo_sources.RUN}


@register
class RepoResults(Experiment):
    name = "repo_results"
    version = "1"
    description = ("Results already produced by repository scripts (PINNs, inverse problems, LBM, MeshGraphNet, "
                   "black-hole forecasts, electric machines, electromagnetics, airfoil and airliner CFD, the lunar "
                   "rover, forecasting studies, design apps), re-validated against their references and stored as "
                   "datasets.")
    tags = ["import", "benchmark", "dataset"]
    case_param = "source"
    case_descriptions = SOURCES
    check_labels = repo_sources.CHECK_LABELS
    limitations = {
        "burgers_pinn": ["5.9 % relative L2 against the exact solution (a well-tuned PINN reaches < 1 %)"],
        "fin_inverse_3d": ["the network's own h is 7 % low (weak flux constraint); the finite-volume refit is exact"],
        "lbm_strouhal": ["Strouhal 16 % high with 16 cells per diameter; 6 % with the finer grid"],
        "meshgraphnet": ["small training set (11 trajectories)"],
        "concorde_aoa": ["a parametric stand-in, not Concorde CAD; Re 300 coarse LES; checked against theory, "
                         "not wind-tunnel data"],
        "bh_forecast": ["pseudo-Newtonian 2.5-D hydro, not GRMHD"],
        "ahmed_body": ["steady RANS (k-omega SST, wall functions); the medium mesh is not grid-converged"],
        **repo_sources.LIMITATIONS,
    }
    params = {"source": "burgers_pinn"}
    space = {"source": list(SOURCES)}
    code_files = [_p(s) for v in _SCRIPTS.values() for s in v] + [repo_sources.__file__]

    def run(self, ctx):
        src = ctx.params["source"]
        if src not in _RUN:
            raise KeyError(f"unknown source {src!r}; one of {sorted(_RUN)}")
        ctx.log(SOURCES[src])
        ctx.input("source", {"name": src, "description": SOURCES[src], "scripts": _SCRIPTS[src]})
        with ctx.stage("import"):
            _RUN[src](ctx)
