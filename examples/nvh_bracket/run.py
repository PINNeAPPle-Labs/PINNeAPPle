"""A bracket family swept into an FRF dataset, and what a surrogate of that curve is worth.

The design question is a mount's: where does this bracket amplify, how much, and how does the answer move when the
plate gets thicker or the rib taller. ``pinneapple_simulation.numerical_solvers.nvh_bracket`` is the family (a
clamped plate with a rib on its root half, three parameters), the modal FE solve behind each member
(``modal_fem``'s ``solve_modes`` + ``harmonic_response``), and the three numbers a response curve is judged on. This
script is the campaign: a space-filling design over the three parameters, one FRF per design, and surrogate families
compared on the curves and on the numbers they did not see.

Measured per design, on the excitation band 100-1200 Hz: the frequency of the largest amplification
(``peak_freq_hz``), that amplification (``peak_amp_m_per_N``) and the integral of the magnitude across the band
(``band_integral_m_per_N_hz``). The curve itself is the field (``frf_db``, ``20 log10 |H|`` relative to 1 m/N) -- a
snapshot per design on a fixed frequency grid, which is a different output type from the field surrogates of the CFD
campaigns: the output coordinate is not a surface point but the excitation frequency.

The designs whose plate is thicker than 4.2 mm are held out of the fit entirely (extrapolation); the rest are split
into train / validation / test. Families (GP, MLP ensemble, quadratic response surface for the three numbers; POD-GP,
POD-MLP, POD-RBF for the curve) are compared by ``pinneapple_autolab.study.benchmark``: 5-fold cross-validation,
cross-conformal 90 % intervals, physics checks and a written selection rule. Each selected surrogate is certified:
a trust decision from its physics checks and its held-out errors, recorded in a VeriPhysics evidence ledger.

    python examples/nvh_bracket/run.py              # 48 designs, about 3 min on one CPU core
    python examples/nvh_bracket/run.py --smoke      # 12 designs on a coarser mesh (CI)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pinneapple_autolab.study import benchmark as B
from pinneapple_autolab.study import dataset as D
from pinneapple_autolab.study.campaign import plan_doe, run_campaign
from pinneapple_simulation.numerical_solvers import nvh_bracket as N

HERE = Path(__file__).parent
#: the campaign's run records and FRF curves, one file per design (git-ignored: it is rebuilt in a minute)
OUT = HERE / "_out"
#: what the run leaves: the summary with the surrogate errors, the evidence ledger and the figure
RESULTS = HERE / "results"
N_DOE = 48
#: Designs with a thicker plate are held out: the surrogate is asked what it does outside the region it saw.
HOLDOUT_THICKNESS = 0.0042
#: One-shot curve families. ``deeponet`` is the arena's budgeted one (``budget_s`` per fit); it is left to the field
#: campaigns, where the trunk is a 3-D coordinate and not a single frequency. POD-RBF needs four designs to
#: interpolate between, which the smoke sweep does not have.
FIELD_FAMILIES = ("pod_gp", "pod_mlp", "pod_rbf")
SMOKE = {"n_doe": 12, "nx": 8, "ny": 4, "nz": 2, "nz_rib": 2, "n_frequency": 201, "k": 3,
         "field_families": ("pod_gp", "pod_mlp")}


def regions_of(freqs: np.ndarray, centre_hz: float, half_width: float = 0.15) -> dict[str, np.ndarray]:
    """The frequency grid split into the band around the family's resonance and the rest, for the field errors."""
    near = np.abs(freqs - centre_hz) <= half_width * centre_hz
    return {"resonance": near, "off_peak": ~near}


def main(n_doe: int = N_DOE, smoke: bool = False, out: Path | None = None, results_dir: Path | None = None) -> dict:
    from pinneapple_lab import experiment
    from pinneapple_veriphysics.ledger import EvidenceLedger

    t0 = time.perf_counter()
    out = Path(out or OUT)
    results = Path(results_dir or (out / "smoke" if smoke else RESULTS))
    out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    n_frequency = SMOKE["n_frequency"] if smoke else N.N_FREQUENCY
    sim_kw = dict(nx=SMOKE["nx"], ny=SMOKE["ny"], nz=SMOKE["nz"], nz_rib=SMOKE["nz_rib"],
                  n_frequency=n_frequency) if smoke else {"n_frequency": n_frequency}
    campaign = out / ("campaign_smoke" if smoke else "campaign")
    with experiment("examples/nvh_bracket",
                    title="An NVH bracket family: sweep, frequency-response surrogate, and what it is worth",
                    domain="structural mechanics",
                    methods=["Hexahedral FEM (modal, shift-invert)", "Modal superposition with Rayleigh damping",
                             "Gaussian process / MLP ensemble / POD-RBF surrogates"],
                    modules=["pinneapple_simulation.numerical_solvers.nvh_bracket",
                             "pinneapple_simulation.numerical_solvers.modal_fem",
                             "pinneapple_autolab.study"],
                    params={"n_doe": n_doe, "field": N.FIELD, "holdout_thickness_m": HOLDOUT_THICKNESS,
                            "band_hz": list(N.BAND_HZ), "zeta": N.DAMPING_ZETA, "smoke": bool(smoke)},
                    links={"guide": "docs/guides/nvh.md", "script": "examples/nvh_bracket/run.py"},
                    register=False,                             # write the manifest, leave the Lab to its own run
                    references=["Blevins, Formulas for Natural Frequency and Mode Shape (1979), table 8-1",
                                "Chopra, Dynamics of Structures, 4th ed. (2012), sec. 11.4 and 13.4"]) as ex:
        plan = plan_doe(N.space(), n_doe, "maximin", seed=0)
        recs = run_campaign(N.simulator(**sim_kw), plan["cases"], str(campaign), purpose="nvh",
                            log=lambda s: None)
        ok = [r for r in recs if r.ok]
        if len(ok) < 4:
            raise RuntimeError(f"{len(ok)} of {len(recs)} designs solved: no dataset")
        names = list(N.VARIABLES)
        freqs = np.linspace(*N.BAND_HZ, int(n_frequency))
        bounds = {k: (lo, hi) for k, (lo, hi, *_) in N.VARIABLES.items()}
        units = {k: u for k, (_, _, u, _) in N.VARIABLES.items()}
        units.update({N.OUTPUTS[0]: "Hz", N.OUTPUTS[1]: "m/N", N.OUTPUTS[2]: "m/N Hz", N.FIELD: "dB re 1 m/N"})
        peak = np.array([r.outputs["peak_freq_hz"] for r in ok])
        ds = D.build_dataset(ok, names, list(N.OUTPUTS), field_names=(N.FIELD,), points=N.frequency_points(freqs),
                             regions=regions_of(freqs, float(np.median(peak))), units=units, bounds=bounds,
                             provenance={"holdout_rule": f"thickness > {HOLDOUT_THICKNESS} m -> extrapolation"})
        j = names.index("thickness")
        ds = ds.with_split(D.region_split(ds, holdout=lambda X: X[:, j] > HOLDOUT_THICKNESS, val=0.15, test=0.15,
                                          seed=0))
        measured = {t: (float(ds.y(t).min()), float(ds.y(t).max())) for t in N.OUTPUTS}
        db = ds.fields[N.FIELD]
        measured[N.FIELD] = (float(db.min()), float(db.max()))
        board = B.benchmark(ds, N.OUTPUTS, N.FIELD,
                            field_families=SMOKE["field_families"] if smoke else FIELD_FAMILIES,
                            physics=N.physics_checks(measured), k=SMOKE["k"] if smoke else 5, seed=0,
                            log=lambda s: print(s, flush=True))
        selection = board.select()
        ledger = EvidenceLedger()
        certs = {}
        for t in (*N.OUTPUTS, N.FIELD):
            fam = selection["choice"].get(t)
            if fam is None:
                print(f"{t}: no eligible family", flush=True)
                continue
            c = N.certify(board, ds, t, family=fam, ledger=ledger)
            c.pop("ledger")
            certs[t] = c
            print(f"{t} ({fam}): {c['decision']}", flush=True)

        # ---- the numbers, each with where it came from
        rows = {(r["target"], r["family"]): r for r in board.table()}

        def held_out(target: str, split: str, key: str) -> float | None:
            fam = selection["choice"].get(target)
            if fam is None:
                return None
            return rows.get((target, fam), {}).get(f"{split}_{key}")

        for t in N.OUTPUTS:
            fam = selection["choice"].get(t)
            for split in ("test", "extrapolation"):
                rel = held_out(t, split, "rel_rmse")
                if rel is not None:
                    ex.log_metric(f"{t}_rel_rmse_{split}", float(rel), unit="",
                                  how=f"relative RMSE of the {fam} surrogate on the {split} designs, against the "
                                      f"modal FE solve that produced the whole dataset; "
                                      f"{ds.idx(split).size} designs")
        for split in ("test", "extrapolation"):
            rel = held_out(N.FIELD, split, "rel_l2_mean")
            if rel is not None:
                ex.log_metric(f"{N.FIELD}_rel_l2_{split}", float(rel), unit="",
                              how=f"mean over the {split} designs of ||predicted curve - measured curve|| / "
                                  f"||measured||, on the {int(n_frequency)}-point frequency grid "
                                  f"({ds.idx(split).size} designs, {selection['choice'].get(N.FIELD)})")
            rms = held_out(N.FIELD, split, "rmse")
            if rms is not None:
                ex.log_metric(f"{N.FIELD}_rmse_{split}", float(rms), unit="dB",
                              how=f"RMSE of the predicted 20 log10|H| curve on the {split} designs, whole band")
        # where the *curve* puts the resonance, read off the corner of the predicted curve: the number a POD basis
        # can smooth away even when the scalar peak frequency is right
        curve_peak = {}
        if selection["choice"].get(N.FIELD):
            curve = board.predictor(N.FIELD)(ds.unit_x())[0]
            for split in ("test", "extrapolation"):
                idx = ds.idx(split)
                if not len(idx):
                    continue
                f_pred = freqs[np.argmax(curve[idx], axis=1)]
                f_true = freqs[np.argmax(ds.fields[N.FIELD][idx], axis=1)]
                curve_peak[split] = float(np.mean(np.abs(f_pred - f_true) / f_true))
                ex.log_metric(f"{N.FIELD}_curve_peak_rel_error_{split}", curve_peak[split], unit="",
                              how=f"mean over the {split} designs of |the frequency where the predicted curve is "
                                  f"largest - the same frequency on the solver's curve| / that frequency; a surrogate "
                                  f"of the curve has to place the resonance, not only predict it")
        ex.log_metric("designs_solved", float(len(ok)), unit="",
                      how="designs of the space-filling plan whose modal solve returned a response curve")
        ex.log_metric("seconds_per_design", float(np.mean([r.cost_s for r in ok])), unit="s",
                      how="mean wall time of one design: mesh, modes by shift-invert, 601-point FRF (one core)")
        for target, c in certs.items():
            ex.check(f"{target}: {c['decision']} on {c['family']}", passed=c["decision"] == "APPROVED",
                     detail=json.dumps({"checks": [{"name": k["name"], "value": k["value"], "limit": k["limit"]}
                                                   for k in c["checks"] if k["status"] != "supports"]}))
        for target, checks in board.physics.items():
            ex.check(f"physics checks: {target}", passed=all(c["passed"] for c in checks),
                     detail=json.dumps([c["name"] for c in checks if not c["passed"]]))

        summary = {"n_doe": n_doe, "n_solved": len(ok), "smoke": bool(smoke), "variables": {k: list(v) for k, v
                                                                                          in N.VARIABLES.items()},
                   "band_hz": list(N.BAND_HZ), "damping_zeta": N.DAMPING_ZETA,
                   "doe_coverage": plan["coverage"], "doe_random_reference": plan["random_reference"],
                   "split": {k: len(v) for k, v in ds.split.items()}, "measured": measured,
                   "measured_range": {t: list(v) for t, v in measured.items()},
                   "seconds_per_design": float(np.mean([r.cost_s for r in ok])),
                   "curve_peak_rel_error": curve_peak,
                   "protocol": board.protocol, "board": board.table(), "physics": board.physics,
                   "selection": selection, "certification": certs,
                   "seconds": time.perf_counter() - t0, "date": time.strftime("%Y-%m-%d")}
        stem = "nvh_bracket_smoke" if smoke else "nvh_bracket"
        (results / f"{stem}.json").write_text(json.dumps(summary, indent=1, default=float))
        (results / f"{stem}.ledger.json").write_text(json.dumps(ledger.to_dict(), indent=1))
        ex.add_file(str(results / f"{stem}.json"))
        ex.add_file(str(results / f"{stem}.ledger.json"))
        fig = figure(smoke=smoke, ds=ds, board=board, selection=selection, results=results)
        ex.add_file(fig)
    return summary


def figure(*, smoke: bool, ds, board, selection: dict, results: Path) -> str:
    """Four panels: the measured and predicted curves, the two numbers on parity, and where on the band it is wrong."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pinneapple_tools.visualization.style import use_theme
    use_theme("report")   # one theme for every figure of the library (#918)

    freqs = ds.points[:, 0]
    U = ds.unit_x()
    fam_field = selection["choice"].get(N.FIELD)
    fig, axs = plt.subplots(1, 4, figsize=(17.6, 4.2), facecolor="#fcfcfb")
    for a in axs:
        a.set_facecolor("#fcfcfb")
        a.grid(alpha=0.25, lw=0.5)

    # (1) two held-out designs -- the thinnest and the thickest of them -- the solver's curve and the surrogate's
    a = axs[0]
    held = np.r_[ds.idx("test"), ds.idx("extrapolation")]
    if fam_field is not None and len(held):
        pick = held[np.argsort(ds.X[held, list(ds.inputs).index("thickness")])][[0, -1]]
        mu, hw = board.predictor(N.FIELD, fam_field)(U[pick])
        extrapolation = set(ds.idx("extrapolation").tolist())
        for k, (i, c) in enumerate(zip(pick, ("#2a78d6", "#eb6834"), strict=True)):
            y = ds.fields[N.FIELD][i]
            lab = "extrapolation" if i in extrapolation else "test"
            a.plot(freqs, y, color=c, lw=1.6, label=f"solver, {lab} (t = {ds.X[i, 0] * 1e3:.2f} mm)")
            a.plot(freqs, mu[k], color=c, lw=1.0, ls="--", label=f"{fam_field}, {lab}")
            a.fill_between(freqs, mu[k] - hw[k], mu[k] + hw[k], color=c, alpha=0.18, lw=0)
        a.set(xlabel="frequency [Hz]", ylabel="|H| [dB re 1 m/N]",
              title="The curve: the two extreme held-out designs")
        a.legend(frameon=False, fontsize=7)

    # (2, 3) each number on parity, with its conformal 90 % interval
    for a, target in zip(axs[1:3], (N.OUTPUTS[0], N.OUTPUTS[1]), strict=True):
        fam = selection["choice"].get(target)
        if fam is None:
            a.set_title(f"{target}: no eligible family")
            continue
        pred = board.predictor(target, fam)
        for split, c in (("test", "#2a78d6"), ("extrapolation", "#eb6834")):
            idx = ds.idx(split)
            if not len(idx):
                continue
            mu, hw = pred(U[idx])
            a.errorbar(ds.y(target)[idx], mu, yerr=hw, fmt="o", color=c, ms=4, lw=0.9, capsize=2,
                       label=f"{split} ({len(idx)})")
        lo, hi = float(ds.y(target).min()), float(ds.y(target).max())
        pad = 0.05 * (hi - lo)
        a.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#52514e", lw=0.8)
        unit = {"peak_freq_hz": "Hz", "peak_amp_m_per_N": "m/N"}[target]
        a.set(xscale="log", yscale="log", xlabel=f"modal FE solve [{unit}]", ylabel=f"surrogate, 90 % interval [{unit}]",
              title=f"{target} ({fam})")
        a.legend(frameon=False, fontsize=7)

    # (4) where on the band the curve is wrong, for every held-out design
    a = axs[3]
    if fam_field is not None and len(held):
        mu, _ = board.predictor(N.FIELD, fam_field)(U[held])
        err = mu - ds.fields[N.FIELD][held]
        a.plot(freqs, err.T, color="#2a78d6", lw=0.8, alpha=0.6)
        a.plot(freqs, np.sqrt(np.mean(err ** 2, 0)), color="#a23a00", lw=1.6, label="rms over the designs")
        a.set(xlabel="frequency [Hz]", ylabel="predicted - measured [dB]",
              title=f"The curve's error on the band ({len(held)} held-out designs)")
        a.legend(frameon=False, fontsize=8)
    fig.suptitle("NVH bracket: an FRF dataset of 48 designs and the surrogate trained on it", fontsize=10)
    fig.tight_layout()
    p = results / ("nvh_bracket_smoke.png" if smoke else "nvh_bracket.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return str(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true", help="12 designs on a coarser mesh and a shorter grid (CI)")
    ap.add_argument("--doe", type=int, default=N_DOE, help=f"designs in the sweep (default {N_DOE})")
    args = ap.parse_args()
    r = main(n_doe=SMOKE["n_doe"] if args.smoke else args.doe, smoke=args.smoke)
    print(f"done in {r['seconds']:.0f} s; {r['n_solved']} designs, split {r['split']}")
