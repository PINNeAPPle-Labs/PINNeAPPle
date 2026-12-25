"""The physics checks the operator has to pass before any number it produces is reported.

PINNeAPPle's rule is that a field is never reported without its checks, so this module is what stands between the
surrogate and the dashboard. Three layers, each answering a different question:

``compare`` -- is the prediction the solver's answer, at the nodes and on the grid? Relative L2 per field, the
**peak** of von Mises (the number an engineer reads: the stress concentration at the flare, where a surrogate that
looks fine on L2 is usually wrong), the displacement at the load point, and the displacement at the clamped face
which has to be zero whatever the model says.

``field_trust`` -- does the field survive PINNeAPPle's own checks? ``pinneapple_analysis.trust.field_card.trust_card``
on the predicted von Mises against the CalculiX reference: its checks, its deploy decision and its tier, unchanged
and not re-implemented here.

``linearity`` -- is the assumption that lets the dashboard's load slider be exact actually true? The step is linear
elastic, so ``u(F) = F / F_ref * u(F_ref)``; that is a claim about ``ccx`` and it is measured, not assumed, by
solving the nominal design at two loads and comparing.

A check that cannot run is reported as not run, with its reason. Nothing here widens a tolerance or drops a failure.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .design import REFERENCE_LOAD_N, DesignSpace
from .evidence import locked_indices
from .grid import sample_field

__all__ = ["compare", "field_trust", "linearity", "report"]

# Illustrative research-screening limits; engineering applications must set intended QoI tolerances.
DEFAULTS = {"rel_l2_displacement": 0.10, "rel_peak_vm": 0.20, "clamped_displacement_fraction": 1e-3,
            "rel_native_displacement": .10, "rel_native_vm_l2": .15, "rel_native_peak_vm": .20}


def compare(surrogate, samples: dict[str, np.ndarray], index: int | np.ndarray | None = None, *,
            tolerances: dict[str, float] | None = None) -> dict[str, Any]:
    """Score the surrogate against the CalculiX samples it was not trained on.

    ``index`` selects which samples to score (default: all of them). Returns the per-sample numbers, their summary,
    and the list of checks that failed -- empty when the operator is within :data:`DEFAULTS`.
    """
    tol = {**DEFAULTS, **dict(tolerances or {})}
    parts = locked_indices(surrogate, samples)
    idx = parts["test"] if index is None else np.atleast_1d(index)
    if (not len(idx) or not np.issubdtype(idx.dtype, np.integer)
            or len(np.unique(idx)) != len(idx) or set(idx.tolist()) != set(parts["test"].tolist())):
        raise ValueError("verification must cover exactly the complete immutable locked test")
    if not all(np.isfinite(v) and v > 0 for v in tol.values()):
        raise ValueError("verification tolerances must be positive and finite")
    grid = surrogate.grid
    rows = []
    baseline_u = np.asarray(samples["u"])[parts["train"]].mean(axis=0)
    baseline_vm = np.asarray(samples["vm"])[parts["train"]].mean(axis=0)
    for i in idx:
        i = int(i)
        occ = np.asarray(samples["occupancy"][i]).astype(bool)
        feats = surrogate.features_of({"occupancy": occ})
        pred = surrogate.predict_fields(feats)
        ref_u = np.stack([samples["u"][i][..., k] for k in range(3)], axis=-1)
        ref_vm = samples["vm"][i]
        part = occ

        def rel(p, t, mask):
            a, b = np.asarray(p)[mask], np.asarray(t)[mask]
            den = np.linalg.norm(b)
            return float(np.linalg.norm(a - b) / den) if den > 0 else float("nan")

        pred_u = np.stack([pred["ux"], pred["uy"], pred["uz"]], axis=-1)
        peak_pred = float(np.percentile(pred["vm"][part], 99.5)) if part.any() else float("nan")
        peak_ref = float(np.percentile(ref_vm[part], 99.5)) if part.any() else float("nan")
        nodes = np.asarray(samples["nodes"][i]) if "nodes" in samples else None
        clamped = None
        tip = None
        native_u_error = native_vm_error = native_peak_error = None
        native_peak_pred = native_peak_ref = None
        if nodes is not None and "u_nodes" in samples:
            zmin, zmax = float(nodes[:, 2].min()), float(nodes[:, 2].max())
            t = 1e-6 * max(1.0, zmax)
            base = nodes[:, 2] <= zmin + t
            top = nodes[:, 2] >= zmax - t
            u_nodes = np.stack([sample_field(pred[c], grid, nodes) for c in ("ux", "uy", "uz")], axis=-1)
            u_true = np.asarray(samples["u_nodes"][i])
            native_u_error = rel(u_nodes, u_true, np.ones(len(nodes), bool))
            if "vm_nodes" in samples:
                vm_pred_nodes = sample_field(pred["vm"], grid, nodes)
                vm_native = np.asarray(samples["vm_nodes"][i])
                native_vm_error = rel(vm_pred_nodes, vm_native, np.ones(len(nodes), bool))
                native_peak_pred, native_peak_ref = float(vm_pred_nodes.max()), float(vm_native.max())
                native_peak_error = abs(native_peak_pred-native_peak_ref)/native_peak_ref if native_peak_ref>0 else None
            clamped = float(np.abs(u_nodes[base]).max() / max(np.abs(u_true).max(), 1e-30))
            tip = {"predicted_m": float(np.abs(u_nodes[top]).mean()),
                   "solver_m": float(np.abs(u_true[top]).mean())}
        per_field = {}
        for field, p, y, b in zip(("ux","uy","uz","vm"),
                                  [pred["ux"],pred["uy"],pred["uz"],pred["vm"]],
                                  [ref_u[...,0],ref_u[...,1],ref_u[...,2],ref_vm],
                                  [baseline_u[...,0],baseline_u[...,1],baseline_u[...,2],baseline_vm],
                                  strict=True):
            per_field[field] = {"relative_l2":rel(p,y,part),
                                "rmse":float(np.sqrt(np.mean((p[part]-y[part])**2))),
                                "train_mean_baseline_relative_l2":rel(b,y,part),
                                "train_mean_baseline_rmse":float(np.sqrt(np.mean((b[part]-y[part])**2)))}
        rows.append({
            "index": i, "geometry_id":surrogate.provenance["locked_split"]["group_ids"][i],
            "per_field":per_field,
            "design": {k: float(v) for k, v in zip(("t", "dc", "r", "h"), samples["design"][i], strict=False)},
            "rel_l2_displacement": rel(pred_u, ref_u, part),
            "rel_l2_vm": rel(pred["vm"], ref_vm, part),
            "peak_vm_predicted_pa": peak_pred, "peak_vm_solver_pa": peak_ref,
            "rel_peak_vm": abs(peak_pred - peak_ref) / peak_ref if peak_ref else float("nan"),
            "clamped_displacement_fraction": clamped,
            "rel_native_displacement": native_u_error, "rel_native_vm_l2": native_vm_error,
            "rel_native_peak_vm": native_peak_error, "native_peak_vm_predicted_pa": native_peak_pred,
            "native_peak_vm_solver_pa": native_peak_ref,
            "tip_displacement": tip,
        })
    summary = {}
    for key in ("rel_l2_displacement", "rel_l2_vm", "rel_peak_vm", "clamped_displacement_fraction",
                "rel_native_displacement","rel_native_vm_l2","rel_native_peak_vm"):
        vals = np.array([r[key] for r in rows if r[key] is not None], float)
        vals = vals[np.isfinite(vals)]
        summary[key] = {"median": float(np.median(vals)) if len(vals) else float("nan"),
                        "p90": float(np.percentile(vals, 90)) if len(vals) else float("nan"),
                        "max": float(vals.max()) if len(vals) else float("nan")}
    failed = []
    for row in rows:
        for key in ("rel_l2_displacement","rel_peak_vm","clamped_displacement_fraction",
                    "rel_native_displacement","rel_native_vm_l2","rel_native_peak_vm"):
            value = row[key]
            if value is None or not np.isfinite(value):
                failed.append(f"case {row['index']}: missing/nonfinite {key}")
            elif value > tol[key]:
                failed.append(f"case {row['index']}: {key} {value:g} > {tol[key]:g}")
        for field, metric in row["per_field"].items():
            if not np.isfinite(metric["rmse"]) or not np.isfinite(metric["train_mean_baseline_rmse"]):
                failed.append(f"case {row['index']}: invalid {field} metric")
            elif metric["rmse"] > metric["train_mean_baseline_rmse"] + 1e-12:
                failed.append(f"case {row['index']}: {field} worse than train-only mean baseline")
        if row["peak_vm_predicted_pa"] < 0:
            failed.append(f"case {row['index']}: negative von Mises")
    return {"n": len(rows), "rows": rows, "summary": summary, "tolerances": tol,
            "failed": failed, "scope":"locked numerical reference checks, not industrial qualification",
            "status":"REJECT" if failed else "REVIEW_REQUIRED"}


def field_trust(surrogate, samples: dict[str, np.ndarray], index: int, *, name: str = "von Mises (surrogate)",
                limitations=()) -> dict[str, Any]:
    """PINNeAPPle's field trust card for one prediction against its CalculiX reference.

    The card is the library's own (``pinneapple_analysis.trust.field_card.trust_card``); this only hands it the
    grid, the predicted field and the reference, so the deploy decision is not something this pipeline invents.
    """
    from pinneapple_analysis.trust.field_card import trust_card
    i = int(index)
    occ = np.asarray(samples["occupancy"][i]).astype(bool)
    pred = surrogate.predict_fields(surrogate.features_of({"occupancy": occ}))
    axes = surrogate.grid.axes()
    grid = {"x": axes[0], "y": axes[1], "z": axes[2]}
    card = trust_card(grid, pred["vm"], name=f"{name}, sample {i}", is_ml=True,
                      reference=np.asarray(samples["vm"][i]),
                      limitations=list(limitations) or ["trained on the pedestal family only",
                                                        "linear elastic, small strain, one load direction"],
                      train_bounds={})
    return {"decision": str(getattr(card, "decision", "") or ""),
            "tier": (getattr(card, "stages", {}) or {}).get("tier"),
            "reasons": [str(r) for r in (getattr(card, "reasons", []) or [])],
            "checks": [{"name": c.name, "passed": c.passed, "critical": c.critical, "value": c.value,
                        "limit": getattr(c, "limit", getattr(c, "threshold", None)),
                        "detail": getattr(c, "detail", "")} for c in getattr(card, "checks", [])],
            "card": card}


def linearity(space: DesignSpace, design: dict[str, float], workdir: str, *,
              loads=(REFERENCE_LOAD_N, 2.5 * REFERENCE_LOAD_N), element_size: float = 0.024,
              threads: int = 2) -> dict[str, Any]:
    """Solve one design at two loads and measure how far the fields are from scaling exactly.

    This is the check behind the dashboard's load slider: the surrogate is trained at one load and the slider
    multiplies. If the step were not linear the slider would be a lie, so it is measured with two ``ccx`` runs.
    """
    from .design import run_design
    out = []
    for k, F in enumerate(loads):
        r = run_design(design, f"{workdir}/lin_{k}", element_size=element_size, threads=threads,
                       plate_diameter=space.plate_diameter, load_n=F)
        out.append({"load_n": float(r["load"]["total_n"]), "u": r["u"], "vm": r["von_mises"],
                    "nodes":r["nodes"],"elements":r["elements"]})
    if not np.array_equal(out[0]["elements"], out[1]["elements"]) or not np.allclose(out[0]["nodes"],out[1]["nodes"]):
        raise RuntimeError("linearity comparison requires identical native mesh and node ordering")
    u0, u1 = out[0]["u"], out[1]["u"]
    ratio = float(loads[1]) / float(loads[0])
    u_err = float(np.linalg.norm(u1 - ratio * u0) / max(np.linalg.norm(u1), 1e-30))
    vm_err = float(np.linalg.norm(out[1]["vm"] - ratio * out[0]["vm"]) / max(np.linalg.norm(out[1]["vm"]), 1e-30))
    return {"loads_n": [float(x) for x in loads], "ratio": ratio,
            "displacement_scaling_error": u_err, "von_mises_scaling_error": vm_err,
            "linear": bool(u_err < 1e-6 and vm_err < 1e-6),
            "note": "observed numerical scaling at these two loads only; not certification of arbitrary load cases"}


def report(surrogate, samples: dict[str, np.ndarray], index: int | np.ndarray | None = None,
           **kwargs) -> dict[str, Any]:
    """``compare`` plus one trust card per scored sample, as written to ``validation.json``."""
    cmp = compare(surrogate, samples, index, **kwargs)
    cards = []
    worst = max(cmp["rows"], key=lambda r: r["rel_peak_vm"]) if cmp["rows"] else None
    if worst is not None:
        card = field_trust(surrogate, samples, worst["index"])
        cards.append({k: v for k, v in card.items() if k != "card"})
    return {"comparison": cmp, "trust_cards": cards,
            "worst_sample": worst["index"] if worst else None}
