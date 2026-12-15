"""Fail-closed numerical and experimental evidence gates for 3D mechanics."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from .surrogate_gates import SurrogateGateReport, SurrogateGateResult


def conformal_radius(calibration_errors, alpha=0.1):
    """Split conformal absolute-error radius; refuse insufficient samples."""
    a = np.asarray(calibration_errors, dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Finite nonnegative calibration errors required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    k = math.ceil((len(a)+1)*(1-alpha))
    if k > len(a):
        raise ValueError("Insufficient calibration cases for requested coverage")
    return float(np.sort(a)[k-1])


def mesh_convergence(solve, sizes, *, tolerance):
    """Run a caller-provided cold FEM solve at >=3 decreasing mesh sizes.

    solve(h) must return converged, min_det_f, and fixed-location scalar qois.
    This checks successive QoI changes, not a rigorous continuum error bound.
    """
    sizes = tuple(float(h) for h in sizes)
    if len(sizes)<3 or any(not math.isfinite(h) or h<=0 for h in sizes) or any(a<=b for a,b in zip(sizes,sizes[1:], strict=False)):
        raise ValueError("At least three strictly decreasing mesh sizes required")
    if not math.isfinite(tolerance) or tolerance<=0:
        raise ValueError("Positive tolerance required")
    runs = []
    for h in sizes:
        r = solve(h)
        q = np.asarray(r["qois"],dtype=float)
        if r["converged"] is not True or not math.isfinite(r["min_det_f"]) or r["min_det_f"]<=0 or q.ndim!=1 or not q.size or not np.isfinite(q).all():
            raise ValueError("Invalid FEM refinement result")
        if runs and q.shape != runs[-1].shape:
            raise ValueError("QoI shape changed")
        runs.append(q)
    changes = [float(np.max(np.abs(a-b)/np.maximum(np.abs(b),1e-12))) for a,b in zip(runs,runs[1:], strict=False)]
    return {"sizes":sizes,"qois":[q.tolist() for q in runs],"changes":changes,
            "passed":all(x<=tolerance for x in changes[-2:]),"tolerance":tolerance}


def experimental_gate(measured, predicted, uncertainty, *, max_normalized_error):
    """Compare matched physical observations with combined standard uncertainty.

    Caller must align units, sensor positions, load cases and uncertainty model.
    """
    a,b,u = (np.asarray(x,dtype=float) for x in (measured,predicted,uncertainty))
    if a.shape!=b.shape or a.shape!=u.shape or not a.size or not all(np.isfinite(x).all() for x in (a,b,u)) or (u<=0).any():
        raise ValueError("Matched finite observations and positive uncertainties required")
    if not math.isfinite(max_normalized_error) or max_normalized_error<=0:
        raise ValueError("Positive experimental threshold required")
    score=float(np.max(np.abs(a-b)/u))
    return {"passed":score<=max_normalized_error,"max_normalized_error":score,
            "threshold":max_normalized_error,"count":a.size}


def qualify_cases(train_ids, calibration, holdout, *, displacement_tol, stress_tol,
                  alpha=0.1, min_coverage=0.9):
    """Require disjoint caller-supplied case fingerprints and per-case accuracy."""
    calibration,holdout=list(calibration),list(holdout)
    ids=list(train_ids)+[r["case_id"] for r in calibration+holdout]
    if not ids or not calibration or not holdout or len(ids)!=len(set(ids)):
        raise ValueError("Disjoint nonempty partitions required")
    if not 0<min_coverage<=1 or any(not math.isfinite(t) or t<=0 for t in (displacement_tol,stress_tol)):
        raise ValueError("Invalid qualification thresholds")
    report=SurrogateGateReport(model="FormaMech3D",field="u, von Mises")
    radii={}
    for field,tol in (("displacement_rel_l2_error",displacement_tol),("peak_von_mises_rel_error",stress_tol)):
        radius=conformal_radius([r[field] for r in calibration],alpha)
        radii[field]=radius
        errors=np.asarray([r[field] for r in holdout],dtype=float)
        if not np.isfinite(errors).all() or (errors<0).any():
            raise ValueError("Invalid holdout errors")
        for r,e in zip(holdout,errors, strict=False):
            report.results.append(SurrogateGateResult(r["case_id"]+"/"+field,bool(e<=tol),float(e),tol))
        coverage=float(np.mean(errors<=radius))
        report.results.append(SurrogateGateResult("coverage/"+field,coverage>=min_coverage,coverage,min_coverage))
    for r in calibration+holdout:
        det=float(r["min_det_f"])
        report.results.append(SurrogateGateResult(r["case_id"]+"/admissibility",math.isfinite(det) and det>0,det if math.isfinite(det) else None))
    return {"report":report.to_dict(),"radii":radii,"alpha":alpha}


def bundle_digest(bundle):
    root=Path(bundle)
    names=("bundle3d.json","mesh3d.json","weights.safetensors")
    return {n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names}


def deployment_receipt(bundle, qualification, mesh, parity, experimental=None, *, require_experiment=True):
    """Create local evidence receipt. Inputs are trusted caller evidence, not signatures."""
    gates={"qualification":qualification["report"]["ok"] is True,
           "mesh":mesh["passed"] is True,"dual_fem":parity["ok"] is True,
           "experimental":experimental is not None and experimental["passed"] is True}
    required=["qualification","mesh","dual_fem"]+ (["experimental"] if require_experiment else [])
    return {"bundle_sha256":bundle_digest(bundle),"gates":gates,"required":required,
            "approved":all(gates[k] for k in required),
            "scope":"experimental_and_numerical" if require_experiment else "numerical_only"}


def require_deployment(bundle, receipt, *, require_experiment=True):
    """Check local receipt and bundle bytes; not an authenticated trust boundary."""
    required=["qualification","mesh","dual_fem"]+ (["experimental"] if require_experiment else [])
    if receipt.get("approved") is not True or any(receipt.get("gates",{}).get(k) is not True for k in required) or receipt.get("bundle_sha256")!=bundle_digest(bundle):
        raise PermissionError("3D deployment denied")
