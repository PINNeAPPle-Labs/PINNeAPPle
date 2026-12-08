"""Numerical diagnostics for supplied engineering arrays.

These checks assess the supplied dataset, not its authenticity. Inputs must
originate from recorded solver/measurement artifacts for deployment approval.
"""
import numpy as np

def array(x):
    a = np.asarray(x, dtype=float)
    if not a.size or not np.all(np.isfinite(a)):
        raise ValueError("nonempty finite arrays required")
    return a

def relative(a, b):
    a, b = array(a), array(b)
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-12))

def diagnostic(code, data):
    """Compute a diagnostic; never accept a caller-provided pass flag."""
    d = data
    if code in {"pinn.initial_condition", "discovery.rollout", "optimization.refined_reference", "structural.equilibrium", "em.maxwell_residual", "coupling.interface_balance", "twin.innovation"}:
        value = relative(d["prediction"], d["reference"])
        limit = 0.01
    elif code in {"cfd.mesh_convergence", "structural.mesh_convergence"}:
        coarse, medium, fine = map(array, (d["coarse"], d["medium"], d["fine"]))
        old, new = relative(coarse, medium), relative(medium, fine)
        value, limit = new, 0.01
        if new >= old:
            return {"code": code, "status": "fail", "value": value, "limit": limit}
    elif code == "inverse.identifiability":
        j = array(d["jacobian"])
        if j.ndim != 2 or j.shape[0] < j.shape[1]:
            raise ValueError("overdetermined sensitivity matrix required")
        s = np.linalg.svd(j, compute_uv=False)
        value, limit = float(s[-1]/max(s[0], 1e-12)), 1e-6
        return {"code": code, "status": "pass" if value >= limit else "fail", "value": value, "limit": limit}
    elif code == "discovery.coefficient_stability":
        a = array(d["coefficients"])
        if a.ndim != 2 or len(a) < 3:
            raise ValueError("three independent fits required")
        value, limit = float(np.linalg.norm(a.std(axis=0))/max(np.linalg.norm(a.mean(axis=0)),1e-12)), 0.05
    elif code == "optimization.feasibility":
        value, limit = float(max(0, array(d["constraint_values"]).max())), 1e-8
    elif code == "surrogate.baseline":
        value, limit = relative(d["prediction"], d["reference"]), relative(d["baseline"], d["reference"])
    elif code == "surrogate.heldout":
        value, limit = relative(d["prediction"], d["reference"]), 0.05
    elif code == "data.missingness":
        a = np.asarray(d["values"], dtype=float)
        if not a.size:
            raise ValueError("empty dataset")
        value, limit = float(np.mean(~np.isfinite(a))), 0.0
    elif code == "data.leakage":
        train, test = set(d["train_ids"]), set(d["test_ids"])
        if not train or not test:
            raise ValueError("nonempty splits required")
        value, limit = len(train & test), 0
    else:
        return {"code": code, "status": "unknown", "detail": "Requires a native evidence producer"}
    return {"code": code, "status": "pass" if value <= limit else "fail", "value": value, "limit": limit}
