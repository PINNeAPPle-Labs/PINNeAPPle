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

def diagnostic(code, data, tolerances=None):
    tolerances = tolerances or {}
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
    elif code == "formulation.units":
        a, b = array(d["lhs_dimensions"]), array(d["rhs_dimensions"])
        if a.shape != b.shape or a.shape[-1] != 7:
            raise ValueError("seven SI base dimension exponents required")
        value, limit = float(np.max(np.abs(a-b))), 0.0
    elif code == "optimization.kkt":
        g, lam, jac, grad = map(array, (d["constraints"], d["multipliers"], d["jacobian"], d["gradient"]))
        if g.ndim != 1 or lam.shape != g.shape or jac.shape != (len(g), grad.size):
            raise ValueError("incompatible KKT arrays")
        value = float(max(np.linalg.norm(grad + jac.T @ lam, ord=np.inf), np.max(np.abs(lam*g)), max(0,g.max()), max(0,-lam.min())))
        limit = 1e-6
    elif code == "inverse.intervals":
        samples = array(d["bootstrap_estimates"])
        if samples.ndim != 2 or len(samples) < 100:
            raise ValueError("at least 100 bootstrap estimates required")
        lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
        scale = array(d["parameter_scale"])
        if scale.shape != lo.shape or np.any(scale <= 0):
            raise ValueError("positive parameter scales required")
        value, limit = float(np.max((hi-lo)/scale)), 0.2
    elif code == "twin.drift":
        baseline, current = array(d["baseline"]), array(d["current"])
        if baseline.ndim != 2 or current.ndim != 2 or baseline.shape[1] != current.shape[1] or min(len(baseline),len(current)) < 30:
            raise ValueError("two windows of at least 30 observations required")
        value, limit = float(np.max(np.abs(current.mean(axis=0)-baseline.mean(axis=0))/np.maximum(baseline.std(axis=0),1e-12))), 0.5
    elif code == "twin.calibration":
        y, lo, hi = map(array,(d["observed"],d["lower"],d["upper"]))
        if y.shape != lo.shape or y.shape != hi.shape or y.size < 30 or np.any(lo > hi):
            raise ValueError("valid predictive intervals required")
        value, limit = abs(float(np.mean((y>=lo)&(y<=hi)))-0.95), 0.05
    elif code == "formulation.well_posed":
        # Local uniqueness diagnostic for a finite-dimensional linear system.
        a = array(d["operator"])
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError("square discrete operator required")
        singular = np.linalg.svd(a, compute_uv=False)
        value, limit = float(singular[0]/max(singular[-1],1e-300)), 1e10
    elif code == "surrogate.inference_cost":
        times = array(d["inference_seconds"])
        baseline = array(d["baseline_seconds"])
        if min(times.size, baseline.size) < 5 or np.any(times <= 0) or np.any(baseline <= 0):
            raise ValueError("at least five positive timings per method required")
        value, limit = float(np.median(times)/np.median(baseline)), 1.0
    elif code == "data.units":
        actual, expected = array(d["dimensions"]), array(d["expected_dimensions"])
        if actual.shape != expected.shape or actual.shape[-1] != 7:
            raise ValueError("matching SI dimension vectors required")
        value, limit = float(np.max(np.abs(actual-expected))), 0.0
    else:
        return {"code": code, "status": "unknown", "detail": "Requires a native evidence producer"}
    limit = float(tolerances.get(code, limit))
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("invalid tolerance")
    return {"code": code, "status": "pass" if value <= limit else "fail", "value": value, "limit": limit}
