"""Basic geometric invariant comparison; not proof of physical equivalence."""
import math


def compare_invariants(reference,candidate,tolerances):
    errors={}
    for key,tol in tolerances.items():
        if not math.isfinite(tol) or tol<0:
            raise ValueError("invalid tolerance")
        if key not in reference or key not in candidate:
            errors[key]=None
            continue
        a,b=float(reference[key]),float(candidate[key])
        if not math.isfinite(a) or not math.isfinite(b):
            errors[key]=None
            continue
        delta=abs(a-b)/max(abs(a),1e-15)
        if delta>tol:
            errors[key]=delta
    return bool(tolerances) and not errors,errors
