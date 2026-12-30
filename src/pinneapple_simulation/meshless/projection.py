"""Equal-mass orthogonal velocity projection with slip walls."""

import numpy as np
from scipy.sparse import hstack
from scipy.sparse.linalg import lsmr


def slip_project(gradient, velocity, fixed, *, interior=None, tol=1e-8):
    """Enforce zero normal components on axis-aligned walls and D u = 0.

    fixed is an (N,d) boolean array, one flag per constrained component.
    The adjoint is taken after removing constrained columns. Solving the
    rectangular least squares problem avoids fixing a pressure gauge.
    """
    v = np.asarray(velocity, float)
    mask = np.asarray(fixed)
    if v.shape != (gradient[0].shape[0], len(gradient)) or not np.isfinite(v).all():
        raise ValueError("invalid velocity")
    if mask.dtype != bool or mask.shape != v.shape:
        raise ValueError("expected a boolean wall component mask")
    free = ~mask.T.ravel()
    d = hstack(gradient, format="csr")[:, free]
    if interior is not None:
        d = d[interior]
    out = np.zeros(v.size)
    b = v.T.ravel()[free]
    if min(d.shape) and d.nnz:
        result = lsmr(d.T, b, atol=tol, btol=tol, maxiter=5*min(d.shape))
        if result[1] not in (0, 1, 2, 4, 5):
            raise ArithmeticError("wall projection did not converge")
        b = b - d.T @ result[0]
    out[free] = b
    return out.reshape(v.T.shape).T
