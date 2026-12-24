"""Optional steady 3-D rectangular duct reference with a natural traction outlet.

This Taylor–Hood (P2/P1) mixed FEM uses the viscous-Laplacian formulation
``(u·∇)u + ∇p − (1/Re) Δu = 0, div u = 0``.  At x=0 it imposes the
product-parabolic velocity of the channel preset; at the four walls u=0;
at x=L it imposes the natural weak-form traction ``nu ∂n u − p n = 0``.
The last condition is NOT ``∂n p = 0`` and sets the pressure reference via
traction. The legacy preset remains unsupported. Install pinneapple[duct].
"""

from __future__ import annotations

import numpy as np
import torch

from .base import SolverOutput


def solve_rectangular_duct(
    *,
    lengths=(2.0, 1.0, 1.0),
    elements=(8, 4, 4),
    Re=100.0,
    Umax=1.0,
    maxiter=60,
    tolerance=1e-7,
    inlet_profile=None,
) -> SolverOutput:
    """Solve the explicit natural-outlet contract; return four named grid fields.

    ``inlet_profile(y,z)`` optionally supplies the streamwise velocity for
    independent benchmark cases; the other two components and sidewalls
    are zero. The default is the preset's product-parabolic profile.
    The convection iteration is damped Picard; nonconvergence raises rather
    than clipping, returning a transient, or replacing NaNs. Only a modest
    laminar range (0 < Re <= 100) and positive finite lengths/Umax are in
    scope. Results include weak residual, flux and divergence diagnostics;
    these do not establish physical validation or grid convergence for all
    inputs. For production sizing, refine the mesh and compare benchmarks.
    """
    try:
        from skfem import (
            Basis,
            BilinearForm,
            ElementTetP1,
            ElementTetP2,
            ElementVector,
            FacetBasis,
            Functional,
            MeshTet,
            asm,
            condense,
            solve,
        )
        from skfem.helpers import ddot, div, dot, grad, mul
    except ImportError as exc:
        raise ImportError(
            "rectangular_duct_fem requires the optional pinneapple[duct] extra"
        ) from exc
    from scipy.sparse import bmat

    L, H, W = tuple(float(v) for v in lengths)
    lengths = (L, H, W)
    if not np.isfinite((L, H, W, Re, Umax)).all() or min(L, H, W, Re, Umax) <= 0 or Re > 100:
        raise NotImplementedError(
            "rectangular_duct_fem requires finite positive lengths/Umax and 0 < Re <= 100"
        )
    if len(elements) != 3 or any(int(v) != v or v < 2 for v in elements) or np.prod(elements) > 600:
        raise ValueError(
            "rectangular_duct_fem requires three element counts >= 2 and at most 600 tensor cells"
        )
    if not 0 < tolerance <= 1e-5 or maxiter < 1:
        raise ValueError("invalid Picard convergence tolerance or iteration limit")
    elements = tuple(int(v) for v in elements)
    nu = 1.0 / Re
    mesh = MeshTet.init_tensor(
        *(np.linspace(0.0, d, n + 1) for d, n in zip(lengths, elements, strict=True))
    )
    eps = 64 * np.finfo(float).eps

    def on_face(x, value, length):
        return np.isclose(x, value, rtol=0.0, atol=eps * length)

    mesh = mesh.with_boundaries(
        {
            "inlet": lambda x: on_face(x[0], 0.0, L),
            "outlet": lambda x: on_face(x[0], L, L),
            "walls": lambda x: (
                on_face(x[1], 0.0, H)
                | on_face(x[1], H, H)
                | on_face(x[2], 0.0, W)
                | on_face(x[2], W, W)
            ),
        }
    )
    eu, ep = ElementVector(ElementTetP2()), ElementTetP1()
    bu, bp = Basis(mesh, eu, intorder=4), Basis(mesh, ep, intorder=4)

    @BilinearForm
    def visc(u, v, w):
        return nu * ddot(grad(u), grad(v))

    @BilinearForm
    def conv(u, v, w):
        return dot(mul(grad(u), w["beta"]), v)

    @BilinearForm
    def continuity(u, q, w):
        return -q * div(u)

    A, B = asm(visc, bu), asm(continuity, bu, bp)
    D = bu.get_dofs({"inlet", "walls"}).all()
    ix = np.intersect1d(bu.get_dofs("inlet").all(), bu.split_indices()[0])
    fixed = np.zeros(bu.N + bp.N)
    y, z = bu.doflocs[1, ix], bu.doflocs[2, ix]
    vals = (
        16 * Umax * y * (H - y) * z * (W - z) / (H**2 * W**2)
        if inlet_profile is None
        else np.asarray(inlet_profile(y, z))
    )
    if vals.shape != y.shape or not np.isfinite(vals).all():
        raise ValueError("invalid inlet profile")
    # Never impose conflicting nonzero wall conditions at inlet edges.
    edge = on_face(y, 0.0, H) | on_face(y, H, H) | on_face(z, 0.0, W) | on_face(z, W, W)
    if np.any(np.abs(vals[edge]) > 1e-10 * Umax):
        raise ValueError("inlet profile must vanish where inlet meets no-slip walls")
    fixed[ix] = vals
    rhs = np.zeros_like(fixed)
    # Start from the mixed Stokes solution, then continue to convective flow.
    K = bmat([[A, B.T], [B, None]], format="csr")
    sol = solve(*condense(K, rhs, x=fixed, D=D))
    for _iteration in range(maxiter):
        if not np.isfinite(sol).all():
            raise RuntimeError("rectangular duct solve produced a nonfinite field")
        beta = sol[: bu.N]
        C = asm(conv, bu, beta=bu.interpolate(beta))
        K = bmat([[A + C, B.T], [B, None]], format="csr")
        nxt = solve(*condense(K, rhs, x=fixed, D=D))
        err = np.linalg.norm(nxt[: bu.N] - beta) / max(np.linalg.norm(nxt[: bu.N]), 1e-14)
        sol = 0.75 * nxt + 0.25 * sol
        if err < tolerance and np.isfinite(sol).all():
            break
    else:
        raise RuntimeError(f"rectangular duct Picard iteration did not converge ({err:g})")
    vel, pressure = sol[: bu.N], sol[bu.N :]
    # Reassemble the undamped nonlinear residual at the accepted solution.
    C = asm(conv, bu, beta=bu.interpolate(vel))
    free = np.setdiff1d(np.arange(bu.N), D)
    v_terms = (A @ vel, C @ vel, B.T @ pressure)
    scale = max(sum(np.linalg.norm(v[free]) for v in v_terms), 1e-14)
    residual = np.linalg.norm(sum(v_terms)[free]) / scale
    weak_div = np.linalg.norm(B @ vel)
    if not np.isfinite(residual) or residual > 1e-5:
        raise RuntimeError(
            f"rectangular duct weak momentum residual {residual:g} exceeds tolerance"
        )

    @Functional
    def flux(w):
        return dot(w["vel"], w.n)

    @Functional
    def divnorm(w):
        return div(w["vel"]) ** 2

    @Functional
    def traction_norm(w):
        t = nu * mul(grad(w["vel"]), w.n) - w["pressure"] * w.n
        return dot(t, t)

    face_flux = {}
    for face in ("inlet", "outlet", "walls"):
        fb = FacetBasis(mesh, eu, facets=mesh.boundaries[face], intorder=5)
        face_flux[face] = float(asm(flux, fb, vel=fb.interpolate(vel)))
    mass_error = abs(sum(face_flux.values())) / max(abs(face_flux["inlet"]), 1e-14)
    if not np.isfinite(mass_error) or mass_error > 1e-7:
        raise RuntimeError(f"rectangular duct mass balance error {mass_error:g}")
    divergence_rms = float(np.sqrt(asm(divnorm, bu, vel=bu.interpolate(vel)) / (L * H * W)))
    fb = FacetBasis(mesh, eu, facets=mesh.boundaries["outlet"], intorder=5)
    fp = FacetBasis(mesh, ep, facets=mesh.boundaries["outlet"], quadrature=fb.quadrature)
    outlet_traction_rms = float(
        np.sqrt(
            asm(traction_norm, fb, vel=fb.interpolate(vel), pressure=fp.interpolate(pressure))
            / (H * W)
        )
    )
    if not np.isfinite((weak_div, divergence_rms, outlet_traction_rms)).all():
        raise RuntimeError("rectangular duct diagnostic is not finite")
    # Sample the P2 fields at four subdivisions per element to reduce error
    # from the public reference API's subsequent trilinear interpolation.
    # Bound memory during unstructured-mesh point location.
    axes = {
        name: np.linspace(0.0, d, 4 * n + 1)
        for name, d, n in zip("xyz", lengths, elements, strict=True)
    }
    grid = np.stack([v.ravel() for v in np.meshgrid(*axes.values(), indexing="ij")])
    interps = [b.interpolator(c) for c, b in bu.split(vel)] + [bp.interpolator(pressure)]
    fields = [
        np.concatenate([f(grid[:, i : i + 512]) for i in range(0, grid.shape[1], 512)])
        for f in interps
    ]
    values = np.stack(fields, axis=-1).reshape(*(len(v) for v in axes.values()), 4)
    if not np.isfinite(values).all():
        raise RuntimeError("rectangular duct interpolation produced nonfinite values")
    return SolverOutput(
        result=torch.from_numpy(values.astype(np.float32)),
        losses={"steady_weak_residual": torch.tensor(residual)},
        extras={
            "method": "rectangular_duct_fem",
            "coords": axes,
            "reference_field_names": ("u", "v", "w", "p"),
            "reference_field_axis": -1,
            "outlet_contract": "nu*d_n u-p*n=0",
            "Re": float(Re),
            "nu": nu,
            "elements": elements,
            "velocity_dofs": int(bu.N),
            "pressure_dofs": int(bp.N),
            "tets": int(mesh.nelements),
            "output_grid_shape": values.shape[:-1],
            "picard_iterations": _iteration + 1,
            "picard_relative_change": float(err),
            "weak_momentum_residual": float(residual),
            "weak_continuity_norm": float(weak_div),
            "divergence_rms": divergence_rms,
            "face_flux": face_flux,
            "mass_balance_relative": mass_error,
            "outlet_traction_rms": outlet_traction_rms,
        },
    )


def solve_rectangular_duct_from_spec(spec, solver_params=None) -> SolverOutput:
    """Adapt only the explicit revised channel ProblemSpec, not the legacy outlet."""
    if (
        spec.name != "channel_flow_3d"
        or tuple(spec.coords) != ("x", "y", "z")
        or tuple(spec.fields) != ("u", "v", "w", "p")
        or spec.pde.kind != "navier_stokes_incompressible"
        or spec.meta.get("outlet_contract") != "natural_traction"
    ):
        raise NotImplementedError(
            "rectangular_duct_fem requires channel_flow_3d(outlet='natural_traction')"
        )
    conds = {c.name: c for c in spec.conditions}
    if set(conds) != {"inlet", "walls", "outlet_natural_traction"} or len(spec.conditions) != 3:
        raise NotImplementedError(
            "rectangular_duct_fem requires inlet, walls and natural traction only"
        )
    for name, kind, fields, tag in (
        ("inlet", "dirichlet", ("u", "v", "w"), "inlet"),
        ("walls", "dirichlet", ("u", "v", "w"), "walls"),
        ("outlet_natural_traction", "neumann", ("tx", "ty", "tz"), "outlet"),
    ):
        c = conds[name]
        if (
            c.kind != kind
            or tuple(c.fields) != fields
            or c.selector_type != "tag"
            or c.selector != {"tag": tag}
        ):
            raise NotImplementedError(f"unsupported duct boundary {name!r}")
    outlet = conds["outlet_natural_traction"]
    if outlet.traction_map != {"tx": "u", "ty": "v", "tz": "w"} or outlet.order != 1:
        raise NotImplementedError("unsupported duct outlet traction convention")
    if any(spec.domain_bounds[c][0] != 0.0 for c in "xyz"):
        raise NotImplementedError("duct must start at the registered origin")
    L, H, W = (float(spec.domain_bounds[c][1]) for c in "xyz")
    pde_params = dict(spec.pde.params)
    if set(pde_params) != {"Re"}:
        raise NotImplementedError("duct needs only Re; overrides to the PDE are not supported")
    Re = float(pde_params["Re"])
    params = dict(
        solver_params if solver_params is not None else spec.solver_spec.get("params", {})
    )
    if set(params) - {"nx", "ny", "nz", "maxiter", "tolerance"}:
        raise NotImplementedError("unknown rectangular duct solver parameter")
    elements = tuple(params.get(c, v) for c, v in zip(("nx", "ny", "nz"), (8, 4, 4), strict=True))
    if (
        not np.isfinite((L, H, W)).all()
        or min(L, H, W) <= 0
        or any(int(v) != v or v < 2 for v in elements)
        or np.prod(elements) > 600
    ):
        raise ValueError("invalid rectangular duct geometry or mesh size")
    nx, ny, nz = (int(v) for v in elements)
    # Check the actual boundary values on all P2 tensor face grid points.
    # This deliberately restricts the reference to the preset's product inlet.
    axes = [np.linspace(0.0, d, 2 * n + 1) for d, n in zip((L, H, W), (nx, ny, nz), strict=True)]
    Y, Z = np.meshgrid(axes[1], axes[2], indexing="ij")
    inlet_points = np.column_stack((np.zeros(Y.size), Y.ravel(), Z.ravel()))
    ctx = {"bounds": spec.domain_bounds}
    Umax = float(conds["inlet"].values(np.array([[0.0, H / 2, W / 2]]), ctx)[0, 0])
    expected = 16 * Umax * Y.ravel() * (H - Y.ravel()) * Z.ravel() * (W - Z.ravel()) / (H**2 * W**2)
    expected_vec = np.column_stack((expected, np.zeros((Y.size, 2))))
    if not np.allclose(
        conds["inlet"].values(inlet_points, ctx),
        expected_vec,
        rtol=1e-6,
        atol=1e-7 * max(1.0, Umax),
    ):
        raise NotImplementedError("inlet differs from the preset product-parabolic profile")
    outlet_points = inlet_points.copy()
    outlet_points[:, 0] = L
    if not np.allclose(outlet.values(outlet_points, ctx), 0.0, rtol=0.0, atol=1e-12):
        raise NotImplementedError("nonzero prescribed outlet traction unsupported")
    for dim, last in ((1, H), (2, W)):
        others = [j for j in range(3) if j != dim]
        points2 = np.meshgrid(*(axes[j] for j in others), indexing="ij")
        points = np.zeros((points2[0].size, 3))
        points[:, others] = np.column_stack([v.ravel() for v in points2])
        for v in (0.0, last):
            points[:, dim] = v
            if not np.allclose(conds["walls"].values(points, ctx), 0.0, rtol=0.0, atol=1e-12):
                raise NotImplementedError("moving/nonzero walls unsupported")
    return solve_rectangular_duct(
        lengths=(L, H, W),
        elements=(nx, ny, nz),
        Re=Re,
        Umax=Umax,
        maxiter=int(params.get("maxiter", 60)),
        tolerance=float(params.get("tolerance", 1e-7)),
    )
