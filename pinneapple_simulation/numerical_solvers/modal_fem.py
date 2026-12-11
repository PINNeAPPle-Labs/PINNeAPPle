"""NVH on the library's own finite-element meshes: mass, modes, and the frequency response a design sweep uses.

Every structural solver in the library was static (``solid_fem``, ``plane_stress_fem``, ``elasticity3d_fdm``) or
transient (``crash_fem``): a vibration question -- does this bracket's first mode sit below the excitation, does the
mount amplify at the motor order -- had no path. This module closes it on the meshes the library already builds.

Four pieces, each with the check that decides whether it is right:

* **Mass matrices** for the 8-node hexahedron of :mod:`pinneapple_simulation.numerical_solvers.solid_fem`, consistent
  and row-sum lumped (Zienkiewicz & Taylor, *The Finite Element Method*, 6th ed., vol. 2, sec. 11.3). The lumped
  matrix is checked against the element volume, and the assembled stiffness against rigid translation and rotation
  (a rigid field produces no elastic force).
* **The generalised eigenproblem** ``K phi = lambda M phi`` on the free DOFs, by shift-invert ``eigsh`` around a
  stated shift for a large model and by a dense solver for a small one (Bathe, *Finite Element Procedures*, 1996,
  sec. 10.3). It returns what a structural engineer asks for: frequency in Hz, modes normalised by mass, effective
  modal mass per direction and the cumulative mass participation (Chopra, *Dynamics of Structures*, 4th ed., 2012,
  sec. 13.4).
* **Harmonic response** by modal superposition with Rayleigh damping ``C = alpha M + beta K``, ``alpha`` and ``beta``
  mapped from a stated damping ratio at two stated frequencies (Chopra sec. 11.4), and a direct complex sweep
  ``(K + i omega C - omega^2 M) u = F`` as the independent check that does not use the modes at all.
* **Closed forms to hold it to**: a cantilever's first bending frequencies ``beta_n L`` = 1.875104, 4.694091,
  7.854757 (Blevins, *Formulas for Natural Frequency and Mode Shape*, 1979, table 8-1), a free-free body's six rigid
  modes at zero frequency (the test that catches a wrong mass matrix), and a single-DOF oscillator whose peak
  amplification is ``1 / (2 zeta)``.

    from pinneapple_simulation.numerical_solvers.modal_fem import box_mesh, solve_modes, harmonic_response

    mesh = box_mesh(1.0, 0.05, 0.01, 40, 3, 1)          # a 1 m steel strip, 50 x 10 mm
    modes = solve_modes(mesh, E=210e9, nu=0.3, rho=7850, fixed=mesh.face_nodes("x-"), n_modes=3)
    modes.frequencies_hz                                # the first three bending frequencies
    modes.participation["z"]                            # how much of the z mass the first modes carry

A note on what this is not: the hexahedron is a first-order element, so the modes converge from above slowly, and the
bending frequencies below are reported with the mesh they were computed on. The incompatible-mode stiffness of
``solid_fem`` is used by default because plain C3D8 elements lock in bending; the mass is not condensed with it.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from .solid_fem import _N, HexMesh, SolidFEM, _dN

__all__ = [
    "hex_mass", "assemble_mass", "assemble_stiffness", "free_dofs", "total_mass", "ModalResult", "solve_modes",
    "rayleigh_coefficients", "harmonic_response", "direct_harmonic", "cantilever_frequencies",
    "plate_frequencies", "rigid_body_residual", "box_mesh", "tri_mass", "assemble_mass_plane",
    "plane_stress_rigid_body_residual", "box_tri_mesh", "solve_modes_plane",
]

_GPS = np.array([[a, b, c] for c in (-1.0, 1.0) for b in (-1.0, 1.0) for a in (-1.0, 1.0)])


def box_mesh(L: float, W: float, H: float, nx: int, ny: int, nz: int, origin=(0.0, 0.0, 0.0)) -> HexMesh:
    """Re-export of :func:`solid_fem.box_mesh` so this module is self-contained for a caller."""
    from .solid_fem import box_mesh as _box

    return _box(L, W, H, nx, ny, nz, origin)


def hex_mass(X: np.ndarray, rho: float, *, lumped: bool = False) -> np.ndarray:
    """Mass matrix of an 8-node hexahedron, ``(24, 24)`` with three translations per node.

    ``X`` is ``(8, 3)`` node coordinates in the element's numbering; the integration is 2x2x2 Gauss, exact for the
    trilinear shape functions. Consistent by default (a full matrix, coupling the nodes of an element); with
    ``lumped=True`` the row sums of the consistent matrix land on the diagonal, the standard row-sum rule.
    """
    X = np.asarray(X, dtype=float).reshape(8, 3)
    Me = np.zeros((24, 24))
    for xi in _GPS:
        N = _N(xi)
        det = float(np.linalg.det(np.einsum("ak,mai->mki", _dN(xi), X[None])[0]))
        Me += rho * np.kron(np.outer(N, N), np.eye(3)) * det
    if lumped:
        Me = np.diag(Me.sum(axis=1))
    return Me


def assemble_mass(mesh: HexMesh, rho: float, *, lumped: bool = False) -> sp.csr_matrix:
    """Global mass matrix ``(3n, 3n)`` of a hex mesh."""
    X = mesh.nodes[mesh.elements]
    dof = (3 * mesh.elements[:, :, None] + np.arange(3)).reshape(len(mesh.elements), 24)
    n = 3 * len(mesh.nodes)
    M = sp.csr_matrix((n, n))
    for e in range(len(X)):
        me = hex_mass(X[e], rho, lumped=lumped)
        M = M + sp.coo_matrix((me.ravel(), (np.repeat(dof[e], 24), np.tile(dof[e], 24))), shape=(n, n))
    return M.tocsr()


def assemble_stiffness(mesh: HexMesh, E: float, nu: float, *, incompatible: bool = True) -> sp.csr_matrix:
    """Global stiffness matrix ``(3n, 3n)``, assembled by ``solid_fem``'s own element routine."""
    model = SolidFEM(mesh=mesh, E=E, nu=nu, incompatible=incompatible)
    K_e = model._element_matrices()[0]
    dof = (3 * mesh.elements[:, :, None] + np.arange(3)).reshape(len(mesh.elements), 24)
    n = 3 * len(mesh.nodes)
    rows = np.repeat(dof, 24, axis=1).ravel()
    cols = np.tile(dof, (1, 24)).ravel()
    return sp.coo_matrix((K_e.ravel(), (rows, cols)), shape=(n, n)).tocsr()


def free_dofs(mesh: HexMesh, fixed=(), *, dofs=(0, 1, 2), fixed_dofs=None) -> np.ndarray:
    """The DOFs left free by a set of fully or partially fixed nodes.

    ``fixed`` are nodes whose ``dofs`` translations are held. For a support that holds one direction only (the
    ``w`` of a simply supported plate, say), pass the DOF indices directly in ``fixed_dofs``.
    """
    n = 3 * len(mesh.nodes)
    blocked = np.zeros(n, bool)
    fixed = np.atleast_1d(np.asarray(fixed, dtype=int))
    if fixed.size:
        for d in dofs:
            blocked[3 * fixed + d] = True
    if fixed_dofs is not None:
        blocked[np.asarray(fixed_dofs, dtype=int)] = True
    return np.nonzero(~blocked)[0]


def total_mass(mesh: HexMesh, rho: float) -> float:
    """``rho`` times the mesh volume: the number the lumped mass matrix has to add up to."""
    X = mesh.nodes[mesh.elements]
    vol = 0.0
    for e in range(len(X)):
        for xi in _GPS:
            vol += float(np.linalg.det(np.einsum("ak,mai->mki", _dN(xi), X[e][None])[0]))
    return rho * vol


def rigid_body_residual(mesh: HexMesh, E: float, nu: float, *, incompatible: bool = True) -> dict:
    """``max |K r| / max |K| / |r|`` for a rigid translation and a rigid rotation: zero for a correct stiffness.

    This is the check that catches an assembled stiffness acting on a field that should cost no energy, and it is
    reported for every modal solve.
    """
    K = assemble_stiffness(mesh, E, nu, incompatible=incompatible)
    n = len(mesh.nodes)
    xyz = mesh.nodes - mesh.nodes.mean(axis=0)
    out = {}
    for name, r in (("translation_x", np.tile([1.0, 0.0, 0.0], n)),
                    ("rotation_z", np.stack([-xyz[:, 1], xyz[:, 0], np.zeros(n)], axis=1).ravel())):
        r = r / np.linalg.norm(r)
        out[name] = float(np.linalg.norm(K @ r) / (abs(K).max() or 1.0))
    return out


class ModalResult:
    """The modes of one model: frequencies, mass-normalised shapes, effective mass and participation.

    ``modes`` is ``(3n, k)``, each column normalised so that ``phi^T M phi = 1``; ``effective_mass`` holds, per
    direction, ``Gamma_i^2`` with ``Gamma_i = phi_i^T M r_d`` (Chopra sec. 13.4); ``participation`` is the
    cumulative share of the model's mass in that direction carried by the first ``i+1`` modes.
    """

    def __init__(self, mesh: HexMesh, frequencies_hz: np.ndarray, modes: np.ndarray, effective_mass: dict,
                 participation: dict, info: dict):
        self.mesh = mesh
        self.frequencies_hz = np.asarray(frequencies_hz, dtype=float)
        self.modes = np.asarray(modes, dtype=float)
        self.effective_mass = effective_mass
        self.participation = participation
        self.info = info

    @property
    def n_modes(self) -> int:
        return len(self.frequencies_hz)

    @property
    def omega(self) -> np.ndarray:
        """Angular frequencies, rad/s."""
        return 2.0 * np.pi * self.frequencies_hz

    def mode_at(self, node: int) -> np.ndarray:
        """The displacement of one node in every mode, ``(k, 3)`` (3-D meshes; a plane solve has no mesh here)."""
        if self.mesh is None:
            raise ValueError("this result came from a plane-stress mesh: index `modes` directly")
        return self.modes[3 * node: 3 * node + 3].T

    def __repr__(self) -> str:
        f = ", ".join(f"{v:.2f}" for v in self.frequencies_hz[:6])
        return f"ModalResult({self.n_modes} modes, f [Hz] = {f}, dofs={self.info.get('dofs')})"


def _generalized_modes(K, M, free: np.ndarray, k: int, shift: float, dense_max: int):
    """The lowest ``k`` solutions of ``K phi = lambda M phi`` on ``free``, mass-normalised.

    Dense (every mode, robust on a singular free-free stiffness) up to ``dense_max`` free DOFs, shift-invert
    ``eigsh`` above it. Returns ``(lambda, vectors on the free DOFs, how)``.
    """
    n_all = K.shape[0]
    Kf, Mf = K[free][:, free].tocsc(), M[free][:, free].tocsc()
    free_free = len(free) == n_all
    if len(free) <= dense_max or free_free:
        lam, vec = sla.eigh(Kf.toarray(), Mf.toarray())
        lam, vec = lam[:k], vec[:, :k]
        how = "dense"
    else:
        lam, vec = spl.eigsh(Kf, k=k, M=Mf, sigma=shift, which="LM")
        order = np.argsort(lam)
        lam, vec = lam[order], vec[:, order]
        how = "shift-invert eigsh"
    for i in range(vec.shape[1]):
        s = float(np.sqrt(vec[:, i] @ (Mf @ vec[:, i])))
        vec[:, i] /= s if s > 0 else 1.0
    return np.clip(lam, 0.0, None), vec, how


def solve_modes(mesh: HexMesh, *, E: float, nu: float, rho: float, fixed=(), n_modes: int = 6,
                shift: float = 0.0, incompatible: bool = True, dense_max: int = 1500,
                checks: bool = True, fixed_dofs=None) -> ModalResult:
    """The first ``n_modes`` modes of ``K phi = lambda M phi`` on the free DOFs.

    ``fixed`` are the nodes whose three translations are held (a clamped face, a mount); ``fixed_dofs`` holds
    individual DOF indices instead, for a support that constrains one direction only. With no fixed node at all the
    model is free-free: the six rigid modes come out at zero frequency, which is the check that the mass matrix is
    right. ``shift`` is the shift of the shift-invert iteration (rad^2/s^2): 0 for the lowest modes, a positive
    value to look above a gap. The solver is dense (a full eigensolve, every mode) for a model up to ``dense_max``
    free DOFs and sparse otherwise.
    """
    n = len(mesh.nodes)
    K = assemble_stiffness(mesh, E, nu, incompatible=incompatible)
    M = assemble_mass(mesh, rho)
    free = free_dofs(mesh, fixed, fixed_dofs=fixed_dofs)
    k = min(int(n_modes), len(free) - 1)
    if k < 1:
        raise ValueError("no free DOF left: every node is fixed")

    omega2, vec, how = _generalized_modes(K, M, free, k, shift, dense_max)
    freq = np.sqrt(omega2) / (2.0 * np.pi)

    full = np.zeros((3 * n, vec.shape[1]))
    full[free] = vec
    eff, part = {}, {}
    m_total = total_mass(mesh, rho)
    for d, name in enumerate("xyz"):
        r = np.zeros(3 * n)
        r[d::3] = 1.0
        gamma = full.T @ (M @ r)                      # (k,) participation factors
        eff[name] = gamma ** 2
        part[name] = np.cumsum(gamma ** 2) / m_total if m_total > 0 else np.zeros_like(gamma)
    info = {"dofs": 3 * n, "free_dofs": len(free), "solver": how, "E": E, "nu": nu, "rho": rho,
            "incompatible": incompatible, "total_mass": m_total,
            "lambda_min": float(omega2[0]) if len(omega2) else None}
    if checks:
        info["rigid_body"] = rigid_body_residual(mesh, E, nu, incompatible=incompatible)
    return ModalResult(mesh, freq, full, eff, part, info)


def solve_modes_plane(V, F, *, E: float, nu: float, rho: float, thickness: float, fixed=(), n_modes: int = 6,
                      dense_max: int = 4000, fixed_dofs=None) -> ModalResult:
    """In-plane modes of a plane-stress triangle mesh: the same eigenproblem, two DOFs per node.

    ``fixed`` maps ``"x"`` / ``"y"`` to the nodes held in that direction (the contract
    ``plane_stress_fem.solve_plane_stress`` uses), or ``fixed_dofs`` holds individual DOF indices.
    """
    from .plane_stress_fem import _b_matrices

    V, F = np.asarray(V, dtype=float)[:, :2], np.asarray(F, dtype=int)
    B, A, s = _b_matrices(V, F)
    if np.any(s < 0):
        F = F.copy()
        F[s < 0] = F[s < 0][:, [0, 2, 1]]
        B, A, _ = _b_matrices(V, F)
    D = E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    Ke = thickness * A[:, None, None] * np.einsum("mki,kl,mlj->mij", B, D, B)
    dof = np.stack([2 * F, 2 * F + 1], -1).reshape(len(F), 6)
    n = 2 * len(V)
    K = sp.coo_matrix((Ke.ravel(), (np.repeat(dof, 6, 1).ravel(), np.tile(dof, (1, 6)).ravel())), (n, n)).tocsr()
    M = assemble_mass_plane(V, F, thickness, rho)
    blocked = np.zeros(n, bool)
    for direction, nodes in (fixed or {}).items():
        d = {"x": 0, "y": 1}[direction]
        blocked[2 * np.asarray(nodes, dtype=int) + d] = True
    if fixed_dofs is not None:
        blocked[np.asarray(fixed_dofs, dtype=int)] = True
    free = np.nonzero(~blocked)[0]
    k = min(int(n_modes), len(free) - 1)
    if k < 1:
        raise ValueError("no free DOF left: every node is fixed")
    omega2, vec, how = _generalized_modes(K, M, free, k, 0.0, dense_max)
    freq = np.sqrt(omega2) / (2.0 * np.pi)
    full = np.zeros((n, vec.shape[1]))
    full[free] = vec
    m_total = float(rho * thickness * A.sum())
    eff, part = {}, {}
    for d, name in enumerate("xy"):
        r = np.zeros(n)
        r[d::2] = 1.0
        gamma = full.T @ (M @ r)
        eff[name] = gamma ** 2
        part[name] = np.cumsum(gamma ** 2) / m_total if m_total > 0 else np.zeros_like(gamma)
    return ModalResult(None, freq, full, eff, part,
                       {"dofs": n, "free_dofs": len(free), "solver": how, "E": E, "nu": nu, "rho": rho,
                        "thickness": thickness, "total_mass": m_total})


def rayleigh_coefficients(zeta_a: float, f_a: float, zeta_b: float, f_b: float) -> tuple[float, float]:
    """``(alpha, beta)`` of ``C = alpha M + beta K`` from the damping ratio at two frequencies (Chopra sec. 11.4).

    ``zeta(omega) = alpha / (2 omega) + beta omega / 2``; two pairs determine the line. The same ``zeta`` at both
    frequencies is the standard "one damping ratio everywhere" case, ``alpha = zeta omega`` and ``beta = zeta /
    omega``, which the two-point solve returns in the limit -- so it is taken directly instead of dividing by a
    frequency difference that goes to zero.
    """
    if f_a <= 0 or f_b <= 0:
        raise ValueError("the two frequencies must be positive")
    w_a, w_b = 2.0 * np.pi * f_a, 2.0 * np.pi * f_b
    if abs(w_a - w_b) <= 1e-12 * max(w_a, w_b):
        if abs(zeta_a - zeta_b) > 1e-12:
            raise ValueError("one frequency with two damping ratios has no Rayleigh line: give two frequencies")
        return float(zeta_a * w_a), float(zeta_a / w_a)
    A = np.array([[1.0 / w_a, w_a], [1.0 / w_b, w_b]])
    alpha, beta = np.linalg.solve(A, 2.0 * np.array([zeta_a, zeta_b]))
    return float(alpha), float(beta)


def harmonic_response(modes: ModalResult, driven, freqs_hz, *, damping=(0.02, 1.0, 0.02, 5.0)) -> dict:
    """Frequency response at the driven DOFs by modal superposition, with Rayleigh damping.

    ``driven`` is a sequence of ``(node, direction, force)`` with the direction in 0/1/2 (x/y/z) and the force in
    newtons; ``damping`` is ``(zeta_a, f_a, zeta_b, f_b)``. Returns the complex displacement at every driven DOF,
    its magnitude and phase, on the requested frequencies in Hz.
    """
    if len(damping) != 4:
        raise ValueError("damping is (zeta_a, f_a, zeta_b, f_b)")
    alpha, beta = rayleigh_coefficients(*damping)
    n = 3 * len(modes.mesh.nodes)
    F = np.zeros(n)
    dofs = []
    for node, d, force in driven:
        j = 3 * int(node) + int(d)
        F[j] += float(force)
        dofs.append(j)
    dofs = np.asarray(dofs, dtype=int)
    f = np.asarray(freqs_hz, dtype=float)
    w = 2.0 * np.pi * f
    wn = modes.omega
    zeta = alpha / (2.0 * wn) + beta * wn / 2.0
    q = modes.modes.T @ F                                   # modal force, (k,)
    U = np.zeros((len(f), n), dtype=complex)
    for i in range(modes.n_modes):
        denom = (wn[i] ** 2 - w ** 2) + 2j * zeta[i] * wn[i] * w
        U += np.outer(1.0 / denom, modes.modes[:, i]) * q[i]
    disp = U[:, dofs]
    return {"freqs_hz": f, "displacement": disp, "magnitude": np.abs(disp), "phase_deg": np.degrees(np.angle(disp)),
            "dofs": dofs, "rayleigh": {"alpha": alpha, "beta": beta}, "zeta": zeta}


def direct_harmonic(mesh: HexMesh, *, E: float, nu: float, rho: float, fixed=(), driven, freqs_hz,
                    damping=(0.02, 1.0, 0.02, 5.0), incompatible: bool = True) -> dict:
    """The same response solved directly, ``(K + i omega C - omega^2 M) u = F``, on the full free system.

    This is the independent check of :func:`harmonic_response`: it never forms the modes, so agreement between the
    two is evidence for both.
    """
    alpha, beta = rayleigh_coefficients(*damping)
    K = assemble_stiffness(mesh, E, nu, incompatible=incompatible)
    M = assemble_mass(mesh, rho)
    C = alpha * M + beta * K
    free = free_dofs(mesh, fixed)
    n = 3 * len(mesh.nodes)
    F = np.zeros(n, dtype=complex)
    dofs = []
    for node, d, force in driven:
        j = 3 * int(node) + int(d)
        F[j] += float(force)
        dofs.append(j)
    dofs = np.asarray(dofs, dtype=int)
    Kf, Mf, Cf = K[free][:, free].tocsc(), M[free][:, free].tocsc(), C[free][:, free].tocsc()
    Ff = F[free]
    out = np.zeros((len(freqs_hz), len(dofs)), dtype=complex)
    for i, f in enumerate(np.asarray(freqs_hz, dtype=float)):
        w = 2.0 * np.pi * f
        A = (Kf + 1j * w * Cf - w ** 2 * Mf).tocsc()
        u = np.zeros(n, dtype=complex)
        u[free] = spl.spsolve(A, Ff)
        out[i] = u[dofs]
    return {"freqs_hz": np.asarray(freqs_hz, dtype=float), "displacement": out, "magnitude": np.abs(out),
            "phase_deg": np.degrees(np.angle(out)), "dofs": dofs, "rayleigh": {"alpha": alpha, "beta": beta}}


#: Roots of ``1 + cosh(beta L) cos(beta L) = 0`` for the first three bending modes of a cantilever
#: (Blevins, *Formulas for Natural Frequency and Mode Shape*, 1979, table 8-1).
CANTILEVER_BETA_L = (1.875104068711961, 4.694091132974175, 7.854757438237613)


def cantilever_frequencies(E: float, rho: float, L: float, b: float, h: float,
                           n_modes: int = 3) -> np.ndarray:
    """Bending frequencies of a slender cantilever, ``f_n = (beta_n L)^2 / (2 pi L^2) sqrt(E I / (rho A))``.

    Euler-Bernoulli, bending about the axis of the ``b`` side, with ``I = b h^3 / 12`` and ``A = b h``.
    """
    inertia = b * h ** 3 / 12.0
    area = b * h
    c = np.sqrt(E * inertia / (rho * area))
    return np.array([(bl ** 2) / (2.0 * np.pi * L ** 2) * c for bl in CANTILEVER_BETA_L[:n_modes]])


def plate_frequencies(E: float, nu: float, rho: float, a: float, b: float, h: float,
                      modes=((1, 1), (2, 1), (2, 2))) -> list[tuple[tuple[int, int], float]]:
    """Frequencies of a simply supported rectangular plate, ``w = 0`` on all four edges.

    ``f_mn = (pi / 2) sqrt(D / (rho h)) (m^2 / a^2 + n^2 / b^2)`` with ``D = E h^3 / (12 (1 - nu^2))``
    (Leissa, *Vibration of Plates*, NASA SP-160, 1969, ch. 4, the simply supported case).
    """
    D = E * h ** 3 / (12.0 * (1.0 - nu ** 2))
    c = np.pi / 2.0 * np.sqrt(D / (rho * h))
    return [((int(m), int(n)), float(c * (m ** 2 / a ** 2 + n ** 2 / b ** 2))) for m, n in modes]


# ------------------------------------------------------------------ plane stress (triangle) mass
def tri_mass(X: np.ndarray, thickness: float, rho: float, *, lumped: bool = False) -> np.ndarray:
    """Mass matrix of a 3-node plane-stress triangle, ``(6, 6)`` with two translations per node.

    Consistent: ``rho t A / 12 [[2,0,1,0,1,0], ...]`` -- the shape functions of a triangle are linear, so the
    integral is exact in closed form (Zienkiewicz & Taylor, 6th ed., vol. 2, sec. 11.2). Lumped: ``rho t A / 3`` on
    each of the six diagonal entries, the row-sum rule again.
    """
    X = np.asarray(X, dtype=float).reshape(3, 2)
    u, v = X[1] - X[0], X[2] - X[0]
    area = 0.5 * abs(u[0] * v[1] - u[1] * v[0])          # 2-D cross product
    if area <= 0:
        raise ValueError("degenerate triangle: zero area")
    m = rho * thickness * area
    if lumped:
        return np.eye(6) * (m / 3.0)
    pattern = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]], dtype=float) / 12.0 * m
    return np.kron(pattern, np.eye(2))


def assemble_mass_plane(V: np.ndarray, F: np.ndarray, thickness: float, rho: float, *,
                        lumped: bool = False) -> sp.csr_matrix:
    """Global mass matrix ``(2n, 2n)`` of a plane-stress triangle mesh."""
    V, F = np.asarray(V, dtype=float)[:, :2], np.asarray(F, dtype=int)
    dof = np.stack([2 * F, 2 * F + 1], -1).reshape(len(F), 6)
    n = 2 * len(V)
    rows = np.repeat(dof, 6, axis=1).ravel()
    cols = np.tile(dof, (1, 6)).ravel()
    vals = np.concatenate([tri_mass(V[f], thickness, rho, lumped=lumped).ravel() for f in F])
    return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def plane_stress_rigid_body_residual(V, F, *, E: float, nu: float, thickness: float) -> dict:
    """The same rigid-body check as :func:`rigid_body_residual`, for the plane-stress triangle stiffness.

    The stiffness is the one ``plane_stress_fem`` assembles, so this checks the pairing that matters: a rigid
    in-plane translation or rotation must cost no energy in the element the mass matrix belongs to.
    """
    from .plane_stress_fem import _b_matrices

    V, F = np.asarray(V, dtype=float)[:, :2], np.asarray(F, dtype=int)
    B, A, s = _b_matrices(V, F)
    if np.any(s < 0):
        F = F.copy()
        F[s < 0] = F[s < 0][:, [0, 2, 1]]
        B, A, _ = _b_matrices(V, F)
    D = E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    Ke = thickness * A[:, None, None] * np.einsum("mki,kl,mlj->mij", B, D, B)
    dof = np.stack([2 * F, 2 * F + 1], -1).reshape(len(F), 6)
    n = 2 * len(V)
    K = sp.coo_matrix((Ke.ravel(), (np.repeat(dof, 6, 1).ravel(), np.tile(dof, (1, 6)).ravel())), (n, n)).tocsr()
    xy = V - V.mean(axis=0)
    out = {}
    for name, r in (("translation_x", np.tile([1.0, 0.0], len(V))),
                    ("rotation_z", np.stack([-xy[:, 1], xy[:, 0]], axis=1).ravel())):
        r = r / np.linalg.norm(r)
        out[name] = float(np.linalg.norm(K @ r) / (abs(K).max() or 1.0))
    return out


def box_tri_mesh(a: float, b: float, nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    """A structured triangle mesh of ``[0, a] x [0, b]``: ``(nodes (n,2), triangles (m,3))``."""
    xs, ys = np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = np.stack([X.ravel(), Y.ravel()], axis=1)
    nid = lambda i, j: i * (ny + 1) + j                                        # noqa: E731
    F = []
    for i in range(nx):
        for j in range(ny):
            n0, n1, n2, n3 = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            F += [[n0, n1, n2], [n0, n2, n3]]
    return V, np.asarray(F, dtype=int)
