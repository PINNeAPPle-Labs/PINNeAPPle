"""Civil industrial surface-PM servo: refined nonlinear magnetostatic reference and evidence."""

from dataclasses import dataclass

import numpy as np

from pinneapple_simulation.electromagnetics.analytic import wire_field
from pinneapple_simulation.electromagnetics.constants import MU0
from pinneapple_simulation.electromagnetics.fem import Geometry, solve_magnetostatic
from pinneapple_simulation.electromagnetics.machine import SPMMachine
from pinneapple_simulation.electromagnetics.materials import NU0
from pinneapple_simulation.electromagnetics.mesh import Ring, polar_mesh

LIMITATIONS = (
    "Ordinary civilian industrial servo, 2D nonlinear magnetostatics on illustrative monotone steel "
    "B-H curve, constant prescribed magnet/copper temperatures with illustrative Br/resistivity slopes, "
    "shaft and slotted stator, fixed pole/slot topology. Active-stack instantaneous copper I²R only; "
    "no end turns, speed-dependent losses, demagnetization, temperature feedback, AC drive/PWM, "
    "mechanics, rated torque, efficiency, motor qualification or experimental claim."
)


@dataclass(frozen=True)
class ServoMagneticConfig:
    rotor_radius_m: float = 0.040
    shaft_radius_m: float = 0.012
    magnet_thickness_m: float = 0.004
    airgap_m: float = 0.001
    slot_depth_m: float = 0.015
    stator_outer_radius_m: float = 0.080
    stack_length_m: float = 0.05
    remanence_293k_t: float = 1.2
    magnet_temperature_k: float = 323.15
    copper_temperature_k: float = 333.15
    fill_factor: float = 0.45
    phase_current_peak_a: float = 12.0
    rotor_angle_rad: float = 0.04
    current_advance_rad: float = 0.0
    n_theta: int = 192
    radial_refinement: int = 1

    def validate(self):
        vals = [
            self.rotor_radius_m,
            self.shaft_radius_m,
            self.magnet_thickness_m,
            self.airgap_m,
            self.slot_depth_m,
            self.stator_outer_radius_m,
            self.stack_length_m,
            self.remanence_293k_t,
            self.magnet_temperature_k,
            self.copper_temperature_k,
            self.fill_factor,
            self.phase_current_peak_a,
        ]
        if (
            not np.isfinite(vals).all()
            or min(vals) <= 0
            or not (
                self.shaft_radius_m < self.rotor_radius_m / 2
                and self.stator_outer_radius_m
                > self.rotor_radius_m
                + self.magnet_thickness_m
                + self.airgap_m
                + 0.001
                + self.slot_depth_m
                + 0.005
                and 0 < self.fill_factor <= 0.7
                and 273 <= self.magnet_temperature_k <= 373
                and 273 <= self.copper_temperature_k <= 393
                and self.phase_current_peak_a <= 25
                and np.isfinite([self.rotor_angle_rad, self.current_advance_rad]).all()
                and self.n_theta % 192 == 0
                and self.radial_refinement >= 1
            )
        ):
            raise ValueError("unsupported civil servo geometry, material or prescribed state")


class RefinedServo(SPMMachine):
    """Keep real ring interfaces and one moving band; subdivide remaining radial layers."""

    def __init__(self, radial_refinement=1, **kwargs):
        self.radial_refinement = radial_refinement
        super().__init__(**kwargs)

    def _make_rings(self):
        rings = super()._make_rings()
        out = [rings[0]]
        for a, b in zip(rings[:-1], rings[1:], strict=True):
            if a.r > 0 and a.rotating == b.rotating:
                for j in range(1, self.radial_refinement):
                    out.append(
                        Ring(
                            a.r + (b.r - a.r) * j / self.radial_refinement,
                            max(a.n, b.n),
                            rotating=b.rotating,
                        )
                    )
            out.append(b)
        return out

    def _classify(self, layer, r, phi):
        # Material interfaces are ring radii, not triangle centroid approximations of curved surfaces.
        r = 0.5 * (self._rings[layer].r + self._rings[layer + 1].r)
        if r < self.rotor_core_inner:
            return "shaft"
        return super()._classify(layer, r, phi)


def machine(c):
    c.validate()
    br = c.remanence_293k_t * (1 - 0.0011 * (c.magnet_temperature_k - 293.15))
    return RefinedServo(
        radial_refinement=c.radial_refinement,
        pole_pairs=2,
        slots=24,
        r_rotor=c.rotor_radius_m,
        rotor_core_inner=c.shaft_radius_m,
        magnet_thickness=c.magnet_thickness_m,
        magnet_arc=0.75,
        magnetization="radial",
        Br=br,
        airgap=c.airgap_m,
        tooth_tip=0.001,
        slot_opening=0.25,
        slot_width=0.5,
        slot_depth=c.slot_depth_m,
        r_out=c.stator_outer_radius_m,
        length=c.stack_length_m,
        turns_per_slot=20.0,
        n_theta=c.n_theta,
        rotor_core_layers=5,
        gap_layers=2,
    )


def _phase_angle(psi):
    a = np.exp(2j * np.pi / 3)
    return float(np.angle((2 / 3) * (psi[0] + a * psi[1] + a * a * psi[2])))


def _replay(m, mesh, A, currents, theta):
    """Independent element weak form and functional from archived nodal potential."""
    g = Geometry.of(mesh)
    if (
        A.shape != (mesh.n_nodes,)
        or not np.isfinite(A).all()
        or np.max(np.abs(A[mesh.boundary])) > 1e-12
    ):
        raise ValueError("invalid magnetic potential or boundary")
    tr = mesh.tris
    aa = A[tr]
    B = np.column_stack((np.sum(aa * g.gy, axis=1), -np.sum(aa * g.gx, axis=1)))
    B2 = np.sum(B * B, axis=1)
    nu0, nl = m._materials(mesh, None)
    nu = nu0.copy()
    w = 0.5 * nu0 * B2
    for mask, curve in nl:
        nu[mask] = curve.nu(B2[mask])
        w[mask] = curve.energy(B2[mask])
    rem = m._magnet_br(mesh, theta)
    J = m.current_density(mesh, g, currents)
    internal = g.area[:, None] * nu[:, None] * (B[:, 0, None] * g.gy - B[:, 1, None] * g.gx)
    external = g.area[:, None] * (
        J[:, None] / 3 + nu0[:, None] * (rem[:, 0, None] * g.gy - rem[:, 1, None] * g.gx)
    )
    f = np.bincount(tr.ravel(), weights=external.ravel(), minlength=mesh.n_nodes)
    k = np.bincount(tr.ravel(), weights=internal.ravel(), minlength=mesh.n_nodes)
    free = np.ones(mesh.n_nodes, bool)
    free[mesh.boundary] = False
    weak = np.linalg.norm((k - f)[free]) / max(np.linalg.norm(f[free]), 1e-15)
    pi = np.sum(g.area * (w - nu0 * np.sum(rem * B, axis=1) - J * aa.mean(axis=1)))
    work = float(np.dot(A, k))
    source = float(np.dot(A, f))
    energy_balance = abs(work - source) / max(abs(work), abs(source), 1e-12)
    # Discrete curl is divergence-free across interior edges: shared normal component continuity.
    edge_pairs = np.concatenate((tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]]), axis=0)
    edge_B = np.tile(B, (3, 1))
    edge_pairs = np.sort(edge_pairs, axis=1)
    order = np.lexsort(edge_pairs.T)
    edge_pairs = edge_pairs[order]
    edge_B = edge_B[order]
    shared = np.all(edge_pairs[:-1] == edge_pairs[1:], axis=1)
    a, b = edge_pairs[:-1][shared].T
    tangent = mesh.points[b] - mesh.points[a]
    nvec = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    nvec /= np.linalg.norm(nvec, axis=1)[:, None]
    jump = np.max(np.abs(np.sum((edge_B[:-1][shared] - edge_B[1:][shared]) * nvec, axis=1)))
    div = jump / max(np.max(np.linalg.norm(B, axis=1)), 1e-12)
    return B, J, nu, float(pi), float(weak), float(energy_balance), float(div), g


def annular_torques(m, mesh, B, g):
    """Re-evaluate Maxwell traction over both fixed-topology air-gap annuli."""
    ctr = mesh.centroids()
    rr = np.linalg.norm(ctr, axis=1)
    gap = mesh.mask("gap")
    values = []
    for lo, hi in m.gap_annuli():
        ids = np.flatnonzero(gap & (rr > lo) & (rr < hi))
        p = mesh.points[mesh.tris[ids]]
        q = 0.5 * (p + p[:, [1, 2, 0]])
        x, y = q[:, :, 0], q[:, :, 1]
        rad = np.hypot(x, y)
        bx, by = B[ids, 0, None], B[ids, 1, None]
        val = np.sum(g.area[ids] * np.mean((bx * x + by * y) * (by * x - bx * y) / rad, axis=1))
        values.append(float(m.length * val / (MU0 * (hi - lo))))
    return np.asarray(values)


def copper_loss(c, m, mesh, g, J, currents):
    sigma = 5.8e7 / (1 + 0.00393 * (c.copper_temperature_k - 293.15))
    field = float(c.stack_length_m * np.sum(g.area * J**2) / (sigma * c.fill_factor))
    independent = 0.0
    current_error = 0.0
    for side in m.coil_sides():
        mask = mesh.mask(side.region)
        area = g.area[mask].sum()
        prescribed = side.sign * side.turns * currents[side.phase]
        independent += c.stack_length_m * prescribed**2 / (sigma * c.fill_factor * area)
        current_error = max(current_error, abs(np.sum(J[mask] * g.area[mask]) - prescribed))
    return field, float(abs(field - independent) / max(field, 1e-12)), float(current_error)


def solve(c=ServoMagneticConfig()):
    m = machine(c)
    zero = m.solve(0.0, (0.0, 0.0, 0.0), tol=1e-9)
    psi = m.flux_linkage(zero)
    phi = _phase_angle(psi)
    currents = m.phase_currents(
        c.rotor_angle_rad, c.phase_current_peak_a, c.current_advance_rad, phi0=phi
    )
    ms = m.solve(c.rotor_angle_rad, currents, tol=1e-9)
    loss, _, _ = copper_loss(c, m, ms.mesh, ms.sol.geometry, ms.J, currents)
    out = dict(
        points_m=ms.mesh.points,
        triangles=ms.mesh.tris,
        region=ms.mesh.region,
        layer=ms.mesh.layer,
        potential_wb_m=ms.A,
        flux_t=ms.B,
        current_density_a_m2=ms.J,
        reluctivity_m_h=ms.sol.nu,
        no_load_potential_wb_m=zero.A,
        no_load_flux_linkage_wb_turn=psi,
        phase_currents_a=np.asarray(currents),
        coenergy_j=np.asarray(m.length * ms.sol.coenergy),
        torque_nm=np.asarray(m.torque(ms)),
        active_copper_loss_w=np.asarray(loss),
    )
    audit(c, out)
    return out


def audit(c, r):
    m = machine(c)
    mesh = m.mesh(c.rotor_angle_rad)
    if not all(
        np.array_equal(r[k], v)
        for k, v in (
            ("points_m", mesh.points),
            ("triangles", mesh.tris),
            ("region", mesh.region),
            ("layer", mesh.layer),
        )
    ):
        raise ValueError("magnetic mesh or material region mismatch")
    m0 = m.mesh(0.0)
    A0 = np.asarray(r["no_load_potential_wb_m"])
    _, _, _, _, w0, e0, d0, g0 = _replay(m, m0, A0, (0.0, 0.0, 0.0), 0.0)
    from pinneapple_simulation.electromagnetics.postprocess import flux_linkage

    psi = flux_linkage(m0, g0, A0, m.coil_sides(), 3, m.length)
    if not np.allclose(psi, r["no_load_flux_linkage_wb_turn"], rtol=1e-8, atol=1e-9):
        raise ValueError("no-load phase linkage mismatch")
    phi = _phase_angle(psi)
    cur = m.phase_currents(
        c.rotor_angle_rad, c.phase_current_peak_a, c.current_advance_rad, phi0=phi
    )
    if not np.allclose(cur, r["phase_currents_a"], rtol=1e-8, atol=1e-8):
        raise ValueError("phase currents mismatch")
    A = np.asarray(r["potential_wb_m"])
    B, J, nu, pi, weak, energy, div, g = _replay(m, mesh, A, cur, c.rotor_angle_rad)
    if (
        not np.allclose(B, r["flux_t"], rtol=1e-9, atol=1e-9)
        or not np.allclose(J, r["current_density_a_m2"], rtol=1e-9, atol=1e-6)
        or not np.allclose(nu, r["reluctivity_m_h"], rtol=1e-8, atol=1e-5)
        or not np.isclose(-pi * m.length, r["coenergy_j"], rtol=1e-8, atol=1e-8)
    ):
        raise ValueError("magnetic field, reluctivity or energy replay mismatch")
    torque = annular_torques(m, mesh, B, g)
    loss, loss_err, current_err = copper_loss(c, m, mesh, g, J, cur)
    if (
        not np.isclose(torque.mean(), r["torque_nm"], rtol=1e-8, atol=1e-8)
        or not np.isclose(loss, r["active_copper_loss_w"], rtol=1e-8, atol=1e-8)
        or max(weak, energy, div, w0, e0, d0) > 1e-7
        or loss_err > 1e-9
        or current_err > 1e-7
    ):
        raise ValueError("native magnetic balance, torque or copper loss mismatch")
    # Annular torque agreement is a discretization diagnostic, not a gate loosened after results.
    return {
        "weak_relative": max(weak, w0),
        "energy_relative": max(energy, e0),
        "normal_flux_jump_relative": max(div, d0),
        "slot_current_error_a_turn": current_err,
        "copper_loss_relative": loss_err,
        "torque_nm": float(torque.mean()),
        "rotor_annulus_torque_nm": float(torque[0]),
        "stator_annulus_torque_nm": float(torque[1]),
        "annular_torque_relative_difference": float(
            abs(torque[0] - torque[1]) / max(abs(torque.mean()), 1e-6)
        ),
        "active_copper_loss_w": loss,
        "coenergy_j": float(-pi * m.length),
        "max_flux_t": float(np.linalg.norm(B, axis=1).max()),
        "nodes": mesh.n_nodes,
        "triangles": mesh.n_elements,
    }


def virtual_work(c):
    """Native nonlinear coenergy derivative holding instantaneous phase currents fixed."""
    m = machine(c)
    zero = m.solve(0.0, (0.0, 0.0, 0.0))
    phi = _phase_angle(m.flux_linkage(zero))
    currents = m.phase_currents(
        c.rotor_angle_rad, c.phase_current_peak_a, c.current_advance_rad, phi0=phi
    )
    ms = m.solve(c.rotor_angle_rad, currents)
    torque = m.torque(ms)
    tc = m.torque_coenergy(c.rotor_angle_rad, currents)
    return {
        "maxwell_nm": float(torque),
        "coenergy_nm": float(tc),
        "relative_disagreement": float(abs(tc - torque) / max(abs(torque), 1e-6)),
    }


def wire_limit(n):
    """Independent Ampere-law closed-form round DC conductor potential, not motor experiment."""
    a, R, current = 0.01, 0.05, 100.0
    radii = np.r_[np.linspace(a / (n // 8), a, n // 8), np.geomspace(a, R, n // 4)[1:]]
    mesh = polar_mesh(
        [Ring(0.0, 1)] + [Ring(r, n) for r in radii], lambda ly, r, ph: "copper" if r < a else "air"
    )
    g = Geometry.of(mesh)
    J = mesh.mask("copper").astype(float)
    J *= current / np.sum(J * g.area)
    sol = solve_magnetostatic(mesh, np.full(mesh.n_elements, NU0), J=J)
    ref, _ = wire_field(np.linalg.norm(mesh.points, axis=1), current, a, R)
    return float(np.max(np.abs(sol.A - ref)) / np.max(np.abs(ref)))
