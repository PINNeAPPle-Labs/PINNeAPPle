"""Civil road-EV traction IPM nonlinear full electrical-period reference.

Builds on the existing conforming P1 moving-band IPMMachine and catalogue
material curves, preserving legacy API and stronger physics. Adds audited
parametric geometry, complete electrical-period sampled histories, actual
copper loss and explicitly first-harmonic catalogue iron loss. No rated
performance, optimization, experimental qualification, or aviation use.
"""

from dataclasses import dataclass

import numpy as np

from pinneapple_simulation.electromagnetics.constants import MU0
from pinneapple_simulation.electromagnetics.fem import Geometry
from pinneapple_simulation.electromagnetics.machines.geometry import geometry_errors, prius_2004
from pinneapple_simulation.electromagnetics.machines.pmsm import IPMMachine
from pinneapple_simulation.electromagnetics.machines.steel import (
    M400_50A,
    MAGNET_PRIUS,
    TableIronLoss,
)
from pinneapple_simulation.electromagnetics.postprocess import (
    element_flux_density_history,
    iron_loss,
)

LIMITATIONS = (
    "Civil road EV interior-PM traction motor only. Generic parameters around "
    "published 48-slot/8-pole road hybrid reference geometry, full nonlinear "
    "2D magnetostatic moving-band FEA with catalogue M400-50A B-H and NdFeB "
    "recoil curve, prescribed temperatures. Active-stack DC copper loss plus "
    "first electrical harmonic catalogue alternating-ellipse iron-loss "
    "estimate in stator and rotor material frames. No end turns, winding AC "
    "loss, magnet eddy loss, higher iron harmonics, PWM, demagnetization, "
    "thermal/mechanical coupling, rated efficiency or experimental qualification. "
    "Catalogue B-H/loss extrapolation explicitly reported."
)


@dataclass(frozen=True)
class CivilIPMConfig:
    airgap_m: float = 0.00075
    magnet_width_m: float = 0.0189
    magnet_thickness_m: float = 0.0065
    stack_length_m: float = 0.08382
    magnet_temperature_c: float = 55.0
    copper_temperature_c: float = 65.0
    fill_factor: float = 0.45
    phase_current_peak_a: float = 100.0
    current_angle_deg: float = 35.0
    rpm: float = 1800.0
    n_gap: int = 480
    h_max_m: float = 0.004
    n_positions: int = 24


def machine(c):
    values = np.asarray(
        [
            c.airgap_m,
            c.magnet_width_m,
            c.magnet_thickness_m,
            c.stack_length_m,
            c.magnet_temperature_c,
            c.copper_temperature_c,
            c.fill_factor,
            c.phase_current_peak_a,
            c.current_angle_deg,
            c.rpm,
            c.h_max_m,
        ]
    )
    if not np.isfinite(values).all() or not (
        0.00055 <= c.airgap_m <= 0.00105
        and 0.018 <= c.magnet_width_m <= 0.020
        and 0.006 <= c.magnet_thickness_m <= 0.007
        and 0.06 <= c.stack_length_m <= 0.1
        and 20 <= c.magnet_temperature_c <= 100
        and 20 <= c.copper_temperature_c <= 120
        and 0.3 <= c.fill_factor <= 0.65
        and 30 <= c.phase_current_peak_a <= 150
        and 0 <= c.current_angle_deg <= 65
        and 750 <= c.rpm <= 3000
        and c.n_gap >= 288
        and c.n_gap % 96 == 0
        and 0.002 <= c.h_max_m <= 0.007
        and c.n_positions >= 12
        and c.n_gap % (4 * c.n_positions) == 0
    ):
        raise ValueError(
            "Outside declared civilian EV nonlinear reference range/uniform angular grid"
        )
    g = prius_2004()
    g.rotor.W4 = c.magnet_width_m
    g.rotor.H3 = c.magnet_thickness_m
    g.stator.r_in = g.rotor.r_out + c.airgap_m
    g.length = c.stack_length_m
    errs = geometry_errors(g.rotor.sector(c.h_max_m)) + geometry_errors(g.stator.sector(c.h_max_m))
    if errs:
        raise ValueError("Invalid native IPM sector geometry: " + str(errs))
    return IPMMachine(
        g, n_gap=c.n_gap, h_max=c.h_max_m, magnet_temperature=c.magnet_temperature_c, tol=1e-8
    )


def _flux_independent(m, mesh, g, A):
    psi = np.zeros(3)
    avg = A[mesh.tris].mean(axis=1)
    for cs in m.coil_sides():
        mask = mesh.mask(cs.region)
        area = g.area[mask]
        psi[cs.phase] += cs.sign * cs.turns * np.dot(area, avg[mask]) / area.sum()
    return m.length * psi / m.winding.parallel_paths


def _phase_reference(m, psi):
    a = np.exp(2j * np.pi / 3)
    snap = np.angle((2 / 3) * (psi[0] + a * psi[1] + a * a * psi[2]))
    W = sum(
        cs.sign * cs.turns * np.exp(1j * m.pole_pairs * 2 * np.pi * k / m.geometry.stator.slots)
        for k, cs in enumerate(m.coil_sides())
        if cs.phase == 0
    )
    geo = np.angle(np.conj(W)) + np.pi / 2
    if np.cos(geo - snap) < 0:
        geo += np.pi
    return float(np.angle(np.exp(1j * geo)))


def _park(psi, theta, phi, n):
    a = np.exp(2j * np.pi / 3)
    v = (2 / 3) * (psi[0] + a * psi[1] + a * a * psi[2]) * np.exp(-1j * (n * theta + phi))
    return np.array([v.real, v.imag])


def replay(m, mesh, A, currents, theta):
    """Independent element residual, source work and constitutive coenergy."""
    g = Geometry.of(mesh)
    tr = mesh.tris
    ae = A[tr]
    if (
        A.shape != (mesh.n_nodes,)
        or not np.isfinite(A).all()
        or np.max(abs(A[mesh.boundary])) > 1e-12
    ):
        raise ValueError("Invalid native magnetic potential or Dirichlet boundary")
    B = np.column_stack(((ae * g.gy).sum(1), -(ae * g.gx).sum(1)))
    B2 = np.sum(B**2, axis=1)
    nu0 = np.full(mesh.n_elements, 1 / MU0)
    nu0[m._magnet] = 1 / (MU0 * m.magnet.mu_r)
    nu = nu0.copy()
    nu[m._iron] = m.curve.nu(B2[m._iron])
    w = 0.5 * nu0 * B2
    w[m._iron] = m.curve.energy(B2[m._iron])
    J = np.zeros(mesh.n_elements)
    for cs in m.coil_sides():
        mask = mesh.mask(cs.region)
        J[mask] = (
            cs.sign
            * cs.turns
            * currents[cs.phase]
            / (m.winding.parallel_paths * g.area[mask].sum())
        )
    rem = np.zeros_like(B)
    a = m.mm.magnet_angle[m._magnet] + theta
    rem[m._magnet] = m.Br * np.column_stack((np.cos(a), np.sin(a)))
    internal = g.area[:, None] * nu[:, None] * (B[:, 0, None] * g.gy - B[:, 1, None] * g.gx)
    external = g.area[:, None] * (
        J[:, None] / 3 + nu0[:, None] * (rem[:, 0, None] * g.gy - rem[:, 1, None] * g.gx)
    )
    kn = np.bincount(tr.ravel(), weights=internal.ravel(), minlength=mesh.n_nodes)
    fn = np.bincount(tr.ravel(), weights=external.ravel(), minlength=mesh.n_nodes)
    free = np.ones(mesh.n_nodes, bool)
    free[mesh.boundary] = False
    weak = float(np.linalg.norm((kn - fn)[free]) / max(np.linalg.norm(fn[free]), 1e-30))
    work = float(A @ kn)
    source = float(A @ fn)
    energy = abs(work - source) / max(abs(work), abs(source), 1e-30)
    Pi = float(np.sum(g.area * (w - nu0 * np.sum(rem * B, axis=1) - J * ae.mean(axis=1))))
    # Flux divergence of P1 curl checked by normal-field continuity on all shared edges.
    edge = np.sort(np.concatenate((tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]])), axis=1)
    field = np.tile(B, (3, 1))
    order = np.lexsort(edge.T)
    edge = edge[order]
    field = field[order]
    shared = np.all(edge[:-1] == edge[1:], axis=1)
    a, b = edge[:-1][shared].T
    tangent = mesh.points[b] - mesh.points[a]
    norm = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    norm /= np.linalg.norm(norm, axis=1)[:, None]
    jump = float(np.max(abs(np.sum((field[:-1][shared] - field[1:][shared]) * norm, axis=1))))
    div = jump / max(float(np.max(np.linalg.norm(B, axis=1))), 1e-30)
    torque_annuli = []
    for lo, hi, ids in m.mm.annuli:
        p = mesh.points[tr[ids]]
        q = 0.5 * (p + p[:, [1, 2, 0]])
        x, y = q[:, :, 0], q[:, :, 1]
        radius = np.hypot(x, y)
        bx, by = B[ids, 0, None], B[ids, 1, None]
        integrand = (bx * x + by * y) * (by * x - bx * y) / radius
        torque_annuli.append(
            float(m.length * np.sum(g.area[ids] * integrand.mean(1)) / (MU0 * (hi - lo)))
        )
    gaps = np.array([hi - lo for lo, hi, _ in m.mm.annuli])
    torque = float(np.average(torque_annuli, weights=gaps))
    return (
        B,
        J,
        nu,
        Pi,
        weak,
        float(energy),
        div,
        torque,
        np.array(torque_annuli),
        _flux_independent(m, mesh, g, A),
        g,
    )


def copper_loss(c, m, mesh, g, J, currents):
    rho = (1 + 0.00393 * (c.copper_temperature_c - 20.0)) / 5.8e7
    field = float(m.length * rho * np.sum(g.area * J**2) / c.fill_factor)
    R = np.zeros(3)
    error = 0.0
    for cs in m.coil_sides():
        mask = mesh.mask(cs.region)
        area = g.area[mask].sum()
        winding = cs.turns / m.winding.parallel_paths
        R[cs.phase] += rho * m.length * winding**2 / (area * c.fill_factor)
        error = max(
            error, abs(np.sum(g.area[mask] * J[mask]) - cs.sign * winding * currents[cs.phase])
        )
    circuit = float(np.dot(R, np.asarray(currents) ** 2))
    return field, circuit, float(error), R


def fundamental_iron(c, m, Bh, area):
    """Catalogue estimate for first harmonic only, independent FFT projection.

    The material curve is not a rotating-machine loss measurement.
    """
    f = c.rpm / 60 * m.pole_pairs
    table = TableIronLoss(M400_50A)
    t = np.arange(len(Bh)) / len(Bh)
    F = 2 * np.einsum("t,tmi->mi", np.exp(-2j * np.pi * t), Bh) / len(t)
    s1 = np.sum(abs(F) ** 2, axis=1)
    s2 = abs(np.sum(F**2, axis=1))
    major = np.sqrt(0.5 * (s1 + s2))
    minor = np.sqrt(np.maximum(0.5 * (s1 - s2), 0.0))
    dens = table.density * (table.specific_loss(f, major) + table.specific_loss(f, minor))
    volume = area * m.length * m.geometry.stacking_factor
    vals = []
    for mask in (m._stator_iron, m._rotor_iron):
        direct = float(np.sum(dens[mask] * volume[mask]))
        calc, _ = iron_loss(
            Bh, f, table, area * m.geometry.stacking_factor, mask, m.length, n_harmonics=1
        )
        vals.append((direct, float(calc)))
    iron_mask = m._iron
    above = float(
        np.sum(volume[iron_mask & (major > M400_50A.loss_B.max())]) / np.sum(volume[iron_mask])
    )
    below = float(
        np.sum(volume[iron_mask & (major < M400_50A.loss_B.min())]) / np.sum(volume[iron_mask])
    )
    return np.array(vals), major, minor, above, below


def solve(c=CivilIPMConfig()):
    m = machine(c)
    zero = m.solve(0.0)
    phi = _phase_reference(m, m.flux_linkage(zero))
    m._phi0 = phi
    idq = np.array(
        [
            -c.phase_current_peak_a * np.sin(np.deg2rad(c.current_angle_deg)),
            c.phase_current_peak_a * np.cos(np.deg2rad(c.current_angle_deg)),
        ]
    )
    theta = m.positions(c.n_positions, period=2 * np.pi / m.pole_pairs)
    currents = np.array([m.currents_dq(th, *idq) for th in theta])
    sols = []
    A0 = None
    for th, cur in zip(theta, currents, strict=True):
        sol = m.solve(th, cur, A0=A0)
        A0 = sol.A
        sols.append(sol)
    B = np.stack([x.B for x in sols])
    A = np.stack([x.A for x in sols])
    psi = np.stack([m.flux_linkage(s) for s in sols])
    dq = np.stack([m.park(p, th) for p, th in zip(psi, theta, strict=True)])
    torque = np.array([m.torque(s) for s in sols])
    copper = np.array(
        [
            copper_loss(c, m, s.mesh, s.sol.geometry, s.J, cur)[0]
            for s, cur in zip(sols, currents, strict=True)
        ]
    )
    rot = np.zeros(m.mm.n_elements, bool)
    rot[m.mm.rotor_elements] = True
    Bh = element_flux_density_history(B, theta, rot)
    iron, major, minor, above, below = fundamental_iron(c, m, Bh, sols[0].sol.geometry.area)
    # Four native fixed-phase-current virtual-work runs around the first snapshot.
    h = m.mm.band_step
    virtual_theta = theta[0] + h * np.array([-2, -1, 1, 2])
    virtual = [m.solve(th, currents[0]) for th in virtual_theta]
    co = np.array([s.sol.coenergy * m.length for s in virtual])
    return dict(
        points_m=sols[0].mesh.points,
        triangles=sols[0].mesh.tris,
        region=sols[0].mesh.region,
        theta_rad=theta,
        phase_currents_a=currents,
        idq_a=idq,
        phi0_rad=np.array(phi),
        potential_history_wb_m=A,
        flux_history_t=B,
        first_reluctivity=sols[0].sol.nu,
        no_load_potential_wb_m=zero.A,
        phase_flux_wb=psi,
        dq_flux_wb=dq,
        torque_nm=torque,
        native_functional_j_m=np.array([s.sol.energy_functional for s in sols]),
        copper_loss_w=copper,
        iron_fundamental_loss_w=iron,
        harmonic_major_t=major,
        harmonic_minor_t=minor,
        virtual_theta_rad=virtual_theta,
        virtual_potential_wb_m=np.stack([s.A for s in virtual]),
        virtual_coenergy_j=co,
    )


def audit(c, r):
    m = machine(c)
    initial = m.mm.mesh(0.0)
    for key, val in (
        ("points_m", initial.points),
        ("triangles", initial.tris),
        ("region", initial.region),
    ):
        if not np.array_equal(r[key], val):
            raise ValueError(f"Native geometry mismatch {key}")
    if not all(np.isfinite(v).all() for v in r.values()):
        raise ValueError("Nonfinite native IPM field")
    theta = m.positions(c.n_positions, period=2 * np.pi / m.pole_pairs)
    if not np.array_equal(r["theta_rad"], theta) or not np.allclose(
        np.diff(theta), np.diff(theta)[0], atol=1e-12
    ):
        raise ValueError("Native angle schedule not uniformly sampled")
    idq = np.array(
        [
            -c.phase_current_peak_a * np.sin(np.deg2rad(c.current_angle_deg)),
            c.phase_current_peak_a * np.cos(np.deg2rad(c.current_angle_deg)),
        ]
    )
    if not np.allclose(idq, r["idq_a"], rtol=1e-12, atol=1e-12):
        raise ValueError("Native dq current mismatch")
    zero = replay(m, initial, r["no_load_potential_wb_m"], np.zeros(3), 0.0)
    phi = _phase_reference(m, zero[9])
    if abs(phi - float(r["phi0_rad"])) > 1e-10:
        raise ValueError("Native no-load winding angle mismatch")
    m._phi0 = phi
    weak = [zero[4]]
    energy = [zero[5]]
    div = [zero[6]]
    tor = []
    ann = []
    psi = []
    dq = []
    cu = []
    cuerr = []
    amps = []
    for k, th in enumerate(theta):
        mesh = m.mm.mesh(th)
        cur = np.array(m.currents_dq(th, *idq))
        if not np.allclose(cur, r["phase_currents_a"][k], rtol=1e-12, atol=1e-12):
            raise ValueError("Native phase current history mismatch")
        v = replay(m, mesh, r["potential_history_wb_m"][k], cur, th)
        B, J, nu, Pi, w, e, d, T, Ta, p, g = v
        if not np.allclose(B, r["flux_history_t"][k], rtol=1e-10, atol=1e-12) or not np.isclose(
            Pi, r["native_functional_j_m"][k], rtol=1e-9, atol=1e-9
        ):
            raise ValueError("Native field/functional mismatch")
        if k == 0 and not np.allclose(nu, r["first_reluctivity"], rtol=1e-10):
            raise ValueError("Native reluctivity mismatch")
        weak.append(w)
        energy.append(e)
        div.append(d)
        tor.append(T)
        ann.append(Ta)
        psi.append(p)
        dq.append(_park(p, th, phi, m.pole_pairs))
        power, circuit, amp, R = copper_loss(c, m, mesh, g, J, cur)
        cu.append(power)
        cuerr.append(abs(power - circuit) / max(power, 1e-30))
        amps.append(amp)
    for key, val in (
        ("phase_flux_wb", psi),
        ("dq_flux_wb", dq),
        ("torque_nm", tor),
        ("copper_loss_w", cu),
    ):
        if not np.allclose(r[key], val, rtol=1e-9, atol=1e-9):
            raise ValueError(f"Native result replay mismatch {key}")
    rot = np.zeros(m.mm.n_elements, bool)
    rot[m.mm.rotor_elements] = True
    Bh = element_flux_density_history(r["flux_history_t"], theta, rot)
    iron, major, minor, above, below = fundamental_iron(c, m, Bh, Geometry.of(initial).area)
    if (
        not np.allclose(iron, r["iron_fundamental_loss_w"], rtol=1e-8)
        or not np.allclose(major, r["harmonic_major_t"], rtol=1e-8, atol=1e-10)
        or not np.allclose(minor, r["harmonic_minor_t"], rtol=1e-8, atol=1e-10)
    ):
        raise ValueError("Native loss harmonic replay mismatch")
    h = m.mm.band_step
    if not np.array_equal(r["virtual_theta_rad"], theta[0] + h * np.array([-2, -1, 1, 2])):
        raise ValueError("Native virtual-work angle history mismatch")
    co = []
    for k, th in enumerate(r["virtual_theta_rad"]):
        v = replay(m, m.mm.mesh(th), r["virtual_potential_wb_m"][k], r["phase_currents_a"][0], th)
        co.append(-m.length * v[3])
        weak.append(v[4])
        energy.append(v[5])
        div.append(v[6])
    if not np.allclose(co, r["virtual_coenergy_j"], rtol=1e-9, atol=1e-9):
        raise ValueError("Native fixed-current coenergy replay mismatch")
    work_t = float((co[0] - 8 * co[1] + 8 * co[2] - co[3]) / (12 * h))
    torque = float(np.mean(tor))
    dq_mean = np.mean(dq, axis=0)
    dq_t = float(1.5 * m.pole_pairs * (dq_mean[0] * idq[1] - dq_mean[1] * idq[0]))
    dq_rel = abs(torque - dq_t) / max(abs(torque), 1e-30)
    work_rel = abs(work_t - tor[0]) / max(abs(tor[0]), 1e-30)
    ann = np.array(ann)
    flux_ag = float(np.max(np.ptp(ann, axis=1)) / max(abs(torque), 1e-30))
    if max(max(weak), max(energy), max(div), max(cuerr)) > 1e-6 or max(amps) > 1e-5:
        raise ValueError("Native nonlinear stationarity/flux/current/energy balance failure")
    wm = 2 * np.pi * c.rpm / 60
    material_area = Geometry.of(initial).area
    b_abs = np.linalg.norm(r["flux_history_t"], axis=2)
    outside_bh = b_abs[:, m._iron] > M400_50A.B.max()
    bh_fraction = float(
        np.max(
            np.sum(outside_bh * material_area[m._iron][None, :], axis=1)
            / np.sum(material_area[m._iron])
        )
    )
    return {
        "nodes": initial.n_nodes,
        "triangles": initial.n_elements,
        "angular_positions": len(theta),
        "weak_relative": max(weak),
        "source_work_relative": max(energy),
        "flux_normal_jump_relative": max(div),
        "copper_circuit_relative": max(cuerr),
        "amp_turn_max_error_a": max(amps),
        "torque_mean_nm": torque,
        "torque_dq_nm": dq_t,
        "torque_dq_relative": dq_rel,
        "torque_snapshot_nm": float(tor[0]),
        "virtual_work_torque_nm": work_t,
        "virtual_work_relative": work_rel,
        "airgap_annuli_relative_spread": flux_ag,
        "ripple_peak_to_peak_over_mean": float(np.ptp(tor) / max(abs(torque), 1e-30)),
        "psi_d_wb": float(dq_mean[0]),
        "psi_q_wb": float(dq_mean[1]),
        "maxwell_conversion_power_w": torque * wm,
        "dq_conversion_power_w": dq_t * wm,
        "active_copper_loss_w": float(np.mean(cu)),
        "stator_fundamental_iron_loss_w": float(iron[0, 0]),
        "rotor_fundamental_iron_loss_w": float(iron[1, 0]),
        "iron_replay_max_relative": float(
            np.max(abs(iron[:, 0] - iron[:, 1]) / np.maximum(abs(iron[:, 1]), 1e-20))
        ),
        "iron_major_above_catalogue_volume_fraction": above,
        "bh_above_catalogue_max_volume_fraction": bh_fraction,
        "iron_major_below_catalogue_volume_fraction": below,
        "frequency_hz": c.rpm / 60 * m.pole_pairs,
        "max_flux_t": float(np.max(np.linalg.norm(r["flux_history_t"], axis=2))),
        "steel_bh_source": M400_50A.source,
        "magnet_source": MAGNET_PRIUS.source,
    }


def analytic_wire_reference(n=32):
    """Independent exact Ampere-law round conductor limit of same P1 solver."""
    from pinneapple_simulation.numerical_solvers.servo_magnetic_refined import wire_limit

    return wire_limit(n)
