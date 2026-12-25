"""Civil laboratory eddy-current inspection of a finite circular coupon.

Axisymmetric magnetoquasistatic azimuthal vector potential on an aligned
r-z finite-volume mesh. A finite circular nonmagnetic metal coupon may
have a concentric back-face recess. A toroidal source winding and a finite
air box are solved directly; no crack shape, probe electronics or
experimental probability-of-detection qualification.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

MU0 = 4e-7 * np.pi
LIMITATIONS = (
    "Civil stationary laboratory round nonmagnetic metal coupon inspection; "
    "finite circular disc, optional concentric flat-bottom recess and "
    "air-core annular current source; harmonic e^(i omega t) axisymmetric "
    "magnetoquasistatics, prescribed peak coil current, no winding resistance "
    "or capacitance, no nonaxisymmetric cracks/resolved magnetic materials, "
    "finite Dirichlet air box, no measurement calibration or NDT qualification."
)


@dataclass(frozen=True)
class EddyCouponConfig:
    coupon_radius_m: float = 0.015
    thickness_m: float = 0.002
    recess_radius_m: float = 0.003
    recess_depth_fraction: float = 0.25
    coil_inner_m: float = 0.002
    coil_outer_m: float = 0.004
    lift_off_m: float = 0.0006
    coil_height_m: float = 0.0018
    turns: int = 80
    current_peak_a: float = 0.1
    frequency_hz: float = 10000.0
    conductivity_s_m: float = 17.4e6
    near_step_m: float = 0.0005
    refinement: int = 1
    air_extent_ratio: float = 3.0


def validate(c):
    a = np.asarray(
        [
            c.coupon_radius_m,
            c.thickness_m,
            c.recess_radius_m,
            c.coil_inner_m,
            c.coil_outer_m,
            c.lift_off_m,
            c.coil_height_m,
            c.turns,
            c.current_peak_a,
            c.frequency_hz,
            c.conductivity_s_m,
            c.near_step_m,
            c.air_extent_ratio,
        ]
    )
    if not np.isfinite(a).all() or np.any(a <= 0) or not np.isfinite(c.recess_depth_fraction):
        raise ValueError("Finite positive coupon/probe/mesh configuration required")
    if (
        not 0 < c.coil_inner_m < c.coil_outer_m < c.coupon_radius_m * 0.55
        or not 0 < c.recess_radius_m < c.coupon_radius_m * 0.7
        or not 0 <= c.recess_depth_fraction < 0.6
        or c.thickness_m >= c.coupon_radius_m / 2
        or c.refinement < 1
        or c.air_extent_ratio < 2.5
        or not 100 <= c.frequency_hz <= 100000
        or c.conductivity_s_m > 6e7
        or c.current_peak_a > 1.0
    ):
        raise ValueError("Outside declared civil nonmagnetic coupon research domain")


def _edges(breaks, step, far, region):
    breaks = np.unique(np.round(breaks, 14))
    pieces = []
    for a, b in zip(breaks[:-1], breaks[1:], strict=True):
        ds = step if region[0] - 1e-14 <= a and b <= region[1] + 1e-14 else far
        count = max(1, int(np.ceil((b - a) / ds - 1e-10)))
        pieces.append(np.linspace(a, b, count + 1)[:-1])
    return np.r_[np.concatenate(pieces), breaks[-1]]


def mesh(c):
    validate(c)
    R = c.coupon_radius_m
    outer = R * c.air_extent_ratio
    back = -c.thickness_m
    recess = back + c.thickness_m * c.recess_depth_fraction
    top = c.lift_off_m + c.coil_height_m
    zlo = back - 2 * c.coil_outer_m
    zhi = top + 2 * c.coil_outer_m
    if zlo <= -outer or zhi >= outer:
        raise ValueError("Air box too small for aligned local region")
    step = c.near_step_m / c.refinement
    far = R / (6 * c.refinement)
    re = _edges([0, c.coil_inner_m, c.coil_outer_m, c.recess_radius_m, R, outer], step, far, (0, R))
    ze = _edges(
        [-outer, zlo, back, recess, 0, c.lift_off_m, top, zhi, outer], step, far, (zlo, zhi)
    )
    rc = (re[1:] + re[:-1]) / 2
    zc = (ze[1:] + ze[:-1]) / 2
    rr, zz = np.meshgrid(rc, zc, indexing="ij")
    metal = (rr < R) & (zz < 0) & (zz > back) & ~((rr < c.recess_radius_m) & (zz < recess))
    coil = (rr > c.coil_inner_m) & (rr < c.coil_outer_m) & (zz > c.lift_off_m) & (zz < top)
    area = np.diff(re)[:, None] * np.diff(ze)[None, :]
    J = np.where(coil, c.turns * c.current_peak_a / area[coil].sum(), 0.0)
    vol = np.pi * np.diff(re**2)[:, None] * np.diff(ze)[None, :]
    sigma = np.where(metal, c.conductivity_s_m, 0.0)
    return re, ze, metal, coil, sigma, J, vol


def stiffness(re, ze):
    """Symmetric dimensional FV curl-energy operator for A_phi.

    Interior transmissibility is face area / (mu0 centre distance).
    The azimuthal vector Laplacian includes integral of A_phi/r^2.
    Radial outer and axial outer faces have A_phi=0; the zero-radius
    face has zero area and the curvature term supplies regular axis limit.
    """
    rc = (re[1:] + re[:-1]) / 2
    zc = (ze[1:] + ze[:-1]) / 2
    nr, nz = len(rc), len(zc)
    ids = np.arange(nr * nz).reshape(nr, nz)
    vi = np.pi * np.diff(re**2)[:, None] * np.diff(ze)[None, :]
    i = np.r_[ids[:-1, :].ravel(), ids[:, :-1].ravel()]
    j = np.r_[ids[1:, :].ravel(), ids[:, 1:].ravel()]
    gr = 2 * np.pi * re[1:-1, None] * np.diff(ze)[None, :] / (MU0 * np.diff(rc)[:, None])
    gz = np.pi * np.diff(re**2)[:, None] / (MU0 * np.diff(zc)[None, :])
    g = np.r_[gr.ravel(), gz.ravel()]
    b = np.r_[ids[-1, :], ids[:, 0], ids[:, -1]]
    bg = np.r_[
        2 * np.pi * re[-1] * np.diff(ze) / (MU0 * (re[-1] - rc[-1])),
        np.pi * np.diff(re**2) / (MU0 * (zc[0] - ze[0])),
        np.pi * np.diff(re**2) / (MU0 * (ze[-1] - zc[-1])),
    ]
    curvature = (vi / (MU0 * rc[:, None] ** 2)).ravel()
    diag = np.bincount(np.r_[i, j, b], weights=np.r_[g, g, bg], minlength=nr * nz) + curvature
    K = coo_matrix(
        (np.r_[-g, -g, diag], (np.r_[i, j, np.arange(nr * nz)], np.r_[j, i, np.arange(nr * nz)])),
        shape=(nr * nz, nr * nz),
    ).tocsr()
    return K, (i, j, g, b, bg, curvature)


def fluxes(re, ze, A):
    """Conservative magnetic face flux from common vertex streamfunction r A.

    Bilinear interpolation of cell-centred A at interior vertices and
    Dirichlet A=0 on box exterior; all face fluxes share edge values.
    The magnetic divergence ledger telescopes exactly. This is a
    flux-conforming reconstruction, not higher-order solved B.
    """
    from scipy.interpolate import RegularGridInterpolator

    rc = (re[1:] + re[:-1]) / 2
    zc = (ze[1:] + ze[:-1]) / 2
    rv, zv = np.meshgrid(re[1:-1], ze[1:-1], indexing="ij")
    fn = RegularGridInterpolator((rc, zc), A, bounds_error=True)
    psi = np.zeros((len(re), len(ze)), complex)
    psi[1:-1, 1:-1] = rv * fn(np.column_stack((rv.ravel(), zv.ravel()))).reshape(rv.shape)
    radial = -2 * np.pi * np.diff(psi, axis=1)
    axial = 2 * np.pi * np.diff(psi, axis=0)
    divergence = np.diff(radial, axis=0) + np.diff(axial, axis=1)
    return radial, axial, divergence


def solve(c=EddyCouponConfig()):
    re, ze, metal, coil, sigma, J, vol = mesh(c)
    K, _ = stiffness(re, ze)
    omega = 2 * np.pi * c.frequency_hz
    rhs = (J * vol).ravel()
    mass = (sigma * vol).ravel()
    A = spsolve(K.astype(complex) + 1j * omega * diags(mass), rhs).reshape(J.shape)
    A0 = spsolve(K, rhs).reshape(J.shape)
    rr, zz = np.meshgrid((re[:-1] + re[1:]) / 2, (ze[:-1] + ze[1:]) / 2, indexing="ij")
    intact_sigma = np.where(
        (rr < c.coupon_radius_m) & (zz < 0) & (zz > -c.thickness_m), c.conductivity_s_m, 0.0
    )
    intact = spsolve(
        K.astype(complex) + 1j * omega * diags((intact_sigma * vol).ravel()), rhs
    ).reshape(J.shape)
    eddy = -1j * omega * sigma * A
    loss = 0.5 * sigma * omega**2 * abs(A) ** 2
    radial, axial, divergence = fluxes(re, ze, A)
    return dict(
        r_edges_m=re,
        z_edges_m=ze,
        metal_mask=metal,
        coil_mask=coil,
        conductivity_s_m=sigma,
        source_current_a_m2=J,
        volume_m3=vol,
        potential_wb_m=A,
        air_potential_wb_m=A0,
        intact_potential_wb_m=intact,
        intact_conductivity_s_m=intact_sigma,
        eddy_current_a_m2=eddy,
        joule_density_w_m3=loss,
        radial_flux_wb=radial,
        axial_flux_wb=axial,
        divergence_flux_wb=divergence,
    )


def quantities(c, r):
    A = r["potential_wb_m"].ravel()
    A0 = r["air_potential_wb_m"].ravel()
    J = r["source_current_a_m2"]
    vol = r["volume_m3"]
    omega = 2 * np.pi * c.frequency_hz
    current = c.current_peak_a
    Z = 1j * omega * np.dot((J * vol).ravel(), A) / current**2
    Z0 = 1j * omega * np.dot((J * vol).ravel(), A0) / current**2
    P = float(np.sum(r["joule_density_w_m3"] * vol))
    return Z, Z0, P


def audit(c, r):
    re, ze, metal, coil, sigma, J, vol = mesh(c)
    for key, val in (
        ("r_edges_m", re),
        ("z_edges_m", ze),
        ("metal_mask", metal),
        ("coil_mask", coil),
        ("conductivity_s_m", sigma),
        ("source_current_a_m2", J),
        ("volume_m3", vol),
    ):
        if not np.array_equal(r[key], val):
            raise ValueError(f"Invalid native coupon geometry/source: {key}")
    K, terms = stiffness(re, ze)
    omega = 2 * np.pi * c.frequency_hz
    A = r["potential_wb_m"]
    A0 = r["air_potential_wb_m"]
    if (
        A.shape != J.shape
        or A0.shape != J.shape
        or not all(np.isfinite(v).all() for v in r.values())
    ):
        raise ValueError("Invalid native harmonic fields")
    rhs = (J * vol).ravel()
    mass = (sigma * vol).ravel()
    mat = K.astype(complex) + 1j * omega * diags(mass)
    residual = mat @ A.ravel() - rhs
    air_residual = K @ A0.ravel() - rhs
    rr, zz = np.meshgrid((re[:-1] + re[1:]) / 2, (ze[:-1] + ze[1:]) / 2, indexing="ij")
    intact_sigma = np.where(
        (rr < c.coupon_radius_m) & (zz < 0) & (zz > -c.thickness_m), c.conductivity_s_m, 0.0
    )
    if not np.array_equal(r["intact_conductivity_s_m"], intact_sigma):
        raise ValueError("Paired intact coupon geometry mismatch")
    intact = r["intact_potential_wb_m"]
    intact_residual = (
        K.astype(complex) + 1j * omega * diags((intact_sigma * vol).ravel())
    ) @ intact.ravel() - rhs
    Zi = 1j * omega * np.dot((J * vol).ravel(), intact.ravel()) / c.current_peak_a**2
    Pi = 0.5 * float(np.sum(intact_sigma * omega**2 * abs(intact) ** 2 * vol))
    # Reconstruct independent face powers and curvature from physical geometry.
    i, j, g, b, bg, curv = terms
    av = A.ravel()
    energy = float(
        np.sum(g * abs(av[i] - av[j]) ** 2)
        + np.sum(bg * abs(av[b]) ** 2)
        + np.sum(curv * abs(av) ** 2)
    )
    radial, axial, div = fluxes(re, ze, A)
    eddy = -1j * omega * sigma * A
    loss = 0.5 * sigma * omega**2 * abs(A) ** 2
    for key, val in (
        ("eddy_current_a_m2", eddy),
        ("joule_density_w_m3", loss),
        ("radial_flux_wb", radial),
        ("axial_flux_wb", axial),
        ("divergence_flux_wb", div),
    ):
        if not np.allclose(r[key], val, rtol=1e-10, atol=1e-15):
            raise ValueError(f"Native electromagnetic ledger mismatch: {key}")
    Z, Z0, P = quantities(c, r)
    S = 0.5 * c.current_peak_a**2 * Z
    Q = 0.5 * omega * energy
    errors = dict(
        local_operator_relative=float(np.linalg.norm(residual) / np.linalg.norm(rhs)),
        air_local_operator_relative=float(np.linalg.norm(air_residual) / np.linalg.norm(rhs)),
        intact_operator_relative=float(np.linalg.norm(intact_residual) / np.linalg.norm(rhs)),
        intact_real_power_relative=abs(0.5 * c.current_peak_a**2 * Zi.real - Pi) / max(Pi, 1e-30),
        real_power_relative=abs(S.real - P) / max(P, 1e-30),
        reactive_power_relative=abs(S.imag - Q) / max(Q, 1e-30),
        divergence_relative=float(
            np.max(abs(div)) / max(np.max(abs(radial)), np.max(abs(axial)), 1e-30)
        ),
        amp_turn_relative=abs(
            float(np.sum(J * np.diff(re)[:, None] * np.diff(ze)[None, :]))
            / (c.turns * c.current_peak_a)
            - 1
        ),
    )
    dZ = Z - Z0
    if max(errors.values()) > 1e-7 or dZ.real < -1e-10 or dZ.imag > 1e-10:
        raise ValueError(f"Native harmonic power/passivity failure: {errors}")
    return {
        **errors,
        "r_cells": len(re) - 1,
        "z_cells": len(ze) - 1,
        "metal_cells": int(metal.sum()),
        "coil_cells": int(coil.sum()),
        "skin_depth_m": float(np.sqrt(2 / (omega * MU0 * c.conductivity_s_m))),
        "loaded_resistance_ohm": float(Z.real),
        "loaded_reactance_ohm": float(Z.imag),
        "air_reactance_ohm": float(Z0.imag),
        "delta_resistance_ohm": float(dZ.real),
        "delta_reactance_ohm": float(dZ.imag),
        "delta_impedance_abs_ohm": float(abs(dZ)),
        "joule_power_w": P,
        "reactive_power_var": float(Q),
        "intact_resistance_ohm": float(Zi.real),
        "intact_reactance_ohm": float(Zi.imag),
        "recess_contrast_real_ohm": float((Z - Zi).real),
        "recess_contrast_imag_ohm": float((Z - Zi).imag),
        "recess_contrast_abs_ohm": float(abs(Z - Zi)),
        "peak_eddy_current_a_m2": float(np.max(abs(eddy))),
        "peak_joule_density_w_m3": float(np.max(loss)),
        "metal_volume_m3": float(vol[metal].sum()),
    }


def skin_depth_reference(c=EddyCouponConfig(), cells_per_skin=20):
    """Independent planar finite slab diffusion solution for a Dirichlet field.

    Solve 1D FV -A''+i omega mu sigma A=0 with front A=1 and
    back A=0 at 8 skin depths. Compare against exact complex sinh profile;
    near-surface e-fold magnitude is the semi-infinite limit.
    """
    delta = np.sqrt(2 / (2 * np.pi * c.frequency_hz * MU0 * c.conductivity_s_m))
    N = 8 * cells_per_skin
    L = 8 * delta
    h = L / N
    z = (np.arange(N) + 0.5) * h
    k = (1 + 1j) / delta
    diag = np.full(N, 2.0 + 1j * 0) * 1 / h
    diag[[0, -1]] += 1 / h
    diag += 1j * (2 * np.pi * c.frequency_hz * MU0 * c.conductivity_s_m) * h
    A = diags([-np.ones(N - 1) / h, diag, -np.ones(N - 1) / h], [-1, 0, 1], format="csc")
    rhs = np.zeros(N, complex)
    rhs[0] = 2 / h
    u = spsolve(A, rhs)
    exact = np.sinh(k * (L - z)) / np.sinh(k * L)
    relative = float(np.linalg.norm(u - exact) / np.linalg.norm(exact))
    at_delta = np.interp(delta, z, abs(u))
    return {
        "skin_depth_m": float(delta),
        "complex_l2": relative,
        "amplitude_at_skin_depth": float(at_delta),
        "semi_infinite_amplitude": float(np.exp(-1)),
        "skin_depth_amplitude_relative": float(abs(at_delta / np.exp(-1) - 1)),
    }
