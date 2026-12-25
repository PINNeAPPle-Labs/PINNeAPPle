"""Low-frequency civil round AC conductor, RMS phasor, internal skin effect.

Axisymmetric magnetoquasistatic radial finite volumes in homogeneous solid
metal; no external circuit proximity effects, temperature coupling or rating.
Only ordinary low-frequency AC cable laboratory parameters, no pulsed, RF,
radar or defense applications.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.special import iv

MU0 = 4e-7 * np.pi
LIMITATIONS = (
    "Civil low-frequency AC solid cylindrical metal conductor, RMS phasor e^{+iwt}, "
    "long straight isolated homogeneous round cross section, internal losses only. "
    "No proximity, external inductance, thermal/insulation/current rating, pulsed/RF or defense use. "
    "Legacy slab/vector-potential preset and laboratory alias are unchanged."
)


@dataclass(frozen=True)
class ConductorConfig:
    radius_m: float = 0.010
    length_m: float = 0.40
    sigma_s_m: float = 5.8e7
    relative_mu: float = 1.0
    frequency_hz: float = 60.0
    current_rms_a: float = 5.0
    n: int = 48

    def validate(self):
        v = [
            self.radius_m,
            self.length_m,
            self.sigma_s_m,
            self.relative_mu,
            self.frequency_hz,
            self.current_rms_a,
        ]
        if (
            not np.all(np.isfinite(v))
            or not 0.002 <= self.radius_m <= 0.025
            or not 0.1 <= self.length_m <= 2.0
            or not 1e7 <= self.sigma_s_m <= 6.5e7
            or not 1 <= self.relative_mu <= 1.1
            or not 0.01 <= self.frequency_hz <= 100
            or not 0.1 <= self.current_rms_a <= 20
            or not isinstance(self.n, int)
            or not 8 <= self.n <= 2048
        ):
            raise ValueError(
                "Outside ordinary low-frequency civil solid-conductor laboratory scope"
            )

    @property
    def omega_mu(self):
        return 2 * np.pi * self.frequency_hz * MU0 * self.relative_mu


def mesh(c):
    c.validate()
    edge = np.linspace(0, c.radius_m, c.n + 1)
    h = edge[1]
    r = (edge[1:] + edge[:-1]) / 2
    area = np.pi * np.diff(edge**2)
    G = 2 * np.pi * edge / h
    G[-1] *= 2.0
    return edge, r, area, G


def analytic(c):
    """Independent modified-Bessel field and exact complex internal impedance."""
    edge, r, A, _ = mesh(c)
    k = np.sqrt(1j * c.omega_mu * c.sigma_s_m)
    # Exact annular averages, integral r I0(kr) = r I1(kr)/k
    integ = 2 * np.pi * np.diff(edge * iv(1, k * edge)) / k
    total = 2 * np.pi * c.radius_m * iv(1, k * c.radius_m) / k
    J = c.current_rms_a * integ / (A * total)
    Es = c.current_rms_a * iv(0, k * c.radius_m) / (c.sigma_s_m * total)
    return J, Es / c.current_rms_a


def solve(c):
    e, r, A, G = mesh(c)
    m = c.omega_mu
    diag = G[:-1] + G[1:] + 1j * m * c.sigma_s_m * A
    M = diags((-G[1:-1], diag, -G[1:-1]), (-1, 0, 1), format="csc")
    b = np.zeros(c.n, complex)
    b[-1] = G[-1]
    E = spsolve(M, b)
    scale = c.current_rms_a / (c.sigma_s_m * np.sum(A * E))
    E *= scale
    Es = scale
    J = c.sigma_s_m * E
    # positive outward derivative flux across each circumference
    derivative = np.r_[0j, G[1:-1] * np.diff(E), G[-1] * (Es - E[-1])]
    H = np.zeros_like(derivative)
    H[1:] = derivative[1:] / (1j * m * 2 * np.pi * e[1:])
    joule = np.abs(J) ** 2 / c.sigma_s_m
    return dict(
        edge_m=e,
        radius_m=r,
        ring_area_m2=A,
        electric_v_m=E,
        current_density_a_m2=J,
        surface_electric_v_m=np.array(Es),
        radial_derivative_flux_v_m=derivative,
        magnetic_a_m=H,
        joule_w_m3=joule,
    )


def audit(c, r):
    e, rad, A, G = mesh(c)
    for key, v in (("edge_m", e), ("radius_m", rad), ("ring_area_m2", A)):
        if not np.array_equal(r[key], v):
            raise ValueError("Native cylindrical geometry mismatch")
    E = r["electric_v_m"]
    J = r["current_density_a_m2"]
    Es = complex(r["surface_electric_v_m"])
    m = c.omega_mu
    if E.shape != (c.n,) or not np.all(np.isfinite(E)) or not np.isfinite(Es):
        raise ValueError("Invalid native field")
    d = np.r_[0j, G[1:-1] * np.diff(E), G[-1] * (Es - E[-1])]
    H = np.zeros_like(d)
    H[1:] = d[1:] / (1j * m * 2 * np.pi * e[1:])
    current = np.sum(J * A)
    P = float(np.sum(np.abs(J) ** 2 / c.sigma_s_m * A))
    Q = float((np.sum(G[1:-1] * abs(np.diff(E)) ** 2) + G[-1] * abs(Es - E[-1]) ** 2) / m)
    S = Es * np.conj(current)
    Jr, Z = analytic(c)
    Znum = Es / c.current_rms_a
    Rdc = 1 / (np.pi * c.radius_m**2 * c.sigma_s_m)
    norm = max(abs(current), 1e-30)
    return {
        "total_current_relative": float(abs(current - c.current_rms_a) / c.current_rms_a),
        "local_maxwell_relative": float(
            np.sum(abs(np.diff(d) - 1j * m * J * A)) / max(abs(m * current), 1e-30)
        ),
        "ampere_surface_relative": float(abs(2 * np.pi * c.radius_m * H[-1] - current) / norm),
        "constitutive_relative": float(
            np.linalg.norm(J - c.sigma_s_m * E) / max(np.linalg.norm(J), 1e-30)
        ),
        "joule_archive_relative": float(
            np.linalg.norm(r["joule_w_m3"] - abs(J) ** 2 / c.sigma_s_m)
            / max(np.linalg.norm(r["joule_w_m3"]), 1e-30)
        ),
        "derivative_archive_relative": float(
            np.linalg.norm(r["radial_derivative_flux_v_m"] - d) / max(np.linalg.norm(d), 1e-30)
        ),
        "magnetic_archive_relative": float(
            np.linalg.norm(r["magnetic_a_m"] - H) / max(np.linalg.norm(H), 1e-30)
        ),
        "complex_power_relative": float(abs(S - complex(P, Q)) / max(abs(S), 1e-30)),
        "analytic_current_relative_l2": float(
            np.sqrt(np.sum(A * abs(J - Jr) ** 2) / np.sum(A * abs(Jr) ** 2))
        ),
        "analytic_impedance_relative": float(abs(Znum - Z) / abs(Z)),
        "skin_depth_m": float(np.sqrt(2 / (m * c.sigma_s_m))),
        "resistance_ohm_per_m": float(Znum.real),
        "reactance_ohm_per_m": float(Znum.imag),
        "ac_dc_ratio": float(Znum.real / Rdc),
        "joule_w_per_m": P,
        "reactive_var_per_m": Q,
        "joule_w": P * c.length_m,
        "current_rms_a": float(abs(current)),
        "peak_current_density_a_m2": float(np.max(abs(J))),
    }
