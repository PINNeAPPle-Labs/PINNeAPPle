"""Refined 2-D plate heat treatment with conservative latent-phase coupling.

Full width and thickness, uniform through extrusion length. Four independent
film boundaries. Explicit conservative thermal flux, implicit local enthalpy
inversion with frozen-rate Arrhenius phase relaxation at updated temperature.
Illustrative binary Gibbs law, or monotone optional externally computed phase
table. No production steel or calibrated CCT/TTT, morphology, diffusion,
transformation strain or industrial qualification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .phase_heat_treatment import R_GAS, BinaryGibbs

LIMITATIONS = (
    "Full-section 2-D extruded plate thermal FV with four film faces, constant "
    "thermal properties and conservative sensible+phenomenological latent enthalpy, "
    "local relaxation of a binary phase fraction. Illustrative Gibbs or optional "
    "user TDB equilibrium fraction table; no grain morphology, intercell solute diffusion, "
    "transformation strain, calibrated kinetics/phase enthalpy, real steel or field qualification."
)


@dataclass(frozen=True)
class PhasePlateConfig:
    width_m: float = 0.10
    thickness_m: float = 0.04
    length_m: float = 0.20
    nx: int = 16
    nz: int = 12
    bulk_b_mole_fraction: float = 0.34
    initial_k: float = 650.0
    peak_furnace_k: float = 1100.0
    final_furnace_k: float = 650.0
    heat_duration_s: float = 180.0
    soak_duration_s: float = 150.0
    cool_duration_s: float = 300.0
    top_film_w_m2k: float = 220.0
    bottom_film_w_m2k: float = 120.0
    left_film_w_m2k: float = 100.0
    right_film_w_m2k: float = 140.0
    bottom_offset_k: float = -20.0
    left_offset_k: float = -15.0
    right_offset_k: float = -30.0
    conductivity_w_mk: float = 30.0
    volumetric_heat_capacity_j_m3k: float = 4.5e6
    latent_heat_j_m3: float = 2e8
    rate_at_reference_per_s: float = 0.035
    activation_energy_j_mol: float = 42000.0
    reference_temperature_k: float = 900.0
    stability_factor: float = 0.8
    max_dt_s: float = 0.0
    gibbs: BinaryGibbs = BinaryGibbs()

    def __post_init__(self):
        values = [v for k, v in self.__dict__.items() if k != "gibbs"]
        if not np.isfinite(values).all():
            raise ValueError("nonfinite plate parameters")
        positive = (
            self.width_m,
            self.thickness_m,
            self.length_m,
            self.initial_k,
            self.peak_furnace_k,
            self.final_furnace_k,
            self.heat_duration_s,
            self.soak_duration_s,
            self.cool_duration_s,
            self.conductivity_w_mk,
            self.volumetric_heat_capacity_j_m3k,
            self.rate_at_reference_per_s,
            self.activation_energy_j_mol,
            self.reference_temperature_k,
        )
        films = (
            self.top_film_w_m2k,
            self.bottom_film_w_m2k,
            self.left_film_w_m2k,
            self.right_film_w_m2k,
        )
        if (
            min(positive) <= 0
            or min(films) < 0
            or self.latent_heat_j_m3 < 0
            or not 0 < self.bulk_b_mole_fraction < 1
            or not 0 < self.stability_factor <= 0.9
            or self.max_dt_s < 0
            or not isinstance(self.nx, int)
            or not isinstance(self.nz, int)
            or not 4 <= self.nx <= 80
            or not 4 <= self.nz <= 80
            or not max(self.initial_k, self.final_furnace_k) < self.peak_furnace_k
        ):
            raise ValueError("outside declared plate thermal/kinetic domain")
        offsets = np.array([0.0, self.bottom_offset_k, self.left_offset_k, self.right_offset_k])
        self.gibbs.tie_line(
            np.r_[
                self.initial_k + offsets,
                self.peak_furnace_k + offsets,
                self.final_furnace_k + offsets,
                self.reference_temperature_k,
            ]
        )

    @property
    def axes(self):
        return np.linspace(0, self.width_m, self.nx + 1), np.linspace(
            0, self.thickness_m, self.nz + 1
        )

    @property
    def spacing(self):
        return self.width_m / self.nx, self.thickness_m / self.nz

    @property
    def volume(self):
        dx, dz = self.spacing
        return dx * dz * self.length_m


@dataclass(frozen=True)
class PhaseTable:
    """Temperature grid and actual equilibrium beta fraction from an optional TDB.

    The latent inversion requires a nondecreasing beta fraction over the
    modeled temperature domain. This table controls kinetic equilibrium only;
    it is not a calibrated transformation enthalpy or nonequilibrium EOS.
    """

    temperature_k: np.ndarray
    beta_fraction: np.ndarray

    def arrays(self):
        t = np.asarray(self.temperature_k, float)
        f = np.asarray(self.beta_fraction, float)
        if (
            t.ndim != 1
            or len(t) < 3
            or f.shape != t.shape
            or not np.isfinite(t).all()
            or not np.isfinite(f).all()
            or np.any(np.diff(t) <= 0)
            or np.any((f < 0) | (f > 1))
            or np.any(np.diff(f) < 0)
        ):
            raise ValueError("latent-kinetic table must be finite, bounded and nondecreasing")
        return t, f


def phase_fraction(c, T, table=None):
    if table is None:
        model = c.gibbs
        # Exact equal-curvature lever rule clipped only at physical pure-phase limits.
        slope = model.entropy_j_mol_k / (
            model.curvature_j_mol * (model.beta_minimum - model.alpha_minimum) ** 2
        )
        intercept = (c.bulk_b_mole_fraction - model.alpha_minimum) / (
            model.beta_minimum - model.alpha_minimum
        ) - slope * model.transition_k
        return np.clip(intercept + slope * np.asarray(T), 0.0, 1.0)
    t, f = table.arrays()
    a = np.asarray(T)
    if np.any(a < t[0]) or np.any(a > t[-1]):
        raise ValueError("temperature outside user phase table")
    return np.interp(a, t, f)


def stable_dt(c):
    dx, dz = c.spacing
    V = c.volume
    k = c.conductivity_w_mk
    conductance = 2 * k * V * (1 / dx**2 + 1 / dz**2) + V * (
        (c.top_film_w_m2k + c.bottom_film_w_m2k) / dz
        + (c.left_film_w_m2k + c.right_film_w_m2k) / dx
    )
    bound = c.stability_factor * c.volumetric_heat_capacity_j_m3k * V / conductance
    return min(bound, c.max_dt_s) if c.max_dt_s > 0 else bound


def schedule(c):
    dmax = stable_dt(c)
    t = [0.0]
    gas = [c.initial_k]
    for length, start, stop in (
        (c.heat_duration_s, c.initial_k, c.peak_furnace_k),
        (c.soak_duration_s, c.peak_furnace_k, c.peak_furnace_k),
        (c.cool_duration_s, c.peak_furnace_k, c.final_furnace_k),
    ):
        n = int(np.ceil(length / dmax))
        ts = t[-1] + np.linspace(0, length, n + 1)[1:]
        t.extend(ts.tolist())
        gas.extend(np.linspace(start, stop, n + 1)[1:].tolist())
    if len(t) > 16000:
        raise ValueError("bounded explicit plate time budget exceeded")
    bath = np.asarray(gas)[:, None] + np.array(
        [0.0, c.bottom_offset_k, c.left_offset_k, c.right_offset_k]
    )
    return np.asarray(t), bath


def heat_rate(c, T, bath):
    """Conservative W per cell and four signed incoming film powers."""
    dx, dz = c.spacing
    V = c.volume
    k = c.conductivity_w_mk
    rate = np.zeros_like(T)
    fx = k * V / dx**2 * (T[:-1] - T[1:])
    rate[:-1] -= fx
    rate[1:] += fx
    fz = k * V / dz**2 * (T[:, :-1] - T[:, 1:])
    rate[:, :-1] -= fz
    rate[:, 1:] += fz
    powers = []
    for loc, h, d, tb in (
        (np.s_[:, -1], c.top_film_w_m2k, dz, bath[0]),
        (np.s_[:, 0], c.bottom_film_w_m2k, dz, bath[1]),
        (np.s_[0, :], c.left_film_w_m2k, dx, bath[2]),
        (np.s_[-1, :], c.right_film_w_m2k, dx, bath[3]),
    ):
        G = 0.0 if h == 0 else (V / d) / (d / (2 * k) + 1 / h)
        q = G * (tb - T[loc])
        rate[loc] += q
        powers.append(float(q.sum()))
    return rate, np.asarray(powers)


def invert_enthalpy(c, H, beta_old, w, table=None):
    """Solve C*T + latent*((1-w)*old+w*eq(T)) = H.

    Default synthetic lever rule is exactly piecewise affine and inverted
    analytically. For actual monotone TDB table interpolation, solve monotone
    local relation by bisection on its declared temperature domain.
    """
    C = c.volumetric_heat_capacity_j_m3k
    L = c.latent_heat_j_m3
    fixed = (1 - w) * beta_old
    if table is None:
        m = c.gibbs
        slope = m.entropy_j_mol_k / (m.curvature_j_mol * (m.beta_minimum - m.alpha_minimum) ** 2)
        intercept = (c.bulk_b_mole_fraction - m.alpha_minimum) / (
            m.beta_minimum - m.alpha_minimum
        ) - slope * m.transition_k
        mid = (H - L * (fixed + w * intercept)) / (C + L * w * slope)
        t0 = (H - L * fixed) / C
        t1 = (H - L * (fixed + w)) / C
        T = np.where(
            intercept + slope * mid < 0, t0, np.where(intercept + slope * mid > 1, t1, mid)
        )
    else:
        t, f = table.arrays()
        lo = np.full_like(H, t[0])
        hi = np.full_like(H, t[-1])
        if np.any(H < C * lo + L * (fixed + w * f[0])) or np.any(
            H > C * hi + L * (fixed + w * f[-1])
        ):
            raise ValueError("enthalpy outside monotone equilibrium table domain")
        for _ in range(44):
            mid = 0.5 * (lo + hi)
            val = C * mid + L * (fixed + w * np.interp(mid, t, f))
            lo = np.where(val < H, mid, lo)
            hi = np.where(val < H, hi, mid)
        T = 0.5 * (lo + hi)
    beta = fixed + w * phase_fraction(c, T, table)
    return T, beta


@dataclass(frozen=True)
class PhasePlateResult:
    time_s: np.ndarray
    bath_temperature_k: np.ndarray
    temperature_k: np.ndarray
    beta_fraction: np.ndarray
    face_heat_rate_w: np.ndarray
    cumulative_face_heat_j: np.ndarray
    sensible_inventory_j: np.ndarray
    latent_inventory_j: np.ndarray

    def diagnostics(self, c):
        h = self.sensible_inventory_j + self.latent_inventory_j
        res = h - h[0] - self.cumulative_face_heat_j.sum(1)
        scale = max(
            float(np.max(abs(h - h[0]))),
            float(np.max(abs(self.cumulative_face_heat_j).sum(1))),
            # Adiabatic phase relaxation exchanges sensible and latent energy
            # without net external heat. Scale roundoff by the actual exchanged
            # inventories as well, and report absolute residual transparently.
            float(
                np.max(
                    abs(self.sensible_inventory_j - self.sensible_inventory_j[0])
                    + abs(self.latent_inventory_j - self.latent_inventory_j[0])
                )
            ),
            1.0,
        )
        return {
            "relative_energy_residual": float(np.max(abs(res)) / scale),
            "absolute_energy_residual_j": float(np.max(abs(res))),
            "energy_residual_scale_j": scale,
            "maximum_temperature_k": float(self.temperature_k.max()),
            "maximum_beta_fraction": float(self.beta_fraction.max()),
            "minimum_beta_fraction": float(self.beta_fraction.min()),
            "max_latent_inventory_change_j": float(
                np.max(abs(self.latent_inventory_j - self.latent_inventory_j[0]))
            ),
        }


def solve_phase_plate(c: PhasePlateConfig, *, table=None, initial_beta=None):
    """Actual explicit conductive FV and implicit two-way latent kinetic step."""
    t, bath = schedule(c)
    shape = (c.nx, c.nz)
    T = np.full(shape, c.initial_k)
    beta = (
        phase_fraction(c, T, table)
        if initial_beta is None
        else np.broadcast_to(initial_beta, shape).astype(float).copy()
    )
    if np.any((beta < 0) | (beta > 1)):
        raise ValueError("invalid initial phase fraction")
    V = c.volume
    C = c.volumetric_heat_capacity_j_m3k
    L = c.latent_heat_j_m3
    H = C * T + L * beta
    th = [T.copy()]
    bh = [beta.copy()]
    rates = [np.zeros(4)]
    ledger = [np.zeros(4)]
    sensible = [float(C * V * T.sum())]
    latent = [float(L * V * beta.sum())]
    for i, dt in enumerate(np.diff(t), 1):
        # Explicit heat rate evaluated at the previous actual temperature and
        # midpoint film bath. Then invert coupled local total enthalpy.
        net, powers = heat_rate(c, T, 0.5 * (bath[i] + bath[i - 1]))
        H = H + dt * net / V
        rate = c.rate_at_reference_per_s * np.exp(
            -c.activation_energy_j_mol / R_GAS * (1 / T - 1 / c.reference_temperature_k)
        )
        w = -np.expm1(-rate * dt)
        T, beta = invert_enthalpy(c, H, beta, w, table)
        if (
            not np.isfinite(T).all()
            or np.any((T < c.gibbs.min_temperature_k) | (T > c.gibbs.max_temperature_k))
            or np.any((beta < 0) | (beta > 1))
        ):
            raise RuntimeError("coupled thermal/kinetic state outside declared domain")
        th.append(T.copy())
        bh.append(beta.copy())
        rates.append(powers)
        ledger.append(ledger[-1] + dt * powers)
        sensible.append(float(C * V * T.sum()))
        latent.append(float(L * V * beta.sum()))
    result = PhasePlateResult(*map(np.asarray, (t, bath, th, bh, rates, ledger, sensible, latent)))
    if result.diagnostics(c)["relative_energy_residual"] > 1e-9:
        raise RuntimeError("plate coupled energy ledger failed")
    return result
