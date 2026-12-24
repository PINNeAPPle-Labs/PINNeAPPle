"""Illustrative conservative binary compositional and thermal displacement.

Equal constant phase molar volumes and pressure/temperature-dependent
illustrative K values. Isothermal flash at the local supplied temperature;
no cubic EOS, calibrated CO2 solubility/miscibility, phase enthalpy, water,
capillary pressure, geomechanics, trapping, industrial EOR or reserve claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LIMITATIONS = (
    "One-dimensional, equal constant phase molar volume binary CO2/pseudo-oil "
    "displacement, illustrative K-value Rachford–Rice flash, imposed total rate "
    "and Darcy pressure iteration; separate sensible thermal transport with rock bath. "
    "No EOS, phase enthalpy, water, capillarity, gravity, dispersion, calibrated miscibility, "
    "dissolution/storage, actual EOR/recovery forecasts or reserves. Not OPM."
)


def binary_flash(z, k_co2, k_oil):
    """Bounded exact binary Rachford–Rice solution for K_CO2>1>K_oil>0.

    Returns vapor mole fraction and CO2 mole fractions in liquid/vapor.
    Absent-phase composition is a normalized virtual incipient phase, never a
    measured dissolved concentration. Actual phases satisfy mass balance.
    """
    z, k1, k2 = np.broadcast_arrays(np.asarray(z, float), k_co2, k_oil)
    if (
        not all(np.isfinite(a).all() for a in (z, k1, k2))
        or np.any((z < 0) | (z > 1))
        or np.any(k1 <= 1)
        or np.any((k2 <= 0) | (k2 >= 1))
    ):
        raise ValueError("binary flash requires 0<=z<=1 and K_CO2>1>K_oil>0")
    a = k1 - 1
    b = k2 - 1
    f0 = z * a + (1 - z) * b
    f1 = z * a / k1 + (1 - z) * b / k2
    beta = np.where(f0 <= 0, 0.0, np.where(f1 >= 0, 1.0, -f0 / (a * b)))
    x = z / (1 + beta * a)
    y = k1 * x
    x = np.where(beta >= 1, (z / k1) / (z / k1 + (1 - z) / k2), x)
    y = np.where(beta <= 0, k1 * z / (k1 * z + k2 * (1 - z)), y)
    y = np.where(beta >= 1, z, y)
    if np.any((beta < 0) | (beta > 1)) or not np.allclose(
        (1 - beta) * x + beta * y, z, rtol=1e-12, atol=1e-12
    ):
        raise RuntimeError("binary flash phase closure failed")
    return beta, x, y


@dataclass(frozen=True)
class CompositionalConfig:
    length_m: float = 70.0
    cross_section_m2: float = 20.0
    porosity: float = 0.22
    permeability_m2: float = 8e-13
    outlet_pressure_pa: float = 8.5e6
    darcy_speed_m_s: float = 2.5e-6
    injected_pore_volumes: float = 0.65
    initial_co2_mole_fraction: float = 0.04
    injection_co2_mole_fraction: float = 0.85
    molar_density_mol_m3: float = 10000.0
    liquid_viscosity_pa_s: float = 0.004
    vapor_viscosity_pa_s: float = 0.0001
    initial_temperature_k: float = 340.0
    injection_temperature_k: float = 320.0
    rock_temperature_k: float = 340.0
    bulk_heat_capacity_j_m3k: float = 2.5e6
    fluid_heat_capacity_j_m3k: float = 1.8e6
    rock_exchange_w_m3k: float = 0.03
    reference_pressure_pa: float = 8e6
    reference_temperature_k: float = 340.0
    reference_k_co2: float = 2.8
    reference_k_oil: float = 0.12
    cells: int = 40
    transport_cfl: float = 0.06

    def __post_init__(self):
        vals = np.array(list(self.__dict__.values()), float)
        if not np.isfinite(vals).all() or np.min(vals) <= 0:
            raise ValueError("positive finite configuration required")
        if not (
            0 < self.porosity < 1
            and 0 < self.initial_co2_mole_fraction < self.injection_co2_mole_fraction <= 1
            and self.reference_k_co2 > 1 > self.reference_k_oil > 0
            and isinstance(self.cells, int)
            and 8 <= self.cells <= 400
            and 0 < self.transport_cfl <= 0.12
            and self.bulk_heat_capacity_j_m3k >= self.porosity * self.fluid_heat_capacity_j_m3k
            and 280
            <= min(
                self.initial_temperature_k, self.injection_temperature_k, self.rock_temperature_k
            )
            and max(
                self.initial_temperature_k, self.injection_temperature_k, self.rock_temperature_k
            )
            <= 400
        ):
            raise ValueError("outside declared binary displacement model")

    @property
    def dx(self):
        return self.length_m / self.cells

    @property
    def cell_volume_m3(self):
        return self.cross_section_m2 * self.dx

    @property
    def cell_moles(self):
        return self.porosity * self.cell_volume_m3 * self.molar_density_mol_m3

    @property
    def flow_mol_s(self):
        return self.cross_section_m2 * self.darcy_speed_m_s * self.molar_density_mol_m3

    @property
    def duration_s(self):
        return self.injected_pore_volumes * self.porosity * self.length_m / self.darcy_speed_m_s

    def k_values(self, p, T):
        p, T = np.broadcast_arrays(p, T)
        if np.any(p <= 0) or not np.isfinite(p).all() or not np.isfinite(T).all():
            raise ValueError("invalid flash pressure/temperature")
        k1 = (
            self.reference_k_co2
            * self.reference_pressure_pa
            / p
            * np.exp(0.004 * (T - self.reference_temperature_k))
        )
        k2 = (
            self.reference_k_oil
            * self.reference_pressure_pa
            / p
            * np.exp(0.002 * (T - self.reference_temperature_k))
        )
        return k1, k2

    def state(self, z, p, T):
        beta, x, y = binary_flash(z, *self.k_values(p, T))
        # Equal constant molar volume: beta equals the model phase volume
        # fraction; it is not a calibrated real gas saturation.
        ml = (1 - beta) ** 2 / self.liquid_viscosity_pa_s
        mv = beta**2 / self.vapor_viscosity_pa_s
        mobility = ml + mv
        flux_co2 = (ml * x + mv * y) / mobility
        return beta, x, y, mobility, flux_co2


def pressure_state(c, z, T, guess=None):
    """Fixed rate / fixed outlet-pressure discretized Darcy closure."""
    p = np.full(c.cells, c.outlet_pressure_pa) if guess is None else np.asarray(guess).copy()
    for _ in range(100):
        beta, x, y, mobility, flux = c.state(z, p, T)
        delta = c.darcy_speed_m_s * c.dx / (c.permeability_m2 * mobility)
        target = c.outlet_pressure_pa + np.cumsum(delta[::-1])[::-1] - 0.5 * delta
        if np.max(abs(target - p)) <= 1e-8 * c.outlet_pressure_pa:
            p = target
            beta, x, y, mobility, flux = c.state(z, p, T)
            delta = c.darcy_speed_m_s * c.dx / (c.permeability_m2 * mobility)
            residual = float(
                np.max(abs(c.outlet_pressure_pa + np.cumsum(delta[::-1])[::-1] - 0.5 * delta - p))
                / c.outlet_pressure_pa
            )
            if residual > 1e-7:
                raise RuntimeError("Darcy pressure iteration residual")
            return p, beta, x, y, flux, residual
        p = 0.3 * p + 0.7 * target
    raise RuntimeError("Darcy pressure iteration did not converge")


@dataclass(frozen=True)
class CompositionalResult:
    time_s: np.ndarray
    x_m: np.ndarray
    pressure_pa: np.ndarray
    temperature_k: np.ndarray
    co2_mole_fraction: np.ndarray
    vapor_fraction: np.ndarray
    liquid_co2_mole_fraction: np.ndarray
    vapor_co2_mole_fraction: np.ndarray
    upwind_co2_flux_fraction: np.ndarray
    relative_darcy_residual: np.ndarray
    cumulative_in_co2_mol: np.ndarray
    cumulative_out_co2_mol: np.ndarray
    cumulative_in_total_mol: np.ndarray
    cumulative_out_total_mol: np.ndarray
    cumulative_in_heat_j: np.ndarray
    cumulative_out_heat_j: np.ndarray
    cumulative_rock_heat_j: np.ndarray
    co2_inventory_mol: np.ndarray
    sensible_inventory_j: np.ndarray

    def diagnostics(self, c):
        z = self.co2_inventory_mol
        er = z - z[0] - self.cumulative_in_co2_mol + self.cumulative_out_co2_mol
        energy = self.sensible_inventory_j
        ee = (
            energy
            - energy[0]
            - self.cumulative_in_heat_j
            + self.cumulative_out_heat_j
            - self.cumulative_rock_heat_j
        )
        bulk = (
            1 - self.vapor_fraction
        ) * self.liquid_co2_mole_fraction + self.vapor_fraction * self.vapor_co2_mole_fraction
        return {
            "max_relative_co2_residual": float(np.max(abs(er)) / max(c.cell_moles * c.cells, 1.0)),
            "max_relative_sensible_energy_residual": float(
                np.max(abs(ee)) / max(abs(energy[0]), 1.0)
            ),
            "max_phase_component_residual": float(np.max(abs(bulk - self.co2_mole_fraction))),
            "max_relative_darcy_residual": float(self.relative_darcy_residual.max()),
            "produced_co2_mol": float(self.cumulative_out_co2_mol[-1]),
            "injected_co2_mol": float(self.cumulative_in_co2_mol[-1]),
        }


def solve_compositional(c: CompositionalConfig):
    """Explicit conservative upwind model and adaptive admissibility guard.

    Time events use actual accepted dt; reject and halve a step if a raw
    mole fraction leaves its mathematical range; no clipping or correction.
    """
    n = c.cells
    z = np.full(n, c.initial_co2_mole_fraction)
    T = np.full(n, c.initial_temperature_k)
    time = [0.0]
    zhist = [z.copy()]
    temp = [T.copy()]
    ph = []
    beta_hist = []
    xhist = []
    yhist = []
    fluxhist = []
    presres = []
    inc = [0.0]
    out = [0.0]
    itotal = [0.0]
    ototal = [0.0]
    ein = [0.0]
    eout = [0.0]
    erock = [0.0]
    moles = [float(z.sum() * c.cell_moles)]
    volume = c.cell_volume_m3
    storage = c.bulk_heat_capacity_j_m3k * volume
    efactor = c.darcy_speed_m_s * c.cross_section_m2 * c.fluid_heat_capacity_j_m3k
    thermal = [float(T.sum() * storage)]
    dtmax = min(
        c.transport_cfl * c.cell_moles / c.flow_mol_s,
        0.5 * storage / (efactor + c.rock_exchange_w_m3k * volume),
    )
    p = None
    while True:
        p, beta, x, y, flux, res = pressure_state(c, z, T, p)
        ph.append(p.copy())
        beta_hist.append(beta)
        xhist.append(x)
        yhist.append(y)
        fluxhist.append(flux)
        presres.append(res)
        remaining = c.duration_s - time[-1]
        if remaining <= 1e-10 * c.duration_s:
            break
        dt = min(dtmax, remaining)
        co2_faces = np.r_[c.injection_co2_mole_fraction, flux] * c.flow_mol_s
        heat_faces = np.r_[c.injection_temperature_k, T] * efactor
        rock = c.rock_exchange_w_m3k * volume * (c.rock_temperature_k - T)
        while True:
            next_z = z + dt * (co2_faces[:-1] - co2_faces[1:]) / c.cell_moles
            next_T = T + dt * (heat_faces[:-1] - heat_faces[1:] + rock) / storage
            if np.all((next_z >= 0) & (next_z <= 1)) and np.all((next_T >= 280) & (next_T <= 400)):
                break
            dt *= 0.5
            if dt < 1e-8 * dtmax:
                raise RuntimeError("admissibility limiter exhausted")
        time.append(time[-1] + dt)
        inc.append(inc[-1] + dt * co2_faces[0])
        out.append(out[-1] + dt * co2_faces[-1])
        itotal.append(itotal[-1] + dt * c.flow_mol_s)
        ototal.append(ototal[-1] + dt * c.flow_mol_s)
        ein.append(ein[-1] + dt * heat_faces[0])
        eout.append(eout[-1] + dt * heat_faces[-1])
        erock.append(erock[-1] + dt * rock.sum())
        z = next_z
        T = next_T
        zhist.append(z.copy())
        temp.append(T.copy())
        moles.append(float(z.sum() * c.cell_moles))
        thermal.append(float(T.sum() * storage))
        if len(time) > 12000:
            raise RuntimeError("bounded transport budget exceeded")
    r = CompositionalResult(
        *map(
            np.asarray,
            (
                time,
                (np.arange(n) + 0.5) * c.dx,
                ph,
                temp,
                zhist,
                beta_hist,
                xhist,
                yhist,
                fluxhist,
                presres,
                inc,
                out,
                itotal,
                ototal,
                ein,
                eout,
                erock,
                moles,
                thermal,
            ),
        )
    )
    d = r.diagnostics(c)
    if (
        max(
            d["max_relative_co2_residual"],
            d["max_relative_sensible_energy_residual"],
            d["max_phase_component_residual"],
        )
        > 1e-10
    ):
        raise RuntimeError(f"native component/thermal ledger failed: {d}")
    return r
