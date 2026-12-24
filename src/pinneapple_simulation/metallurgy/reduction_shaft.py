"""Conservative 1-D transient countercurrent iron oxide reduction.

Cell-averaged inventories per bulk bed volume on a cylindrical axial grid.
Gas travels from z=0 to z=L, solids from L to 0. Two lumped heterogeneous
reactions remove one mole of solid-bound oxygen per mole of H2 or CO:
H2 + O_bound -> H2O, CO + O_bound -> CO2. Fe is advected without reaction.
This is a DRI / BF *shaft solid-phase reduction slice*, not a BF process model.
Effective capacities and kinetics are research inputs, not calibrated data.
"""

import math
from dataclasses import dataclass

import numpy as np

STATE = ("h2", "h2o", "co", "co2", "n2", "fe", "bound_o", "gas_sensible", "solid_sensible")
INVARIANTS = ("Fe_mol", "O_mol", "H_mol", "C_mol", "N_mol", "energy_j")
R = 8.31446261815324
LIMITATIONS = (
    "Constant superficial bulk phase transport and effective phase capacities; cross-sectional averages only. "
    "Lumped oxygen removal, not separate hematite/magnetite/wustite phases, pellet diffusion, equilibrium "
    "thermochemistry, gas compressibility, pressure drop, radiation, wall losses, burden permeability, "
    "carbon deposition, coke/raceway combustion, slag, melting, liquid metallurgy or full blast furnace. "
    "No plant calibration, operating recommendations or production approval."
)


@dataclass(frozen=True)
class ShaftConfig:
    length_m: float = 6.0
    radius_m: float = 1.2
    cells: int = 48
    duration_s: float = 750.0
    snapshots: int = 21
    gas_bulk_flow_m3_s: float = 3.0
    solid_speed_m_s: float = 0.001
    gas_inventory_mol_m3: float = 20.0
    fe_inventory_mol_m3: float = 26000.0
    gas_cp_j_mol_k: float = 32.0
    solid_capacity_j_m3_k: float = 1.4e6
    heat_exchange_w_m3_k: float = 180.0
    gas_inlet_k: float = 1170.0
    solid_inlet_k: float = 780.0
    feed_h2: float = 0.55
    feed_h2o: float = 0.04
    feed_co: float = 0.25
    feed_co2: float = 0.04
    inlet_oxygen_per_fe: float = 1.5
    # Apparent first-order rate at the reference temperature, with optional
    # product inhibition. Illustrative parameters, not ore-specific constants.
    rate_h2_s: float = 0.20
    rate_co_s: float = 0.12
    activation_h2_j_mol: float = 55000.0
    activation_co_j_mol: float = 45000.0
    kinetic_reference_k: float = 1000.0
    product_inhibition: float = 2.0
    enthalpy_h2_j_mol_o: float = 30000.0
    enthalpy_co_j_mol_o: float = -10000.0
    cfl: float = 0.75
    max_step_s: float = 1.0

    def __post_init__(self):
        for n in ("cells", "snapshots"):
            x = getattr(self, n)
            if type(x) is not int or x < 2:
                raise ValueError(f"{n} must be integer >= 2")
        for n, x in vars(self).items():
            if not math.isfinite(x):
                raise ValueError(f"{n} must be finite")
        positive = (
            "length_m",
            "radius_m",
            "duration_s",
            "gas_bulk_flow_m3_s",
            "solid_speed_m_s",
            "gas_inventory_mol_m3",
            "fe_inventory_mol_m3",
            "gas_cp_j_mol_k",
            "solid_capacity_j_m3_k",
            "max_step_s",
        )
        if any(getattr(self, n) <= 0 for n in positive):
            raise ValueError("positive dimensions, throughput, inventories and capacities required")
        nonnegative = (
            "heat_exchange_w_m3_k",
            "rate_h2_s",
            "rate_co_s",
            "activation_h2_j_mol",
            "activation_co_j_mol",
            "product_inhibition",
        )
        if any(getattr(self, n) < 0 for n in nonnegative):
            raise ValueError("negative kinetics/heat exchange not allowed")
        if not all(
            250.0 <= t <= 1800.0
            for t in (self.gas_inlet_k, self.solid_inlet_k, self.kinetic_reference_k)
        ):
            raise ValueError("declared research temperature range is 250–1800 K")
        feed = (self.feed_h2, self.feed_h2o, self.feed_co, self.feed_co2)
        if min(feed) < 0 or sum(feed) > 1:
            raise ValueError("invalid mole fractions; nitrogen is the nonnegative remainder")
        if not 0 < self.inlet_oxygen_per_fe <= 1.5 or not 0 < self.cfl <= 1.0:
            raise ValueError("oxygen/Fe must be in (0, 1.5], CFL in (0,1]")

    @property
    def area_m2(self):
        return math.pi * self.radius_m**2

    @property
    def gas_speed_m_s(self):
        return self.gas_bulk_flow_m3_s / self.area_m2

    @property
    def gas_capacity(self):
        return self.gas_inventory_mol_m3 * self.gas_cp_j_mol_k


@dataclass(frozen=True)
class ShaftResult:
    config: ShaftConfig
    z_edges_m: np.ndarray
    time_s: np.ndarray
    state: np.ndarray
    cumulative_inlet: np.ndarray
    cumulative_outlet: np.ndarray
    cumulative_reaction_mol: np.ndarray
    inventory: np.ndarray
    residual: np.ndarray
    relative_residual: np.ndarray
    steps: int

    @property
    def gas_temperature_k(self):
        return self.state[..., 7] / self.config.gas_capacity

    @property
    def solid_temperature_k(self):
        return self.state[..., 8] / self.config.solid_capacity_j_m3_k

    @property
    def gas_mole_fraction(self):
        return self.state[..., :5] / self.state[..., :5].sum(axis=-1, keepdims=True)

    @property
    def oxygen_removal_fraction(self):
        return 1 - self.state[..., 6] / (self.state[..., 5] * self.config.inlet_oxygen_per_fe)

    @property
    def z_m(self):
        return 0.5 * (self.z_edges_m[1:] + self.z_edges_m[:-1])

    def diagnostics(self):
        return {
            "steps": self.steps,
            "gas_residence_s": self.config.length_m / self.config.gas_speed_m_s,
            "solid_residence_s": self.config.length_m / self.config.solid_speed_m_s,
            "duration_over_solid_residence": self.config.duration_s
            * self.config.solid_speed_m_s
            / self.config.length_m,
            "feed_reductant_to_bound_oxygen_flux_molar_ratio": (
                self.config.gas_bulk_flow_m3_s
                * self.config.gas_inventory_mol_m3
                * (self.config.feed_h2 + self.config.feed_co)
                / (
                    self.config.area_m2
                    * self.config.solid_speed_m_s
                    * self.config.fe_inventory_mol_m3
                    * self.config.inlet_oxygen_per_fe
                )
            ),
            "max_relative_closure": dict(
                zip(INVARIANTS, np.abs(self.relative_residual).max(axis=0).tolist(), strict=True)
            ),
            "final_reaction_mol_o": dict(
                zip(
                    ("hydrogen", "carbon_monoxide"),
                    self.cumulative_reaction_mol[-1].tolist(),
                    strict=True,
                )
            ),
            "gas_temperature_range_k": [
                float(self.gas_temperature_k.min()),
                float(self.gas_temperature_k.max()),
            ],
            "solid_temperature_range_k": [
                float(self.solid_temperature_k.min()),
                float(self.solid_temperature_k.max()),
            ],
            "oxygen_removal_range": [
                float(self.oxygen_removal_fraction.min()),
                float(self.oxygen_removal_fraction.max()),
            ],
            "limitations": LIMITATIONS,
            "validated": False,
        }


def invariant_matrix(config):
    # Elements (mol atoms) and sensible + chemical bookkeeping enthalpy (J).
    # Zero chemical enthalpy assigned to reactants; product enthalpy increments
    # are the specified effective reaction enthalpies. Transport those offsets.
    return np.array(
        [
            [0, 0, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 1, 2, 0, 0, 1, 0, 0],
            [2, 2, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 2, 0, 0, 0, 0],
            [0, config.enthalpy_h2_j_mol_o, 0, config.enthalpy_co_j_mol_o, 0, 0, 0, 1, 1],
        ],
        dtype=float,
    )


def _feed(config):
    y = np.array(
        [
            config.feed_h2,
            config.feed_h2o,
            config.feed_co,
            config.feed_co2,
            1 - sum((config.feed_h2, config.feed_h2o, config.feed_co, config.feed_co2)),
        ]
    )
    return np.concatenate(
        [
            y * config.gas_inventory_mol_m3,
            [
                config.fe_inventory_mol_m3,
                config.inlet_oxygen_per_fe * config.fe_inventory_mol_m3,
                config.gas_capacity * config.gas_inlet_k,
                config.solid_capacity_j_m3_k * config.solid_inlet_k,
            ],
        ]
    )


def solve_reduction_shaft(config=None):
    """Integrate cell averages with upwind transport and local split reactions.

    Conservative positivity-preserving transport uses CFL<=1; exponential
    gas consumption is bounded by available solid oxygen, and local phase
    heat exchange uses its exact constant-capacity solution. Reaction energy
    goes to/from the solid sensible reservoir; product chemical enthalpy is
    transported with gas. The actual boundary flux is independently recorded.
    Temperatures outside the declared domain raise rather than clamp.
    """
    c = ShaftConfig() if config is None else config
    if not isinstance(c, ShaftConfig):
        raise TypeError("config must be ShaftConfig")
    edges = np.linspace(0.0, c.length_m, c.cells + 1)
    times = np.linspace(0.0, c.duration_s, c.snapshots)
    dx = c.length_m / c.cells
    vol = c.area_m2 * dx
    cg, cs = c.gas_capacity, c.solid_capacity_j_m3_k
    gas_cols, solid_cols = [0, 1, 2, 3, 4, 7], [5, 6, 8]
    vg, vs = c.gas_speed_m_s, c.solid_speed_m_s
    dt_max = min(c.cfl * dx / max(vg, vs), c.max_step_s)
    if c.duration_s / dt_max > 5_000_000:
        raise ValueError("requested explicit solve exceeds supported step count")
    feed = _feed(c)
    # Initially inlet gas composition everywhere, but both phases at solid inlet T.
    a = np.tile(feed, (c.cells, 1))
    a[:, 7] = cg * c.solid_inlet_k
    matrix = invariant_matrix(c)
    initial = (a.sum(axis=0) * vol) @ matrix.T
    incoming, outgoing = np.zeros(len(STATE)), np.zeros(len(STATE))
    reacted = np.zeros(2)
    hist, ins, outs, reaction_hist = (
        [a.copy()],
        [incoming.copy()],
        [outgoing.copy()],
        [reacted.copy()],
    )
    steps = 0
    for k in range(1, len(times)):
        count = math.ceil((times[k] - times[k - 1]) / dt_max)
        dt = (times[k] - times[k - 1]) / count
        fg, fs = dt * vg / dx, dt * vs / dx
        exchange = -math.expm1(-c.heat_exchange_w_m3_k * (1 / cg + 1 / cs) * dt)
        for _ in range(count):
            # Upwind boundaries are the actual donor values at this timestep.
            incoming[gas_cols] += dt * vg * c.area_m2 * feed[gas_cols]
            outgoing[gas_cols] += dt * vg * c.area_m2 * a[-1, gas_cols]
            incoming[solid_cols] += dt * vs * c.area_m2 * feed[solid_cols]
            outgoing[solid_cols] += dt * vs * c.area_m2 * a[0, solid_cols]
            g, s = a[:, gas_cols].copy(), a[:, solid_cols].copy()
            a[:, gas_cols] = (1 - fg) * g + fg * np.vstack([feed[gas_cols], g[:-1]])
            a[:, solid_cols] = (1 - fs) * s + fs * np.vstack([s[1:], feed[solid_cols]])
            # Local first-order effective kinetics; not equilibrium chemistry.
            ts = a[:, 8] / cs
            oxygen = a[:, 6] / (c.inlet_oxygen_per_fe * a[:, 5])
            t_factor = 1 / R * (1 / c.kinetic_reference_k - 1 / ts)
            h = (
                c.rate_h2_s
                * np.exp(c.activation_h2_j_mol * t_factor)
                * oxygen
                / (1 + c.product_inhibition * a[:, 1] / c.gas_inventory_mol_m3)
            )
            co = (
                c.rate_co_s
                * np.exp(c.activation_co_j_mol * t_factor)
                * oxygen
                / (1 + c.product_inhibition * a[:, 3] / c.gas_inventory_mol_m3)
            )
            extent_h = a[:, 0] * (-np.expm1(-h * dt))
            extent_co = a[:, 2] * (-np.expm1(-co * dt))
            total = extent_h + extent_co
            factor = np.ones_like(total)
            np.divide(a[:, 6], total, out=factor, where=total > a[:, 6])
            extent_h *= factor
            extent_co *= factor
            a[:, 0] -= extent_h
            a[:, 1] += extent_h
            a[:, 2] -= extent_co
            a[:, 3] += extent_co
            a[:, 6] -= extent_h + extent_co
            a[:, 8] -= c.enthalpy_h2_j_mol_o * extent_h + c.enthalpy_co_j_mol_o * extent_co
            reacted += vol * np.array([extent_h.sum(), extent_co.sum()])
            heat = (a[:, 7] / cg - a[:, 8] / cs) * exchange / (1 / cg + 1 / cs)
            a[:, 7] -= heat
            a[:, 8] += heat
            if (
                not np.isfinite(a).all()
                or np.min(a[:, :7]) < -1e-10
                or not (250.0 <= (a[:, 7] / cg).min() <= (a[:, 7] / cg).max() <= 1800.0)
                or not (250.0 <= (a[:, 8] / cs).min() <= (a[:, 8] / cs).max() <= 1800.0)
            ):
                raise RuntimeError("state outside declared research domain; no clipping/fallback")
            steps += 1
        hist.append(a.copy())
        ins.append(incoming.copy())
        outs.append(outgoing.copy())
        reaction_hist.append(reacted.copy())
    states, inlets, outlets = np.array(hist), np.array(ins), np.array(outs)
    inventory = states.sum(axis=1) * vol @ matrix.T
    flux_in, flux_out = inlets @ matrix.T, outlets @ matrix.T
    residual = inventory - initial - flux_in + flux_out
    scale = np.maximum(1.0, np.abs(initial) + np.abs(flux_in) + np.abs(flux_out))
    rel = residual / scale
    if np.abs(rel).max() > 1e-9:
        raise RuntimeError("elemental/energy closure failed; no result admitted")
    return ShaftResult(
        c,
        edges,
        times,
        states,
        inlets,
        outlets,
        np.array(reaction_hist),
        inventory,
        residual,
        rel,
        steps,
    )
