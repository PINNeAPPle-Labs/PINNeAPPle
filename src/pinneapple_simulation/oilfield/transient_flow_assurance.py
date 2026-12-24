"""Civil oil/gas flow-assurance research: transient isothermal two-phase HEM.

Separate gas and liquid partial masses, common velocity and mechanically
equilibrated barotropic pressure. Conservative Rusanov FV in a constant
area pipe; variable incline and specified Darcy friction. Not resolved
slug flow, slips, thermodynamics, heat transfer or industrial qualification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.80665
LIMITATIONS = (
    "Civil constant-area isothermal homogeneous mechanical-equilibrium gas/liquid reference; "
    "no phase change, slip, separate momentum, resolved flow regimes, hydrate/wax, heat transfer, "
    "interfacial closure, calibrated friction, compressor/valve dynamics, industrial safety or qualification. "
    "Numerical reservoir ghosts impose pressure and inflowing composition with extrapolated velocity, "
    "not exact characteristic or facility boundary models. No thermal energy equation."
)


@dataclass(frozen=True)
class FlowAssuranceConfig:
    length_m: float = 320.0
    diameter_m: float = 0.18
    cells: int = 48
    duration_s: float = 48.0
    snapshots: int = 25
    reference_pressure_pa: float = 5.0e6
    gas_isothermal_speed_m_s: float = 350.0
    liquid_sound_speed_m_s: float = 1200.0
    liquid_reference_density_kg_m3: float = 820.0
    initial_gas_fraction: float = 0.35
    initial_velocity_m_s: float = 1.0
    inlet_head_pa: float = 35000.0
    inlet_pulse_pa: float = 25000.0
    gas_fraction_pulse: float = 0.12
    outlet_pulse_pa: float = 28000.0
    incline_sine: float = 0.018
    darcy_friction: float = 0.024
    cfl: float = 0.6
    max_step_s: float = 0.08
    min_pressure_pa: float = 2.0e5
    max_pressure_pa: float = 15.0e6

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("finite physical and numerical inputs required")
        if (
            type(self.cells) is not int
            or not 2 <= self.cells <= 1000
            or type(self.snapshots) is not int
            or self.snapshots < 2
        ):
            raise ValueError("invalid mesh or snapshot counts")
        positives = (
            "length_m",
            "diameter_m",
            "duration_s",
            "reference_pressure_pa",
            "gas_isothermal_speed_m_s",
            "liquid_sound_speed_m_s",
            "liquid_reference_density_kg_m3",
            "max_step_s",
            "min_pressure_pa",
            "max_pressure_pa",
        )
        if any(getattr(self, n) <= 0 for n in positives):
            raise ValueError("positive geometry, EOS and time inputs required")
        if (
            not 0 <= self.initial_gas_fraction <= 1
            or not 0 <= self.initial_gas_fraction + self.gas_fraction_pulse <= 1
        ):
            raise ValueError("gas volume fraction outside [0,1]")
        if not 0 < self.cfl <= 1 or abs(self.incline_sine) > 0.20 or self.darcy_friction < 0:
            raise ValueError("CFL, incline or friction outside scope")
        if not self.min_pressure_pa < self.reference_pressure_pa < self.max_pressure_pa:
            raise ValueError("reference pressure outside declared bounds")
        for p in (
            self.reference_pressure_pa + self.inlet_head_pa,
            self.reference_pressure_pa + self.inlet_head_pa + self.inlet_pulse_pa,
            self.reference_pressure_pa + self.outlet_pulse_pa,
        ):
            if not self.min_pressure_pa < p < self.max_pressure_pa:
                raise ValueError("boundary pressure outside declared domain")
        if (
            self.liquid_reference_density_kg_m3
            - self.reference_pressure_pa / self.liquid_sound_speed_m_s**2
            <= 0
        ):
            raise ValueError("liquid EOS intercept must be positive")

    @property
    def area_m2(self):
        return math.pi * self.diameter_m**2 / 4

    @property
    def dx_m(self):
        return self.length_m / self.cells


def phase_density(c, p):
    return p / c.gas_isothermal_speed_m_s**2, (
        c.liquid_reference_density_kg_m3
        + (p - c.reference_pressure_pa) / c.liquid_sound_speed_m_s**2
    )


def conserved(c, p, alpha, u):
    """Primitive mechanical-equilibrium state -> two partial masses and momentum."""
    p, alpha, u = np.broadcast_arrays(p, alpha, u)
    if np.any(p <= 0) or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("nonpositive pressure or invalid volume fraction")
    rg, rl = phase_density(c, p)
    gas = alpha * rg
    liquid = (1 - alpha) * rl
    return np.stack((gas, liquid, (gas + liquid) * u), axis=-1)


def primitive(c, U):
    """Stable analytic EOS inversion and mixture acoustic derivative at fixed mass fraction.

    Solve m_g/rho_g(p)+m_l/rho_l(p)=1, with rho_g=p/c_g² and
    rho_l=B+p/c_l². Positive quadratic root computed without cancellation.
    """
    U = np.asarray(U, dtype=float)
    mg, ml, mom = np.moveaxis(U, -1, 0)
    rho = mg + ml
    if not np.isfinite(U).all() or np.any(mg < 0) or np.any(ml < 0) or np.any(rho <= 0):
        raise RuntimeError("non-admissible partial masses; no clipping")
    A = 1 / c.liquid_sound_speed_m_s**2
    B = c.liquid_reference_density_kg_m3 - c.reference_pressure_pa * A
    C = B * mg * c.gas_isothermal_speed_m_s**2
    b = B - ml - A * mg * c.gas_isothermal_speed_m_s**2
    disc = np.sqrt(b * b + 4 * A * C)
    p = np.zeros_like(rho)
    pos = b >= 0
    # Pure liquid negative gauge below EOS intercept is inadmissible.
    den = disc + b
    np.divide(2 * C, den, out=p, where=pos & (den > 0))
    p = np.where(pos & (den <= 0), 0.0, p)
    p = np.where(~pos, (-b + disc) / (2 * A), p)
    if not np.isfinite(p).all() or np.any(p < c.min_pressure_pa) or np.any(p > c.max_pressure_pa):
        raise RuntimeError("barotropic pressure outside declared range")
    rg, rl = phase_density(c, p)
    volume_sum = mg / rg + ml / rl
    alpha = (mg / rg) / volume_sum
    u = mom / rho
    comp = mg / (rg**2 * c.gas_isothermal_speed_m_s**2) + ml / (rl**2 * c.liquid_sound_speed_m_s**2)
    sound = np.sqrt(1 / (rho * comp))
    if (
        np.any(np.abs(u) > 100.0)
        or not np.isfinite(sound).all()
        or np.any(alpha < -1e-12)
        or np.any(alpha > 1.0 + 1e-12)
        or not np.allclose(volume_sum, 1.0, rtol=1e-11, atol=1e-11)
    ):
        raise RuntimeError("mechanical-equilibrium closure or velocity failed")
    return p, alpha, u, sound


def incline(c):
    edges = np.linspace(0.0, c.length_m, c.cells + 1)
    # Equal-length up/down profile, exact overlap of the central breakpoint.
    left = np.maximum(0.0, np.minimum(edges[1:], c.length_m / 2) - edges[:-1])
    return c.incline_sine * (2 * left / np.diff(edges) - 1)


def pipe_coordinates(c):
    slope = incline(c)
    dx = c.dx_m
    stations = np.column_stack(
        (
            np.r_[0.0, np.cumsum(dx * np.sqrt(1 - slope * slope))],
            np.zeros(c.cells + 1),
            np.r_[0.0, np.cumsum(dx * slope)],
        )
    )
    return stations, 0.5 * (stations[:-1] + stations[1:])


def controls(c, t):
    f = t / c.duration_s
    inlet = (
        c.reference_pressure_pa + c.inlet_head_pa + (c.inlet_pulse_pa if 0.2 <= f < 0.5 else 0.0)
    )
    alpha = c.initial_gas_fraction + (c.gas_fraction_pulse if 0.25 <= f < 0.5 else 0.0)
    outlet = c.reference_pressure_pa + (c.outlet_pulse_pa if 0.55 <= f < 0.8 else 0.0)
    return inlet, alpha, outlet


def physical_flux(U, p, u):
    return U * u[..., None] + np.stack((p * 0.0, p * 0.0, p), axis=-1)


def numerical_flux(c, U, t):
    p, alpha, u, _ = primitive(c, U)
    pin, ain, pout = controls(c, t)
    # Reservoir pressure ghosts, outflow composition extrapolated, inflow
    # composition from the prescribed reservoir. Velocity extrapolated.
    left = conserved(c, pin, ain if u[0] >= 0 else alpha[0], u[0])
    right = conserved(c, pout, alpha[-1] if u[-1] >= 0 else c.initial_gas_fraction, u[-1])
    extended = np.vstack((left, U, right))
    pe, _, ue, ae = primitive(c, extended)
    wave = np.maximum(np.abs(ue[:-1]) + ae[:-1], np.abs(ue[1:]) + ae[1:])
    F = physical_flux(extended, pe, ue)
    flux = 0.5 * (F[:-1] + F[1:]) - 0.5 * wave[:, None] * (extended[1:] - extended[:-1])
    return flux, float(wave.max())


@dataclass(frozen=True)
class FlowAssuranceResult:
    config: FlowAssuranceConfig
    time_s: np.ndarray
    state: np.ndarray
    pressure_pa: np.ndarray
    gas_fraction: np.ndarray
    velocity_m_s: np.ndarray
    sound_m_s: np.ndarray
    step_time_s: np.ndarray
    step_boundary_flux: np.ndarray
    step_gravity_impulse_ns: np.ndarray
    step_friction_impulse_ns: np.ndarray
    step_friction_dissipation_j: np.ndarray
    cumulative_in: np.ndarray
    cumulative_out: np.ndarray
    cumulative_gravity_ns: np.ndarray
    cumulative_friction_ns: np.ndarray
    relative_residual: np.ndarray

    def diagnostics(self):
        return {
            "native_steps": len(self.step_time_s) - 1,
            "pressure_range_pa": [float(self.pressure_pa.min()), float(self.pressure_pa.max())],
            "gas_fraction_range": [float(self.gas_fraction.min()), float(self.gas_fraction.max())],
            "velocity_range_m_s": [float(self.velocity_m_s.min()), float(self.velocity_m_s.max())],
            "max_relative_gas_mass_closure": float(np.abs(self.relative_residual[:, 0]).max()),
            "max_relative_liquid_mass_closure": float(np.abs(self.relative_residual[:, 1]).max()),
            "max_relative_momentum_closure": float(np.abs(self.relative_residual[:, 2]).max()),
            "friction_split_kinetic_dissipation_j": float(self.step_friction_dissipation_j.sum()),
            "energy_note": "Isothermal barotropic; split friction kinetic loss only, no thermal or total energy balance.",
            "limitations": LIMITATIONS,
            "validated": False,
        }


def solve_flow_assurance(config: FlowAssuranceConfig | None = None):
    """First-order conservative Rusanov gas/liquid masses + momentum.

    Pressure and composition boundary events aligned with exact time
    breaks. Gravity impulse uses the post-flux density, friction is an
    exact frozen-density substep for quadratic velocity drag. All signed
    boundary mass/momentum fluxes and integrated source impulses are archived.
    """
    c = FlowAssuranceConfig() if config is None else config
    if not isinstance(c, FlowAssuranceConfig):
        raise TypeError("config must be FlowAssuranceConfig")
    V = c.area_m2 * c.dx_m
    slope = incline(c)
    U = np.repeat(
        conserved(c, c.reference_pressure_pa, c.initial_gas_fraction, c.initial_velocity_m_s)[
            None, :
        ],
        c.cells,
        axis=0,
    )
    initial = U.sum(axis=0) * V
    times = np.linspace(0, c.duration_s, c.snapshots)
    breaks = np.unique(
        np.round(np.r_[times, c.duration_s * np.array([0.2, 0.25, 0.5, 0.55, 0.8])], 12)
    )
    histories = [U.copy()]
    tt = [0.0]
    bf, gi, fi, ke = [], [], [], []
    ins, outs = [np.zeros(3)], [np.zeros(3)]
    gravity, friction = [0.0], [0.0]
    ci, co = np.zeros(3), np.zeros(3)
    cg, cf = 0.0, 0.0
    for start, end in zip(breaks[:-1], breaks[1:], strict=True):
        t = start
        while t < end - 1e-12:
            if len(tt) > 2_000_000:
                raise RuntimeError("native explicit work budget exhausted")
            # Events are constant inside aligned segments. Evaluate on the
            # open segment midpoint to avoid rounding across a discontinuity.
            F, wave = numerical_flux(c, U, 0.5 * (start + end))
            dt = min(end - t, c.max_step_s, c.cfl * c.dx_m / wave)
            if dt <= 1e-12:
                raise RuntimeError("unresolved explicit time step")
            update = U - dt / c.dx_m * (F[1:] - F[:-1])
            primitive(c, update)
            rho = update[:, :2].sum(axis=1)
            delta_g = -dt * rho * G * slope
            update[:, 2] += delta_g
            old_m = update[:, 2].copy()
            velocity = old_m / rho
            # Exact drag solve du/dt=-f/(2D)*u|u|.
            update[:, 2] = old_m / (
                1 + dt * c.darcy_friction * np.abs(velocity) / (2 * c.diameter_m)
            )
            delta_f = update[:, 2] - old_m
            diss = float(V * np.sum((old_m**2 - update[:, 2] ** 2) / (2 * rho)))
            primitive(c, update)
            U = update
            t += dt
            tt.append(t)
            bf.append(np.stack((F[0], F[-1])))
            gi.append(float(V * delta_g.sum()))
            fi.append(float(V * delta_f.sum()))
            ke.append(diss)
            ci += dt * c.area_m2 * F[0]
            co += dt * c.area_m2 * F[-1]
            cg += gi[-1]
            cf += fi[-1]
        if np.any(np.abs(times[1:] - end) < 1e-10):
            histories.append(U.copy())
            ins.append(ci.copy())
            outs.append(co.copy())
            gravity.append(cg)
            friction.append(cf)
    hist, ins, outs, gravity, friction = map(np.asarray, (histories, ins, outs, gravity, friction))
    if len(hist) != len(times):
        raise RuntimeError("native snapshot count mismatch")
    actual = hist.sum(axis=1) * V
    source = np.column_stack((times * 0.0, times * 0.0, gravity + friction))
    scale = np.maximum(1.0, np.abs(initial) + np.abs(ins) + np.abs(outs) + np.abs(source))
    relative = (actual - initial - ins + outs - source) / scale
    if np.abs(relative).max() > 1e-9:
        raise RuntimeError("native conservation failed")
    p, a, u, sound = primitive(c, hist)
    return FlowAssuranceResult(
        c,
        times,
        hist,
        p,
        a,
        u,
        sound,
        np.asarray(tt),
        np.asarray(bf),
        np.asarray(gi),
        np.asarray(fi),
        np.asarray(ke),
        ins,
        outs,
        gravity,
        friction,
        relative,
    )
