"""Steady rating of a shell-and-tube exchanger with local properties, cell by cell.

What this is: the exchanger cut into cells along the tubes, each cell with its own
temperature, its own fluid properties, its own tube-side coefficient (Gnielinski, with the
Darcy factor from the same Colebrook fit the rest of the library uses) and its own
shell-side coefficient (Bell-Delaware). The two streams are solved as a two-point boundary
problem -- hot entering one end, cold entering the other -- so the outlet temperatures come
out of the energy balance instead of being assumed, and the property variation across the
exchanger is integrated rather than evaluated at a single mean temperature.

Why the cells: a stream that falls from 90 to 62 degC sees its viscosity rise by a third.
One coefficient at the average temperature is a number nobody can defend when the question
is whether the exchanger still makes the duty; forty cells with the properties evaluated
where they are is the same calculation the design codes describe, and it is the only way to
say where along the bundle the duty is produced.

What this is not: a two-phase model, a flow-regime model, or a substitute for the CFD. The
shell side is a correlation averaged over the baffle compartment: the cell model follows
the bulk temperature along the bundle, not the shell-side path through windows and bypass
lanes. Fouling is a constant resistance, not a growth model -- ``fouling`` module territory.
"""
from dataclasses import dataclass
from math import isfinite, log, pi

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from .fluid_properties import fluid_properties, mean_properties
from .shell_side_bell_delaware import ShellBundle, bell_delaware, kern
from .thermal_hydraulics import duct_hydraulics

SHELL_METHODS = ("bell-delaware", "kern")


@dataclass(frozen=True)
class Stream:
    """One side of the exchanger: what flows, how much, and how hot it arrives."""

    fluid: str
    inlet_c: float
    mass_flow: float
    fouling: float = 0.0


@dataclass(frozen=True)
class ShellTubeSpec:
    """The exchanger, all in SI. ``bundle_diameter`` is the outer tube limit when measured."""

    n_tubes: int
    tube_od: float
    tube_wall: float
    tube_length: float
    shell_od: float
    shell_wall: float
    pitch: float
    baffle_spacing: float
    baffle_cut: float
    n_baffles: int
    layout: str = "triangular"
    passes_tube: int = 1
    passes_shell: int = 1
    wall_k: float = 16.0
    bundle_diameter: float | None = None
    tube_roughness: float = 4.5e-5
    sealing_strips: int = 0
    pump_efficiency: float = 0.75

    @property
    def tube_id(self):
        return self.tube_od - 2.0 * self.tube_wall

    @property
    def shell_id(self):
        return self.shell_od - 2.0 * self.shell_wall

    @property
    def area_o(self):
        return self.n_tubes * pi * self.tube_od * self.tube_length

    @property
    def area_i(self):
        return self.n_tubes * pi * self.tube_id * self.tube_length

    @property
    def area_ratio_o_i(self):
        return self.tube_od / self.tube_id

    def bundle(self):
        return ShellBundle(
            shell_id=self.shell_id, n_tubes=self.n_tubes, tube_od=self.tube_od, pitch=self.pitch,
            baffle_spacing=self.baffle_spacing, baffle_cut=self.baffle_cut, layout=self.layout,
            bundle_diameter=self.bundle_diameter, sealing_strips=self.sealing_strips)


def rate(spec, hot, cold, cells=41, shell_method="bell-delaware", property_model="local",
         max_iter=120, tolerance=1e-9):
    """Rating of ``spec`` with ``hot`` and ``cold``. Returns the numbers and how they were made.

    ``shell_method`` and ``property_model`` exist so the same solver can reproduce the
    legacy constant-property Kern calculation the screen used to show: a delta between two
    methods is only meaningful when everything else is held still.
    """
    _validate(spec, hot, cold, cells, shell_method, property_model)
    length = spec.tube_length
    dx = length / cells
    per_pass = max(spec.n_tubes // max(spec.passes_tube, 1), 1)
    m_tube = hot.mass_flow / per_pass
    tube_area = pi * spec.tube_id ** 2 / 4.0

    t_hot = np.linspace(hot.inlet_c, hot.inlet_c - 1.0, cells)
    t_cold = np.linspace(cold.inlet_c + 1.0, cold.inlet_c, cells)
    f_correction = 1.0
    history = []

    for _ in range(max_iter):
        props_h = [_properties(hot.fluid, t_hot[i], property_model) for i in range(cells)]
        props_c = [_properties(cold.fluid, t_cold[i], property_model) for i in range(cells)]
        h_i = [_tube_coefficient(spec, m_tube, tube_area, p) for p in props_h]
        h_o = [_shell_coefficient(spec, cold, p, shell_method) for p in props_c]
        ua_cell = np.array([
            _ua_cell(spec, h_i[i], h_o[i], hot.fouling, cold.fouling, dx) for i in range(cells)])

        capacity_h = np.array([hot.mass_flow * p.cp_j_kgk for p in props_h])
        capacity_c = np.array([cold.mass_flow * p.cp_j_kgk for p in props_c])

        ua_effective = f_correction * ua_cell
        new_hot, new_cold = _solve_profile(capacity_h, capacity_c, ua_effective, hot.inlet_c, cold.inlet_c)

        # F comes from the terminal temperatures the solve just produced, and enters the
        # next sweep as a multiplier on the conductance; damped because the pair (F, duty)
        # is a fixed point and an undamped one rings for the first few sweeps.
        if spec.passes_tube > 1 or spec.passes_shell > 1:
            try:
                f_new = _f_correction(new_hot[0], new_hot[-1], new_cold[-1], new_cold[0], spec)
            except ValueError:
                f_new = f_correction
            f_correction = 0.5 * (f_correction + min(max(f_new, 0.5), 1.0))

        change = max(float(np.max(np.abs(new_hot - t_hot))), float(np.max(np.abs(new_cold - t_cold))))
        t_hot, t_cold = 0.5 * (new_hot + t_hot), 0.5 * (new_cold + t_cold)
        history.append(change)
        if change < tolerance:
            break
    else:
        raise ValueError(f"Rating did not converge in {max_iter} iterations (last change {change:.2e} K)")

    # final pass at the converged temperatures, so the returned coefficients match the profiles
    props_h = [_properties(hot.fluid, t_hot[i], property_model) for i in range(cells)]
    props_c = [_properties(cold.fluid, t_cold[i], property_model) for i in range(cells)]
    h_i = np.array([_tube_coefficient(spec, m_tube, tube_area, p) for p in props_h])
    shell = [_shell_state(spec, cold, p, shell_method) for p in props_c]
    h_o = np.array([s["h_w_m2k"] for s in shell])
    ua_cell = np.array([_ua_cell(spec, h_i[i], h_o[i], hot.fouling, cold.fouling, dx)
                        for i in range(cells)])
    ua_total = float(np.sum(ua_cell)) * f_correction

    q_hot = -_enthalpy_change(hot.fluid, t_hot, hot.inlet_c, hot.mass_flow, property_model)
    q_cold = _enthalpy_change(cold.fluid, t_cold[::-1], cold.inlet_c, cold.mass_flow, property_model)
    # the heat the cells transport, which is what the finite-volume solution conserves exactly;
    # the two stream enthalpies are the same number and the difference between them is the check
    q_transported = float(np.sum(f_correction * ua_cell * (t_hot - t_cold)))
    q = 0.5 * (q_hot + q_cold)
    lmtd = _lmtd(hot.inlet_c, t_hot[-1], cold.inlet_c, t_cold[0])
    area_o = spec.area_o
    u_mean = q / (area_o * f_correction * lmtd) if lmtd > 0 else float("nan")

    if spec.passes_tube > 1 or spec.passes_shell > 1:
        try:
            f_correction = _f_correction(t_hot[0], t_hot[-1], t_cold[-1], t_cold[0], spec)
        except ValueError as exc:
            raise ValueError("The converged terminal temperatures fall outside the range where the "
                             "F correction is defined; the arrangement cannot make this duty") from exc
        ua_total = float(np.sum(ua_cell)) * f_correction
        u_mean = q / (area_o * f_correction * lmtd) if lmtd > 0 else float("nan")

    tube_mean = _mean(hot.fluid, hot.inlet_c, float(t_hot[-1]), property_model)
    shell_mean = _mean(cold.fluid, float(t_cold[0]), cold.inlet_c, property_model)
    tube_pressure = _tube_pressure_drop(spec, m_tube, tube_area, tube_mean)
    shell_bundle = spec.bundle()
    shell_state = (bell_delaware(shell_bundle, cold.mass_flow, shell_mean, length, spec.n_baffles)
                   if shell_method == "bell-delaware"
                   else kern(shell_bundle, cold.mass_flow, shell_mean, length, spec.n_baffles))

    return {
        "duty_w": q,
        "hot_out_c": float(t_hot[-1]),
        "cold_out_c": float(t_cold[0]),
        "lmtd_k": lmtd,
        "f_correction": f_correction,
        "ntu": ua_total / min(hot.mass_flow * tube_mean.cp_j_kgk,
                              cold.mass_flow * shell_mean.cp_j_kgk),
        "effectiveness": q / (min(hot.mass_flow * tube_mean.cp_j_kgk,
                                  cold.mass_flow * shell_mean.cp_j_kgk)
                              * (hot.inlet_c - cold.inlet_c)),
        "ua_w_k": ua_total,
        "u_w_m2k": u_mean,
        "tube_side": {
            "per_pass_tubes": per_pass, "mass_flow_per_tube_kg_s": m_tube,
            "h_mean_w_m2k": float(np.mean(h_i)), "h_in_w_m2k": float(h_i[0]), "h_out_w_m2k": float(h_i[-1]),
            **tube_pressure,
        },
        "shell_side": {"h_mean_w_m2k": float(np.mean(h_o)), **shell_state},
        "properties": {"hot_mean": tube_mean.as_dict(), "cold_mean": shell_mean.as_dict()},
        "profile": {
            "x_m": [(i + 0.5) * dx for i in range(cells)],
            "hot_c": [float(v) for v in t_hot], "cold_c": [float(v) for v in t_cold],
            "h_tube_w_m2k": [float(v) for v in h_i], "h_shell_w_m2k": [float(v) for v in h_o],
            "ua_local_w_k": [float(v) for v in ua_cell],
            "q_local_w": [float(v) for v in ua_cell * (t_hot - t_cold)],
        },
        "solver": {"cells": cells, "iterations": len(history), "last_change_k": history[-1],
                   "shell_method": shell_method, "property_model": property_model},
        "checks": {
            "energy_balance_rel": abs(q_hot - q_cold) / max(abs(q), 1e-12),
            "transported_vs_enthalpy_rel": abs(q_transported - q) / max(abs(q), 1e-12),
            # Q = U A F dT_lm is a lumped identity: with a conductance that varies from cell to
            # cell it closes to a few parts in a thousand, not to machine precision
            "ua_lmtd_closure_rel": abs(ua_total * lmtd - q) / max(abs(q), 1e-12),
            "lmtd_positive": bool(lmtd > 0),
            "ua_above_zero": bool(ua_total > 0),
            "converged": history[-1] < tolerance,
        },
    }


def _mean(fluid, inlet_c, outlet_c, property_model):
    """Side-averaged properties, held at the fixed temperature when the model says so."""
    if property_model == "fixed":
        return fluid_properties(fluid, 60.0)
    return mean_properties(fluid, inlet_c, outlet_c)


def _properties(fluid, temperature_c, property_model):
    if property_model == "local":
        return fluid_properties(fluid, temperature_c)
    if property_model == "fixed":
        return fluid_properties(fluid, 60.0)
    raise ValueError(f"Unknown property model {property_model!r}")


def _tube_coefficient(spec, m_tube, tube_area, props):
    hyd = duct_hydraulics(m_tube, props.density_kg_m3, props.viscosity_pa_s, tube_area,
                          spec.tube_id, spec.tube_length, roughness=spec.tube_roughness)
    nu = _gnielinski(hyd["reynolds"], props.prandtl, hyd["darcy_factor"])
    return nu * props.conductivity_w_mk / spec.tube_id


def _gnielinski(reynolds, prandtl, darcy):
    """Gnielinski, the same correlation the rest of the library uses for a circular tube."""
    if reynolds < 2300:
        return 3.66
    if not 4000 <= reynolds <= 5e6:
        raise ValueError(f"Tube-side Re {reynolds:.0f} is in the transition region (2300-4000) or beyond "
                         "the correlation: the rating refuses rather than extrapolate")
    f = darcy / 8.0
    return f * (reynolds - 1000.0) * prandtl / (1.0 + 12.7 * f ** 0.5 * (prandtl ** (2 / 3) - 1.0))


def _shell_coefficient(spec, stream, props, shell_method):
    return _shell_state(spec, stream, props, shell_method)["h_w_m2k"]


def _shell_state(spec, stream, props, shell_method):
    if shell_method == "bell-delaware":
        return bell_delaware(spec.bundle(), stream.mass_flow, props, spec.tube_length, spec.n_baffles)
    if shell_method == "kern":
        return kern(spec.bundle(), stream.mass_flow, props, spec.tube_length, spec.n_baffles)
    raise ValueError(f"Unknown shell method {shell_method!r}; known: {', '.join(SHELL_METHODS)}")


def _ua_cell(spec, h_in, h_out, fouling_in, fouling_out, dx):
    """Conductance of one cell: every resistance counted on the area it acts on."""
    r_i = spec.tube_id / 2.0
    r_o = spec.tube_od / 2.0
    area_i = spec.n_tubes * 2.0 * pi * r_i * dx
    area_o = spec.n_tubes * 2.0 * pi * r_o * dx
    wall = log(r_o / r_i) / (2.0 * pi * spec.wall_k * dx * spec.n_tubes)
    resistance = ((1.0 / h_in + fouling_in) / area_i + wall + (1.0 / h_out + fouling_out) / area_o)
    return 1.0 / resistance


def _solve_profile(capacity_h, capacity_c, ua, hot_in, cold_in):
    """Upwind finite-volume solution of the two-point boundary problem.

    Hot runs with increasing index, cold against it. Same discretization as
    ``exchanger_reference.counterflow_fv`` -- the independent solver this module is checked
    against -- with a conductance that varies from cell to cell.
    """
    n = len(ua)
    a = lil_matrix((2 * n, 2 * n))
    b = np.zeros(2 * n)
    for i in range(n):
        a[i, i] = capacity_h[i] + ua[i]
        a[i, n + i] = -ua[i]
        a[n + i, n + i] = capacity_c[i] + ua[i]
        a[n + i, i] = -ua[i]
        if i:
            a[i, i - 1] = -capacity_h[i]
        else:
            b[i] = capacity_h[i] * hot_in
        if i < n - 1:
            a[n + i, n + i + 1] = -capacity_c[i]
        else:
            b[n + i] = capacity_c[i] * cold_in
    solution = spsolve(a.tocsr(), b)
    return solution[:n], solution[n:]


def _f_correction(hot_in, hot_out, cold_in, cold_out, spec):
    if spec.passes_shell == 1 and spec.passes_tube == 1:
        return 1.0
    p = (cold_out - cold_in) / (hot_in - cold_in)
    r = (hot_in - hot_out) / (cold_out - cold_in)
    return _bowman(p, r)


def _bowman(p, r):
    """F for one shell pass and an even number of tube passes (Bowman/Mueller/Neagle)."""
    if not 0 < p < 1 or r <= 0 or p * r >= 1:
        raise ValueError(f"P and R out of range for F: P={p:.4f}, R={r:.4f}")
    if abs(r - 1.0) < 1e-9:
        root = 2.0 ** 0.5
        return root * p / ((1 - p) * log((2 - p * (2 - root)) / (2 - p * (2 + root))))
    root = (r * r + 1.0) ** 0.5
    num = root * log((1 - p) / (1 - p * r))
    den = (r - 1.0) * log((2 - p * (r + 1 - root)) / (2 - p * (r + 1 + root)))
    return num / den


def _enthalpy_change(fluid, flow_order, inlet_c, mass_flow, property_model):
    """Enthalpy the stream gains, cp integrated along its own flow direction.

    ``flow_order`` runs from the cell next to the stream's inlet to its outlet, which for the
    cold stream is against the cell index. The first step is taken from the boundary
    temperature, not from the first cell, because that is the advective flux the finite-volume
    solution imposes -- with the same upwind specific heat on both sides the two stream
    enthalpies then cancel exactly, which is what makes the energy balance a check instead of
    a coincidence.
    """
    total = 0.0
    previous = inlet_c
    for temperature in flow_order:
        cp_cell = _properties(fluid, temperature, property_model).cp_j_kgk
        total += cp_cell * (temperature - previous)
        previous = temperature
    return mass_flow * total


def _lmtd(hot_in, hot_out, cold_in, cold_out):
    d1, d2 = hot_in - cold_out, hot_out - cold_in
    if d1 <= 0 or d2 <= 0:
        return float("nan")
    if abs(d1 - d2) < 1e-12:
        return d1
    return (d1 - d2) / log(d1 / d2)


def _tube_pressure_drop(spec, m_tube, tube_area, props):
    minor_k = 1.5 * (spec.passes_tube > 1) + 0.5 + 1.0
    hyd = duct_hydraulics(m_tube, props.density_kg_m3, props.viscosity_pa_s, tube_area,
                          spec.tube_id, spec.tube_length, roughness=spec.tube_roughness,
                          minor_k=minor_k, pump_efficiency=spec.pump_efficiency)
    dp = hyd["pressure_drop_pa"] * spec.passes_tube
    return {"velocity_m_s": hyd["velocity_m_s"], "reynolds": hyd["reynolds"], "regime": hyd["regime"],
            "darcy_factor": hyd["darcy_factor"], "pressure_drop_pa": dp,
            "pump_power_w": dp * spec.n_tubes * m_tube / props.density_kg_m3 / spec.pump_efficiency}


def _validate(spec, hot, cold, cells, shell_method, property_model):
    values = (spec.tube_od, spec.tube_wall, spec.tube_length, spec.shell_od, spec.shell_wall,
              spec.pitch, spec.baffle_spacing, spec.wall_k, hot.mass_flow, cold.mass_flow,
              hot.inlet_c + 273.15, cold.inlet_c + 273.15)
    if not all(isfinite(v) for v in values) or min(values) <= 0:
        raise ValueError("Nonfinite or non-positive input")
    if not isinstance(cells, int) or not 3 <= cells <= 4001:
        raise ValueError("Cell count must be an integer between 3 and 4001")
    if spec.tube_wall <= 0 or spec.tube_id <= 0:
        raise ValueError("Tube wall leaves no bore")
    if spec.shell_id <= spec.tube_od:
        raise ValueError("Shell must be wider than a tube")
    if hot.inlet_c <= cold.inlet_c:
        raise ValueError("The hot inlet must be hotter than the cold inlet")
    if shell_method not in SHELL_METHODS:
        raise ValueError(f"Unknown shell method {shell_method!r}")
    if property_model not in ("local", "fixed"):
        raise ValueError(f"Unknown property model {property_model!r}")
    if hot.fouling < 0 or cold.fouling < 0:
        raise ValueError("Fouling resistance cannot be negative")
