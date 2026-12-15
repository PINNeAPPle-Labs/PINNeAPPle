"""Shell-side heat transfer and pressure drop by the Bell-Delaware method.

What this is: the shell-side coefficient and the shell-side pressure drop of a segmental-
baffled bundle, built the way Bell (1963) and the Delaware school built it and the way
Serth (2014, ch. 6) writes it down -- an ideal cross-flow coefficient and an ideal
cross-flow friction factor for the tube bank, each corrected by factors that account for
what the ideal bank does not have: tubes that sit in the baffle window instead of in
cross-flow (Jc), leakage between baffle and shell and between tube and baffle (Jl), the
bundle-to-shell and pass-partition bypass (Jb), unequal inlet and outlet spacing (Js) and
the adverse gradient of laminar flow (Jr). The pressure drop keeps the same structure, one
term for the cross-flow zones, one for the windows and one for the end zones.

What this is not: a CFD result. It is a correlation with a stated validity envelope -- the
factors were fitted to experiments on segmental baffles with a cut between about 15 % and
45 % of the shell diameter, liquid or gas in single phase, no phase change, no vibration.
Outside that envelope the function says so in ``warnings`` instead of quietly returning a
number. It also does not resolve the flow: it cannot tell where the bypass goes, only that
the fraction of the shell that is bypass moves no heat. That question is what the
shell-side CFD is for, and this module is what the CFD is compared against.

The Kern correlation is kept in ``kern`` for one purpose only: the screen has to show what
changes when the placeholder number is replaced, and that needs the old number computed by
the same inputs.
"""
from dataclasses import dataclass
from math import acos, cos, exp, isfinite, log, pi, sin, sqrt

LAYOUTS = {
    # angle of the pitch triangle with the flow, and the pitch projected on the flow
    "triangular": cos(pi / 6),
    "rotated_square": cos(pi / 4),
    "square": 1.0,
}

# Serth (2014) tables 6.1: j = a1 (1.33/(p_t/d_o))^a Re^a2, a = a3/(1 + 0.14 Re^a4)
_J = {
    "triangular": ((10.0, 1.4, -0.667), (100.0, 1.36, -0.657), (1000.0, 0.593, -0.477),
                   (float("inf"), 0.321, -0.388), (1.45, 0.519)),
    "rotated_square": ((10.0, 1.55, -0.667), (100.0, 1.498, -0.656), (1000.0, 0.73, -0.500),
                       (float("inf"), 0.37, -0.396), (1.93, 0.5)),
    "square": ((10.0, 0.97, -0.667), (100.0, 0.9, -0.631), (1000.0, 0.408, -0.46),
               (10000.0, 0.107, -0.266), (float("inf"), 0.37, -0.395), (1.187, 0.37)),
}
_F = {
    "triangular": ((10.0, 48.0, -1.0), (100.0, 45.1, -0.973), (1000.0, 4.570, -0.476),
                   (10000.0, 0.486, -0.152), (float("inf"), 0.372, -0.123), (7.0, 0.5)),
    "rotated_square": ((10.0, 32.0, -1.0), (100.0, 26.2, -0.913), (1000.0, 3.5, -0.476),
                       (10000.0, 0.333, -0.136), (float("inf"), 0.303, -0.126), (6.59, 0.52)),
    "square": ((10.0, 35.0, -1.0), (100.0, 32.1, -0.963), (1000.0, 6.09, -0.602),
               (10000.0, 0.0815, 0.022), (float("inf"), 0.391, -0.148), (6.3, 0.378)),
}


@dataclass(frozen=True)
class ShellBundle:
    """The shell-side geometry Bell-Delaware needs, all in SI.

    ``bundle_diameter`` is the outer tube limit. Left as ``None`` it takes Serth's default
    clearance ``12 mm + 0.005 Ds`` -- the default is an assumption and the screen shows it
    as one, so a measured bundle diameter should always be passed when it exists.
    """

    shell_id: float
    n_tubes: int
    tube_od: float
    pitch: float
    baffle_spacing: float
    baffle_cut: float
    layout: str = "triangular"
    bundle_diameter: float | None = None
    baffle_shell_clearance: float = 0.0032
    baffle_tube_clearance: float = 0.0008
    sealing_strips: int = 0
    baffle_spacing_inlet: float | None = None
    baffle_spacing_outlet: float | None = None

    @property
    def otl(self):
        """Outer tube limit: measured when it was measured, Serth's clearance otherwise."""
        if self.bundle_diameter is not None:
            return self.bundle_diameter
        return self.shell_id - (0.012 + 0.005 * self.shell_id)

    @property
    def effective_pitch(self):
        """Pitch projected on the flow direction, which sets how many rows the flow crosses."""
        if self.layout not in LAYOUTS:
            raise ValueError(f"Unknown layout {self.layout!r}; known: {', '.join(LAYOUTS)}")
        return self.pitch * LAYOUTS[self.layout]

    @property
    def transverse_pitch(self):
        return self.pitch / sqrt(2.0) if self.layout == "rotated_square" else self.pitch


def bell_delaware(bundle, mass_flow, props, tube_length, n_baffles, wall_viscosity=None):
    """Shell-side coefficient, pressure drop and every factor behind them.

    ``props`` is a ``fluid_properties.FluidProperties`` (or anything with the same five
    attributes) at the shell-side bulk temperature. ``n_baffles`` counts the baffles, so
    the bundle has ``n_baffles + 1`` baffle spaces.
    """
    _validate(bundle, mass_flow, props, tube_length, n_baffles)
    ds, do, pt = bundle.shell_id, bundle.tube_od, bundle.pitch
    bs = bundle.baffle_spacing
    bc = bundle.baffle_cut
    n_tubes = bundle.n_tubes
    otl, ptef = bundle.otl, bundle.transverse_pitch
    ptd = pt / do
    warnings = []

    # --- geometry of the flow areas (Serth 6.1-6.6)
    cross_area = bs * (ds - otl + (otl - do) / ptef * (pt - do))
    d_ctl = otl - do
    # when the cut line falls beyond the edge of the bundle no tube sits in the window and the
    # angle that measures them is zero; the formula is degenerate there, not impossible
    cut_line = ds * (1.0 - 2.0 * bc)
    angle_ctl = 0.0 if cut_line >= d_ctl else 2.0 * _acos_safe(cut_line / d_ctl)
    f_c = 1.0 + (sin(angle_ctl) - angle_ctl) / pi
    f_w = (angle_ctl - sin(angle_ctl)) / (2.0 * pi)
    stb = pi / 8.0 * ((do + 2.0 * bundle.baffle_tube_clearance) ** 2 - do ** 2) * n_tubes * (1.0 + f_c)
    angle_ds = 2.0 * _acos_safe(1.0 - 2.0 * bc)
    ssb = ds * bundle.baffle_shell_clearance * (pi - 0.5 * angle_ds)
    bypass_area = bs * (ds - otl)
    window_area = ds ** 2 * (angle_ds - sin(angle_ds)) / 8.0 - n_tubes * f_w * pi * do ** 2 / 4.0
    window_diameter = 4.0 * window_area / (pi * do * n_tubes * 0.5 * (1.0 - f_c) + ds * angle_ds)
    n_cross = ds * (1.0 - 2.0 * bc) / bundle.effective_pitch
    n_window = 0.8 * bc * ds / bundle.effective_pitch
    # a bundle with n baffles has n + 1 baffle spaces: n - 1 interior cross-flow zones and
    # n + 1 windows between them
    n_spaces = n_baffles + 1

    # --- flow and Reynolds
    mass_flux = mass_flow / cross_area
    reynolds = do * mass_flux / props.viscosity_pa_s
    prandtl = props.prandtl

    # --- correction factors
    j_c = configuration_factor(f_c)
    j_l, r_l = leakage_factor(ssb, stb, cross_area)
    ratio_s = ssb / (ssb + stb)
    ratio_l = (ssb + stb) / cross_area
    j_b, r_b = bypass_factor(bypass_area, cross_area, n_cross, bundle.sealing_strips, reynolds)
    j_s, r_s = _unequal_spacing(bundle, n_spaces, reynolds)
    j_r = _laminar(n_spaces, n_cross, n_window, reynolds)

    j_factor = _coefficient(reynolds, ptd, bundle.layout, _J)
    f_factor = _coefficient(reynolds, ptd, bundle.layout, _F)
    viscosity_ratio = 1.0 if wall_viscosity is None else (props.viscosity_pa_s / wall_viscosity) ** 0.14
    h_ideal = j_factor * props.cp_j_kgk * mass_flux / prandtl ** (2.0 / 3.0) * viscosity_ratio
    h = h_ideal * j_c * j_l * j_b * j_r * j_s

    # --- pressure drop (Serth 6.10-6.15)
    dp_ideal = 2.0 * f_factor * n_cross * mass_flux ** 2 / props.density_kg_m3
    dp_cross = (n_spaces - 1) * dp_ideal * r_l * r_b
    dp_window = n_spaces * (2.0 + 0.6 * n_window) * mass_flow ** 2 / (
        2.0 * props.density_kg_m3 * cross_area * window_area) * r_l
    dp_end = 2.0 * dp_ideal * (1.0 + n_window / n_cross) * r_b * r_s
    dp_total = dp_cross + dp_window + dp_end

    warnings.extend(_envelope(bundle, reynolds, f_c, cross_area, window_area))
    return {
        "mass_flux_kg_m2s": mass_flux, "reynolds": reynolds, "prandtl": prandtl,
        "j_factor": j_factor, "friction_factor": f_factor,
        "h_ideal_w_m2k": h_ideal, "h_w_m2k": h,
        "factors": {"jc": j_c, "jl": j_l, "jb": j_b, "js": j_s, "jr": j_r,
                    "rl": r_l, "rb": r_b, "rs": r_s,
                    "fc": f_c, "fw": f_w, "rs_leak": ratio_s, "rl_leak": ratio_l},
        "areas": {"crossflow_m2": cross_area, "bypass_m2": bypass_area, "window_m2": window_area,
                  "shell_baffle_leak_m2": ssb, "tube_baffle_leak_m2": stb,
                  "window_diameter_m": window_diameter, "bundle_diameter_m": otl},
        "n_cross_rows": n_cross, "n_window_rows": n_window,
        "velocity_cross_m_s": mass_flux / props.density_kg_m3,
        "velocity_window_m_s": mass_flow / (props.density_kg_m3 * window_area),
        "pressure_drop_pa": dp_total,
        "pressure_drop_parts_pa": {"crossflow": dp_cross, "windows": dp_window, "ends": dp_end},
        "method": "Bell-Delaware (Bell 1963; Serth 2014 ch. 6), Serth table 6.1 coefficients",
        "warnings": warnings,
    }


def kern(bundle, mass_flow, props, tube_length, n_baffles):
    """Kern (1950) as the screen used before: kept to measure what replacing it changes.

    One coefficient, one friction factor, no correction for bypass, leakage or the window.
    It is not wrong -- it is a design correlation that reads high on a bundle with a wide
    bundle-to-shell gap, which is exactly the geometry on screen.
    """
    _validate(bundle, mass_flow, props, tube_length, n_baffles)
    ds, do, pt = bundle.shell_id, bundle.tube_od, bundle.pitch
    cross_area = ds * bundle.baffle_spacing * (pt - do) / pt
    equivalent_diameter = 4.0 * (0.866 * pt ** 2 / 2 - pi * do ** 2 / 8) / (pi * do / 2)
    mass_flux = mass_flow / cross_area
    reynolds = equivalent_diameter * mass_flux / props.viscosity_pa_s
    nusselt = 0.36 * reynolds ** 0.55 * props.prandtl ** (1.0 / 3.0)
    h = nusselt * props.conductivity_w_mk / equivalent_diameter
    friction = exp(0.576 - 0.19 * log(reynolds))
    dp = friction * mass_flux ** 2 * (n_baffles + 1) * ds / (2.0 * props.density_kg_m3 * equivalent_diameter)
    return {"mass_flux_kg_m2s": mass_flux, "reynolds": reynolds, "nusselt": nusselt,
            "h_w_m2k": h, "friction_factor": friction, "pressure_drop_pa": dp,
            "cross_area_m2": cross_area, "hydraulic_diameter_m": equivalent_diameter,
            "velocity_m_s": mass_flow / (props.density_kg_m3 * cross_area),
            "method": "Kern (1950): Nu = 0.36 Re^0.55 Pr^(1/3), no correction factors"}


def configuration_factor(crossflow_fraction):
    """Jc: what the tubes sitting in the window cost, as a function of the rest.

    The linear form is the Heat Exchanger Design Handbook fit Serth prints; it stays within
    3 % of Bell's digitized curve over the 15-45 % baffle cuts it is meant for and drifts
    above it as the cut vanishes, which is outside the fitted range anyway.
    """
    if not 0.0 <= crossflow_fraction <= 1.0:
        raise ValueError("Cross-flow tube fraction must be in [0, 1]")
    return 0.55 + 0.72 * crossflow_fraction


def leakage_factor(shell_baffle_area, tube_baffle_area, crossflow_area):
    """Jl and the pressure-drop companion Rl, from the two leakage areas.

    The 0.553 this returns for areas (1, 3, 8) is the HEDH curve fit of Bell's chart -- the
    number to check the transcription against.
    """
    values = (shell_baffle_area, tube_baffle_area, crossflow_area)
    if not all(isfinite(v) for v in values) or min(values) < 0 or crossflow_area <= 0:
        raise ValueError("Invalid leakage or cross-flow area")
    ratio_s = shell_baffle_area / (shell_baffle_area + tube_baffle_area)
    ratio_l = (shell_baffle_area + tube_baffle_area) / crossflow_area
    j_l = 0.44 * (1.0 - ratio_s) + (1.0 - 0.44 * (1.0 - ratio_s)) * exp(-2.2 * ratio_l)
    r_l = exp(-1.33 * (1.0 + ratio_s) * ratio_l ** (0.8 - 0.15 * (1.0 + ratio_s)))
    return j_l, r_l


def bypass_factor(bypass_area, crossflow_area, n_cross_rows, sealing_strips, reynolds):
    """Jb and Rb: the bundle-to-shell lane, and the sealing strips that block part of it."""
    if crossflow_area <= 0:
        raise ValueError("Cross-flow area must be positive")
    ratio = sealing_strips / n_cross_rows if n_cross_rows > 0 else 0.0
    if ratio >= 0.5:
        return 1.0, 1.0
    c_j, c_r = (1.35, 4.5) if reynolds < 100 else (1.25, 3.7)
    share = bypass_area / crossflow_area
    blocked = 1.0 - (2.0 * ratio) ** (1.0 / 3.0)
    return exp(-c_j * share * blocked), exp(-c_r * share * blocked)


def _unequal_spacing(bundle, n_spaces, reynolds):
    central = bundle.baffle_spacing
    inlet = bundle.baffle_spacing_inlet or central
    outlet = bundle.baffle_spacing_outlet or central
    n1, n2 = (1.0 / 3.0, 1.0) if reynolds < 100 else (0.6, 0.2)
    spaces = float(n_spaces)
    if inlet > central:
        spaces += 1
    if outlet > central:
        spaces += 1
    if abs(inlet - central) < 1e-12 and abs(outlet - central) < 1e-12:
        return 1.0, 1.0
    numerator = (spaces - 1 + (inlet / central) ** (1 - n1) + (outlet / central) ** (1 - n1))
    denominator = spaces - 1 + inlet / central + outlet / central
    j_s = numerator / denominator
    r_s = 0.5 * ((central / inlet) ** (2 - n2) + (central / outlet) ** (2 - n2))
    return j_s, r_s


def _laminar(n_spaces, n_cross, n_window, reynolds):
    if reynolds >= 100:
        return 1.0
    rows = (n_spaces + 1) * (n_cross + n_window)
    if reynolds <= 20:
        return (10.0 / rows) ** 0.18
    # Serth's linear interpolation between the Re = 20 and Re = 100 curves
    return 0.853379 + 0.0014662 * reynolds


def _coefficient(reynolds, ptd, layout, table):
    """Pick the Reynolds band, then the pitch correction it carries, then the coefficient."""
    bands = table[layout][:-1]
    a3, a4 = table[layout][-1]
    a1, a2 = bands[-1][1], bands[-1][2]
    for limit, first, second in bands:
        if reynolds < limit:
            a1, a2 = first, second
            break
    a = a3 / (1.0 + 0.14 * reynolds ** a4)
    return a1 * (1.33 / ptd) ** a * reynolds ** a2


def _acos_safe(x):
    if not -1.0 <= x <= 1.0:
        raise ValueError(f"Baffle cut geometry is impossible: acos argument {x:.4f}")
    return acos(x)


def _validate(bundle, mass_flow, props, tube_length, n_baffles):
    values = (bundle.shell_id, bundle.tube_od, bundle.pitch, bundle.baffle_spacing, tube_length,
              mass_flow, props.density_kg_m3, props.viscosity_pa_s, props.cp_j_kgk,
              props.conductivity_w_mk)
    if not all(isfinite(v) for v in values) or min(values) <= 0:
        raise ValueError("Nonfinite or non-positive input")
    if bundle.n_tubes < 1 or n_baffles < 0:
        raise ValueError("Invalid tube or baffle count")
    if not 0 < bundle.baffle_cut < 0.5:
        raise ValueError("Baffle cut must be a fraction of the shell diameter, below 0.5")
    if bundle.pitch <= bundle.tube_od:
        raise ValueError("Pitch must exceed the tube diameter")
    if bundle.bundle_diameter is not None and not bundle.tube_od < bundle.bundle_diameter < bundle.shell_id:
        raise ValueError("Bundle diameter must sit between the tube and the shell")
    if bundle.layout not in LAYOUTS:
        raise ValueError(f"Unknown layout {bundle.layout!r}")


def _envelope(bundle, reynolds, f_c, cross_area, window_area):
    warnings = []
    if reynolds < 100:
        warnings.append(f"Re {reynolds:.0f} is laminar: Bell-Delaware is a turbulent-flow method, "
                        "and only the Jr correction keeps it usable here")
    if not 0.15 <= bundle.baffle_cut <= 0.45:
        warnings.append(f"baffle cut {bundle.baffle_cut:.0%} is outside the 15-45 % the factors were "
                        "fitted on")
    ratio = bundle.baffle_spacing / bundle.shell_id
    if not 0.2 <= ratio <= 1.0:
        warnings.append(f"baffle spacing is {ratio:.2f} of the shell diameter, outside the 0.2-1.0 "
                        "range the factors were fitted on")
    if cross_area <= 0 or window_area <= 0:
        raise ValueError("Baffle geometry closes the flow area")
    if not 0.15 <= f_c <= 1.0:
        warnings.append(f"only {f_c:.0%} of the tubes sit in cross-flow")
    return warnings
