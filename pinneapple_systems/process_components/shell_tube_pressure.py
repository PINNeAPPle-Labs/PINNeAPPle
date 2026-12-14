"""Pressure and differential-expansion screening for a fixed-tubesheet shell-and-tube exchanger.

What this is: the five checks a mechanical engineer runs before the code calculation -- the
shell cylinder under internal pressure (ASME VIII-1 UG-27(c)(1)), the 2:1 ellipsoidal head
(UG-32(d)), the flat tubesheet in bending (UG-34(c)(2), the flat-plate form used for
tubesheets in screening), the tube wall under the tube-side pressure, and the axial stress a
fixed tubesheet puts into shell and tubes when the two run at different temperatures. Each
one returns a required thickness, the thickness the drawing has, the utilisation and the
clause it came from.

What this is not: a code calculation, and it must not be read as one. It has no external
pressure and no buckling (UG-28 needs the chart or a numerical buckling case), no openings or
nozzle reinforcement, no flange or gasket design, no fatigue, no seismic and no support
loads. The allowable stress has to come from the material standard at the design temperature
and the joint efficiency from the weld and the examination performed -- neither is inferred
here. The differential expansion uses a two-spring idealisation: it ignores the flexibility
of the tubesheets, which is what TEMA RCB-7.2 exists to account for, so it is a screening
number and it errs on the side of the stiffer idealisation.

A result that passes means the idealised wall is not the reason to stop. It is not a
pressure report, and the screen that shows it says so.
"""
from dataclasses import dataclass
from math import isfinite, pi, sqrt

from .structural_screening import required_thickness

CLAUSES = {
    "shell": "ASME VIII-1 UG-27(c)(1)",
    "head": "ASME VIII-1 UG-32(d), 2:1 ellipsoidal",
    "tubesheet": "ASME VIII-1 UG-34(c)(2), flat plate, C = 0.33",
    "tube": "ASME VIII-1 UG-27(c)(1), tube wall",
    "expansion": "two-spring compatibility; TEMA RCB-7.2 flexibility not included",
}

SECONDARY_FACTOR = 3.0  # ASME VIII-2 elastic categorisation: primary + secondary <= 3 S


@dataclass(frozen=True)
class PressureDesign:
    """The pressures and allowables the checks need. All stresses in Pa, lengths in m."""

    shell_pressure_pa: float
    tube_pressure_pa: float
    allowable_stress_pa: float
    design_temperature_c: float
    joint_efficiency: float = 1.0
    corrosion_allowance_m: float = 0.0
    # the tube wall is not given the shell's corrosion allowance: tubes are replaced, not thickened, and TEMA
    # specifies them by gauge. Applying 3 mm to a 1.65 mm wall would fail a tube that carries 2.9 MPa of hoop stress.
    tube_corrosion_allowance_m: float = 0.0
    head_wall_m: float | None = None
    tubesheet_thickness_m: float | None = None
    tubesheet_diameter_m: float | None = None


@dataclass(frozen=True)
class ExpansionInput:
    """What the differential-expansion check needs beyond the geometry."""

    shell_temperature_c: float
    tube_temperature_c: float
    reference_c: float
    shell_expansion_per_k: float
    tube_expansion_per_k: float
    shell_modulus_pa: float
    tube_modulus_pa: float
    tubesheet_fixed: bool = True


def shell_and_tube_qualification(shell_id, shell_wall, tube_od, tube_wall, n_tubes, tube_length,
                                 design, expansion=None, shell_od=None):
    """Every screening check of a fixed-tubesheet exchanger, with its clause and utilisation.

    ``shell_id`` and ``shell_wall`` describe the shell the drawing has; ``shell_od`` defaults
    to ``shell_id + 2 shell_wall``. The head and tubesheet thicknesses are optional: when they
    are ``None`` the check reports what the code asks for and leaves the utilisation open,
    which is the honest answer for a drawing that cannot be asked.
    """
    _validate(shell_id, shell_wall, tube_od, tube_wall, n_tubes, tube_length, design)
    shell_od = shell_od if shell_od is not None else shell_id + 2.0 * shell_wall
    tube_id = tube_od - 2.0 * tube_wall
    if tube_id <= 0:
        raise ValueError("Tube wall leaves no bore")

    components = {}

    shell_required = required_thickness(
        design.shell_pressure_pa, shell_id / 2.0, design.allowable_stress_pa,
        design.joint_efficiency, design.corrosion_allowance_m)
    components["shell"] = _component(shell_required, shell_wall, "shell",
                                     note="cylinder under internal pressure, longitudinal joint")

    head_diameter = shell_id
    head_required = (design.shell_pressure_pa * head_diameter
                     / (2.0 * design.allowable_stress_pa * design.joint_efficiency
                        - 0.2 * design.shell_pressure_pa)
                     + design.corrosion_allowance_m)
    components["head"] = _component(head_required, design.head_wall_m, "head",
                                    note="2:1 ellipsoidal, pressure on the concave side")

    tubesheet_diameter = design.tubesheet_diameter_m if design.tubesheet_diameter_m else shell_od
    tubesheet_required = (0.33 ** 0.5 * tubesheet_diameter
                          * sqrt(design.shell_pressure_pa
                                 / (design.allowable_stress_pa * design.joint_efficiency))
                          + design.corrosion_allowance_m)
    components["tubesheet"] = _component(tubesheet_required, design.tubesheet_thickness_m, "tubesheet",
                                         note="flat circular plate, edge simply supported and restrained")

    tube_required = required_thickness(
        design.tube_pressure_pa, tube_id / 2.0, design.allowable_stress_pa,
        design.joint_efficiency, design.tube_corrosion_allowance_m)
    components["tube"] = _component(tube_required, tube_wall, "tube",
                                    note="tube wall, tube-side pressure, no corrosion allowance by default: a tube "
                                         "is replaced, not thickened")

    expansion_check = None
    if expansion is not None:
        expansion_check = differential_expansion(
            shell_id, shell_wall, tube_od, tube_wall, n_tubes, tube_length, design, expansion)
        components["expansion"] = expansion_check

    utilisation = [c["utilisation"] for c in components.values() if c["utilisation"] is not None]
    return {
        "components": components,
        "clauses": CLAUSES,
        "checks": {
            "all_thicknesses_above_required": all(
                c["utilisation"] is None or c["utilisation"] <= 1.0 for c in components.values()),
            "max_utilisation": max(utilisation) if utilisation else None,
            "primary_plus_secondary_ok": (None if expansion_check is None
                                          else expansion_check["checks"]["within_3s"]),
        },
        "design": {"shell_pressure_pa": design.shell_pressure_pa,
                   "tube_pressure_pa": design.tube_pressure_pa,
                   "allowable_stress_pa": design.allowable_stress_pa,
                   "joint_efficiency": design.joint_efficiency,
                   "corrosion_allowance_m": design.corrosion_allowance_m,
                   "tube_corrosion_allowance_m": design.tube_corrosion_allowance_m,
                   "design_temperature_c": design.design_temperature_c},
        "qualification": "not_qualified: screening only, no code calculation, signature required",
        "not_modelled": ["external pressure and buckling (UG-28)", "openings and nozzle reinforcement",
                         "flange and gasket design", "fatigue", "seismic and support loads",
                         "tubesheet flexibility (TEMA RCB-7.2)"],
    }


def differential_expansion(shell_id, shell_wall, tube_od, tube_wall, n_tubes, tube_length, design,
                           expansion):
    """Axial stress a fixed tubesheet puts into the shell and the tubes.

    The shell and the bundle want to grow by different amounts; the tubesheet does not let
    them, so they push against each other. Two springs in parallel: the force that makes the
    two displacements equal, divided by each metal area. Pressure adds its own axial primary
    stress on top, so the two are reported apart and summed only in the primary-plus-secondary
    check.
    """
    if not expansion.tubesheet_fixed:
        raise ValueError("Free tubesheets do not develop this stress; the check does not apply")
    shell_mean_diameter = shell_id + shell_wall
    shell_area = pi * shell_mean_diameter * shell_wall
    tube_area = n_tubes * pi / 4.0 * (tube_od ** 2 - (tube_od - 2.0 * tube_wall) ** 2)
    if shell_area <= 0 or tube_area <= 0:
        raise ValueError("Zero metal area")

    free_shell = expansion.shell_expansion_per_k * tube_length * (
        expansion.shell_temperature_c - expansion.reference_c)
    free_tube = expansion.tube_expansion_per_k * tube_length * (
        expansion.tube_temperature_c - expansion.reference_c)
    mismatch = free_shell - free_tube

    compliance = tube_length / (shell_area * expansion.shell_modulus_pa) \
        + tube_length / (tube_area * expansion.tube_modulus_pa)
    force = mismatch / compliance
    # whichever stream is hotter wants to be longer. The tubesheet makes both reach the same
    # length, so the longer one ends up in compression and the shorter one in tension.
    thermal_shell = -force / shell_area
    thermal_tube = force / tube_area

    # primary axial membrane from pressure, thin-wall forms
    primary_shell = design.shell_pressure_pa * shell_id / (4.0 * shell_wall)
    tube_id = tube_od - 2.0 * tube_wall
    primary_tube = design.tube_pressure_pa * tube_id / (4.0 * tube_wall)

    # `required_thickness` already refused a wall that is not thin; the same limit applies here
    if shell_wall >= shell_id / 2.0:
        raise ValueError("Shell wall is not thin: the membrane stress form does not apply")

    shell_total = primary_shell + abs(thermal_shell)
    tube_total = primary_tube + abs(thermal_tube)
    allowable = design.allowable_stress_pa
    return {
        "free_expansion_m": {"shell": free_shell, "tubes": free_tube, "mismatch": mismatch},
        "force_n": force,
        "stress_pa": {"shell_thermal": thermal_shell, "tube_thermal": thermal_tube,
                      "shell_primary": primary_shell, "tube_primary": primary_tube},
        "primary_plus_secondary_pa": {"shell": shell_total, "tube": tube_total},
        "limit_pa": SECONDARY_FACTOR * allowable,
        "utilisation": max(shell_total, tube_total) / (SECONDARY_FACTOR * allowable),
        "clause": CLAUSES["expansion"],
        "checks": {
            "within_3s": bool(shell_total <= SECONDARY_FACTOR * allowable
                              and tube_total <= SECONDARY_FACTOR * allowable),
            "shell_into_compression": bool(thermal_shell < 0),
        },
        "note": "the mismatch is taken up by the tubesheet in the real exchanger; TEMA RCB-7.2 "
                "would reduce this by the tubesheet flexibility, so this number is an upper bound",
    }


def _component(required, actual, name, note):
    if required is None or not isfinite(required):
        raise ValueError(f"Required thickness for {name} is not finite")
    if actual is not None and (not isfinite(actual) or actual <= 0):
        raise ValueError(f"Actual thickness for {name} is not positive")
    return {
        "required_m": required,
        "actual_m": actual,
        "utilisation": None if actual is None else required / actual,
        "clause": CLAUSES[name],
        "note": note,
    }


def _validate(shell_id, shell_wall, tube_od, tube_wall, n_tubes, tube_length, design):
    values = (shell_id, shell_wall, tube_od, tube_wall, tube_length, design.shell_pressure_pa,
              design.tube_pressure_pa, design.allowable_stress_pa)
    if not all(isfinite(v) for v in values):
        raise ValueError("Nonfinite input")
    if min(shell_id, shell_wall, tube_od, tube_wall, tube_length) <= 0 or n_tubes < 1:
        raise ValueError("Non-positive geometry")
    if design.shell_pressure_pa <= 0 or design.tube_pressure_pa <= 0:
        raise ValueError("Design pressures must be positive")
    if design.allowable_stress_pa <= 0:
        raise ValueError("Allowable stress must be positive")
    if not 0 < design.joint_efficiency <= 1:
        raise ValueError("Joint efficiency must be in (0, 1]")
    if design.corrosion_allowance_m < 0:
        raise ValueError("Corrosion allowance cannot be negative")
