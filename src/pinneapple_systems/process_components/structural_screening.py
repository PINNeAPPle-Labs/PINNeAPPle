"""Pressure and thermal screening against design-code stress limits.

What this is: the two checks a mechanical engineer runs first on a tube or a shell — the
required wall thickness of a cylinder under internal pressure (ASME BPVC VIII Div. 1,
UG-27(c)(1)) and the elastic stress categorization of Div. 2 (primary membrane against the
allowable stress, primary plus secondary against three times it) — applied to the wall the
caller describes.

What this is not: a code calculation. It has no openings, nozzles, flanges, transitions,
fatigue, external-pressure chart or buckling assessment, no weld detail and no discontinuity
stress. The allowable stress has to come from the material standard at the design temperature
and the joint efficiency from the weld and the examination performed; neither is inferred
here. A result that passes means the idealized wall is not the reason to stop, not that the
component is safe.
"""
from math import isfinite

from .thick_wall import pressure_stress

STANDARD = "ASME BPVC VIII Div.1 UG-27(c)(1) with Div.2 elastic stress categorization"


def required_thickness(pressure_pa, inner_radius_m, allowable_stress_pa,
                       joint_efficiency=1.0, corrosion_allowance_m=0.0):
    """Wall thickness UG-27(c)(1) asks for, corrosion allowance included.

    The formula holds while the wall is thin (t < R/2); beyond that the code points to the
    thick-wall treatment and this raises instead of returning a number it cannot stand behind.
    """
    if not all(isfinite(v) for v in (pressure_pa, inner_radius_m, allowable_stress_pa,
                                     joint_efficiency, corrosion_allowance_m)):
        raise ValueError("Nonfinite input")
    if pressure_pa < 0 or inner_radius_m <= 0 or allowable_stress_pa <= 0:
        raise ValueError("Invalid pressure, radius or allowable stress")
    if not 0 < joint_efficiency <= 1 or corrosion_allowance_m < 0:
        raise ValueError("Invalid joint efficiency or corrosion allowance")
    if pressure_pa == 0:
        return corrosion_allowance_m
    denominator = allowable_stress_pa * joint_efficiency - 0.6 * pressure_pa
    if denominator <= 0:
        raise ValueError("Pressure exceeds what a thin shell of this alloy can carry")
    thickness = pressure_pa * inner_radius_m / denominator
    if thickness >= inner_radius_m / 2:
        raise ValueError("Wall is not thin (t >= R/2): UG-27 does not apply, use the thick-wall rules")
    return thickness + corrosion_allowance_m


def structural_screen(inner_radius_m, outer_radius_m, internal_pressure_pa, allowable_stress_pa,
                      external_pressure_pa=0.0, joint_efficiency=1.0, corrosion_allowance_m=0.0,
                      thermal_stress_pa=0.0, secondary_factor=3.0):
    """Thickness and stress-category screening of a cylindrical wall.

    ``thermal_stress_pa`` is the magnitude of a restrained thermal stress from a separate
    idealization (``thermal_expansion.axial_thermal_screen`` or the thermoelastic solve): it is
    a secondary stress and enters the primary-plus-secondary check only.
    """
    if not isfinite(outer_radius_m) or not isfinite(thermal_stress_pa) or not isfinite(external_pressure_pa):
        raise ValueError("Nonfinite input")
    if not 0 < inner_radius_m < outer_radius_m:
        raise ValueError("Diameters must be strictly increasing")
    if allowable_stress_pa <= 0 or thermal_stress_pa < 0 or external_pressure_pa < 0:
        raise ValueError("Invalid allowable stress, thermal stress or external pressure")
    if secondary_factor < 1:
        raise ValueError("Secondary stress factor must be at least one")

    provided = outer_radius_m - inner_radius_m
    net_pressure = max(0.0, internal_pressure_pa - external_pressure_pa)
    required = required_thickness(net_pressure, inner_radius_m, allowable_stress_pa,
                                  joint_efficiency, corrosion_allowance_m)
    thickness_utilization = required / provided

    # Lame, for the peak the thin-wall formula hides: the mean-diameter hoop stress is what the
    # code limits, the peak is what wakes an engineer up.
    lame = pressure_stress(inner_radius_m, outer_radius_m, internal_pressure_pa, external_pressure_pa)
    mid_surface_radius = inner_radius_m + provided / 2
    primary_membrane = net_pressure * mid_surface_radius / provided
    primary_plus_secondary = primary_membrane + thermal_stress_pa

    checks = {
        "thin_wall_domain": required - corrosion_allowance_m < inner_radius_m / 2,
        "thickness": thickness_utilization <= 1.0,
        "primary_membrane": primary_membrane <= allowable_stress_pa,
        "primary_plus_secondary": primary_plus_secondary <= secondary_factor * allowable_stress_pa,
    }
    margins = {
        "thickness": 1.0 - thickness_utilization,
        "primary_membrane": 1.0 - primary_membrane / allowable_stress_pa,
        "primary_plus_secondary": 1.0 - primary_plus_secondary / (secondary_factor * allowable_stress_pa),
    }
    return {
        "standard": STANDARD,
        "provided_thickness_m": provided,
        "required_thickness_m": required,
        "thickness_utilization": thickness_utilization,
        "net_internal_pressure_pa": net_pressure,
        "primary_membrane_stress_pa": primary_membrane,
        "thermal_secondary_stress_pa": thermal_stress_pa,
        "primary_plus_secondary_stress_pa": primary_plus_secondary,
        "allowable_stress_pa": allowable_stress_pa,
        "secondary_allowable_pa": secondary_factor * allowable_stress_pa,
        "joint_efficiency": joint_efficiency,
        "corrosion_allowance_m": corrosion_allowance_m,
        "lame_peak_von_mises_pa": lame["peak_von_mises_pa"],
        "lame_peak_exceeds_allowable": lame["peak_von_mises_pa"] > allowable_stress_pa,
        "checks": checks,
        "margins": margins,
        "screening_verdict": "pass" if all(checks.values()) else "fail",
        "qualification": "screening_only_not_a_code_calculation",
        "limitations": [
            "No openings, nozzles, flanges, transitions or discontinuity stresses",
            "No fatigue, buckling or external-pressure chart assessment",
            "Allowable stress and joint efficiency must come from the material standard at design temperature",
            "Corrosion allowance is applied to the inside radius only",
            "Elastic stress categorization is a screening, not a Div. 2 analysis",
        ],
    }
