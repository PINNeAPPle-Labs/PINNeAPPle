"""Single-phase, constant-property engineering screening models in SI units."""
from math import isfinite, log, log10, pi


def duct_hydraulics(mass_flow, density, viscosity, area, hydraulic_diameter,
                    length, roughness=0., minor_k=0., pump_efficiency=1.):
    values = (mass_flow, density, viscosity, area, hydraulic_diameter,
              length, roughness, minor_k, pump_efficiency)
    if not all(map(isfinite, values)) or min(values[:5]) <= 0:
        raise ValueError("Invalid fluid or geometry")
    if min(length, roughness, minor_k) < 0 or not 0 < pump_efficiency <= 1:
        raise ValueError("Invalid loss or efficiency")
    velocity = mass_flow / (density * area)
    re = density * velocity * hydraulic_diameter / viscosity
    if re < 2300:
        friction = 64 / re
        regime = "laminar"
    else:
        turbulent = (-1.8 * log10((roughness / hydraulic_diameter / 3.7)**1.11
                                  + 6.9 / re))**-2
        weight = min(1., (re - 2300) / 1700)
        friction = (1-weight)*64/re + weight*turbulent
        regime = "transition" if re < 4000 else "turbulent"
    dp = (friction * length / hydraulic_diameter + minor_k) * density * velocity**2 / 2
    return dict(velocity_m_s=velocity, reynolds=re, darcy_factor=friction,
                pressure_drop_pa=dp, pump_power_w=dp*mass_flow/density/pump_efficiency,
                regime=regime)


def cylindrical_ua(inner_radius, outer_radius, length, wall_k, h_inner, h_outer,
                   fouling_inner=0., fouling_outer=0.):
    vals = (inner_radius, outer_radius, length, wall_k, h_inner, h_outer,
            fouling_inner, fouling_outer)
    if not all(map(isfinite, vals)) or min(vals[:6]) <= 0:
        raise ValueError("Invalid thermal resistance inputs")
    if outer_radius <= inner_radius or min(fouling_inner, fouling_outer) < 0:
        raise ValueError("Invalid wall or fouling")
    ai, ao = 2*pi*inner_radius*length, 2*pi*outer_radius*length
    resistance = ((1/h_inner+fouling_inner)/ai
                  + log(outer_radius/inner_radius)/(2*pi*wall_k*length)
                  + (1/h_outer+fouling_outer)/ao)
    return 1/resistance
