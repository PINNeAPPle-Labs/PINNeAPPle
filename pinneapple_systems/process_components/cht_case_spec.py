"""Solver-neutral concentric CHT case specification; not runnable OpenFOAM files."""
from math import isfinite, pi


def plan_concentric_cht(radii,length,hot,cold,wall_k,axial_cells=80,sectors=32):
    ri,ro,rs=radii
    if not all(map(isfinite,[ri,ro,rs,length,wall_k])) or not 0<ri<ro<rs or min(length,wall_k)<=0:
        raise ValueError("Invalid geometry")
    if not isinstance(axial_cells,int) or not 4<=axial_cells<=200 or not isinstance(sectors,int) or not 8<=sectors<=128:
        raise ValueError("Invalid mesh resolution")
    regions=[]
    for name,stream,area,dh in (("hot",hot,pi*ri**2,2*ri),("cold",cold,pi*(rs**2-ro**2),2*(rs-ro))):
        keys=("mass_flow","density","viscosity","cp","thermal_k","temperature_k")
        if any(k not in stream or not isfinite(stream[k]) or stream[k]<=0 for k in keys):
            raise ValueError("Invalid fluid properties")
        velocity=stream["mass_flow"]/(stream["density"]*area)
        re=stream["density"]*velocity*dh/stream["viscosity"]
        regions.append(dict(name=name,kind="fluid",properties={k:stream[k] for k in keys},
                            reynolds=re,velocity_m_s=velocity,
                            inlet_z_m=0 if name=="hot" else length,
                            outlet_z_m=length if name=="hot" else 0,
                            velocity_vector=[0,0,velocity if name=="hot" else -velocity]))
    return dict(schema_version=1,geometry=dict(radii_m=list(radii),length_m=length),
                mesh=dict(axial_cells=axial_cells,sectors=sectors),
                regions=regions+[dict(name="wall",kind="solid",thermal_k=wall_k)],
                interfaces=[dict(regions=["hot","wall"],radius_m=ri),dict(regions=["wall","cold"],radius_m=ro)],
                boundaries=dict(outer_wall="adiabatic",fluid_wall_velocity="no_slip",
                                outlet_pressure="reference_required",solid_ends="adiabatic"),
                status="planning_only",qualification="not_qualified",
                blockers=["Select OpenFOAM distribution and solver version",
                          "Generate and validate region meshes and coupled patches",
                          "Supply pressure references and solid thermophysical properties",
                          "Select turbulence closure where applicable",
                          "Run mesh checks and solver through existing OpenFOAMAdapter"])
