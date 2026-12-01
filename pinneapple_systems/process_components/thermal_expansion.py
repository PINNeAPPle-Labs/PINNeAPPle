"""One-dimensional thermoelastic screening, not a structural solver."""
import numpy as np


def axial_thermal_screen(temperature, radial_edges, length, reference_temperature,
                         expansion_coefficient, young_modulus):
    t=np.asarray(temperature,float)
    r=np.asarray(radial_edges,float)
    if t.ndim!=2 or min(t.shape)<1 or r.shape!=(t.shape[0]+1,):
        raise ValueError("Invalid wall field")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(r)) or not np.all(np.isfinite([length,reference_temperature,expansion_coefficient,young_modulus])):
        raise ValueError("Nonfinite inputs")
    if r[0]<0 or np.any(np.diff(r)<=0) or min(length,young_modulus)<=0 or expansion_coefficient<0:
        raise ValueError("Invalid material or geometry")
    mean=np.average(t,axis=0,weights=np.diff(r*r))
    strain=expansion_coefficient*(mean-reference_temperature)
    free=length*float(strain.mean())
    stress=-young_modulus*float(strain.mean())
    return dict(free_axial_expansion_m=free, fully_end_restrained_axial_stress_pa=stress,
                mean_wall_temperature=mean.tolist(), free_thermal_strain=strain.tolist(),
                limitations=["Separate free and fully end-restrained idealizations",
                             "Uniform axial section, linear elasticity, constant properties",
                             "No radial or hoop stresses, pressure loads, buckling or local stress concentrations"])
