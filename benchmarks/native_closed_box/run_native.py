import json,sys
from pathlib import Path
import numpy as np
from pinneapple_simulation.numerical_solvers.native_closed_box import ClosedBoxConfig,ClosedBoxFV

out=Path('outputs')
n=int(sys.argv[1])
factor=int(sys.argv[2]) if len(sys.argv)>2 else 1
# Record every two nondimensional time units. Set dt with a conservative
# numerator chosen before measured comparison. Fourth mesh-time run halves dt.
stride=round(2*n/.12)*factor
steps=6*stride
c=ClosedBoxConfig(shape=(n,n,2*n), lengths=(1.,1.,2.), viscosity=.001,
    duration=12.,steps=steps,record_every=stride,ramp_time=.0146,upwind_fraction=.05)
r=ClosedBoxFV(c).solve()
key=f'n{n}_dt{factor}'
np.savez_compressed(out/f'{key}.npz',coordinates=r['coordinates'],time=r['time'],
    velocity=r['velocity'],pressure_correction=r['pressure_correction'],face_x=r['final_faces'][0],
    face_y=r['final_faces'][1],face_z=r['final_faces'][2])
m={'shape':c.shape,'dt':c.dt,'record_every':stride,**r['diagnostics']}
(out/f'{key}_diagnostics.json').write_text(json.dumps(m,indent=2))
print(json.dumps(m),flush=True)
