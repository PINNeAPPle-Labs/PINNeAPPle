"""Refinement checks use identical public/generated STEP and identical nominal loading."""
import argparse,json,time
from pathlib import Path
import numpy as np
from fixture import native_fem
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--sizes',nargs='+',type=float,default=[5.5,4.5]);a=p.parse_args();base=json.loads((a.root/'report.json').read_text());rows=[base]
for size in a.sizes:
 t=time.monotonic();r,d=native_fem(a.root/'design.step',base['geometry_meta'],size);r.update({'cad_volume_mm3':base['cad_volume_mm3'],'relative_volume_error':abs(r['volume_mm3']-base['cad_volume_mm3'])/base['cad_volume_mm3'],'elapsed_s':time.monotonic()-t});out=a.root/f'refine_{size:g}';out.mkdir(exist_ok=True);(out/'report.json').write_text(json.dumps(r,indent=2));np.savez_compressed(out/'fields.npz',**d);rows.append(r);print(size,r['nodes'],r['tet10'],r['peak_nodal_von_mises_mpa'],r['peak_displacement_mm'],flush=True)
for i in range(1,len(rows)):
 a0,b=rows[i-1],rows[i];b['relative_previous_mesh_peak_nodal_change']=abs(b['peak_nodal_von_mises_mpa']-a0['peak_nodal_von_mises_mpa'])/max(b['peak_nodal_von_mises_mpa'],1e-12);b['relative_previous_mesh_peak_gauss_change']=abs(b['peak_gauss_von_mises_mpa']-a0['peak_gauss_von_mises_mpa'])/max(b['peak_gauss_von_mises_mpa'],1e-12);b['relative_previous_mesh_load_displacement_change']=np.linalg.norm(np.array(b['load_weighted_displacement_mm'])-a0['load_weighted_displacement_mm'])/max(np.linalg.norm(b['load_weighted_displacement_mm']),1e-12)
(a.root/'refinement.json').write_text(json.dumps({'scope':'nominal traction FEM refinement; stress near sharp rib root/washer clamp may be singular; no physical validation','rows':rows},indent=2))
