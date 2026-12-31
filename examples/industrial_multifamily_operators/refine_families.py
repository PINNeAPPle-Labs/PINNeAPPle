"""Same exact CAD, same nominal loading. Refinement evidence for new topology previews."""
from pathlib import Path
import os,json,time
import numpy as np
from families import native_fem
for name in ('preview_angle_retry','preview_flange'):
 p=Path(name);coarse=json.load(open(p/'report.json'));rows=[coarse]
 os.environ['MESH_OPT']='1' if 'angle' in name else '0'
 for h in (5.5,4.5):
  try:
   t=time.monotonic();r,a=native_fem(p/'design.step',coarse['geometry_meta'],h);r['relative_volume_error']=abs(r['volume_mm3']-coarse['cad_volume_mm3'])/coarse['cad_volume_mm3'];r['seconds']=time.monotonic()-t;q=p/f'refine_{h:g}';q.mkdir(exist_ok=True);(q/'report.json').write_text(json.dumps(r,indent=2));np.savez_compressed(q/'fields.npz',**a);rows.append(r)
   prev=rows[-2];r['relative_displacement_change']=float(np.linalg.norm(np.array(r['load_weighted_displacement_mm'])-prev['load_weighted_displacement_mm'])/max(np.linalg.norm(r['load_weighted_displacement_mm']),1e-12));r['relative_peak_nodal_change']=abs(r['peak_nodal_von_mises_mpa']-prev['peak_nodal_von_mises_mpa'])/r['peak_nodal_von_mises_mpa'];r['relative_peak_gauss_change']=abs(r['peak_gauss_von_mises_mpa']-prev['peak_gauss_von_mises_mpa'])/r['peak_gauss_von_mises_mpa'];print(name,h,r['nodes'],r['relative_displacement_change'],r['relative_peak_nodal_change'],flush=True)
  except Exception as e:rows.append({'mesh_size_mm':h,'status':'FAILED','reason':repr(e)});break
  finally:(p/'refinement.json').write_text(json.dumps({'scope':'development-only same-CAD numerical mesh refinement, no contact or physical test','rows':rows},indent=2))
