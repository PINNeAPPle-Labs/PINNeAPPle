from pathlib import Path
import json,os,time,numpy as np,hashlib
from scipy.spatial import cKDTree
from families import native_fem
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--mount',type=Path,required=True);ap.add_argument('--angle',type=Path,required=True);ap.add_argument('--flange',type=Path,required=True);args=ap.parse_args();ROOT=args.out;ROOT.mkdir(parents=True,exist_ok=True);cases={name:getattr(args,name) for name in ('mount','angle','flange')}
for family,p in cases.items():
 base=json.load(open(p/'report.json'));fine=p/('refine_5.5' if family=='mount' else 'refine_4.5');r0=json.load(open(fine/'report.json'));a0=np.load(fine/'fields.npz');center=a0['nodes'][np.argmax(a0['von_mises'])];dist=np.linalg.norm(a0['nodes']-center,axis=1);ids=np.flatnonzero((dist>2)&(dist<7));ids=ids[np.argsort(dist[ids])][::max(1,len(ids)//20)][:20];probe=a0['nodes'][ids];out=ROOT/family;out.mkdir(exist_ok=True);rows=[]
 for h in (3.,2.,1.3):
  try:
   os.environ['MESH_OPT']='1' if family!='flange' else '0';t=time.monotonic();r,a=native_fem(p/'design.step',base['geometry_meta'],4.5,center,h,7.);r['elapsed_s']=time.monotonic()-t;r['center_mm']=center.tolist();r['local_size_mm']=h;r['step_sha256']=hashlib.sha256((p/'design.step').read_bytes()).hexdigest();r['nodal_peak_xyz']=a['nodes'][np.argmax(a['von_mises'])].tolist();r['gauss_peak_xyz']=a['gauss_xyz'][np.argmax(a['gauss_vm'])].tolist()
   for key,xyz,vm in [('nodal',a['nodes'],a['von_mises']),('gauss',a['gauss_xyz'],a['gauss_vm'])]:
    d=np.linalg.norm(xyz-center,axis=1);m=(d>=2)&(d<=7);r[key+'_annulus_max']=float(vm[m].max());r[key+'_annulus_p95']=float(np.quantile(vm[m],.95));nn,ip=cKDTree(xyz).query(probe);r[key+'_probe_distance_mm']=nn.tolist();r[key+'_probe_mpa']=vm[ip].tolist()
   np.savez_compressed(out/f'fields_{h:g}.npz',**a);rows.append(r);print(family,h,r['nodes'],r['peak_nodal_von_mises_mpa'],r['peak_gauss_von_mises_mpa'],r['elapsed_s'],flush=True)
  except Exception as e:rows.append({'status':'FAILED','local_size_mm':h,'error':repr(e)});print(family,h,repr(e),flush=True)
  finally:(out/'report.json').write_text(json.dumps({'baseline':r0,'center_mm':center.tolist(),'common_probe_coordinates_mm':probe.tolist(),'baseline_probe_nodal_mpa':a0['von_mises'][ids].tolist(),'rows':rows},indent=2))
