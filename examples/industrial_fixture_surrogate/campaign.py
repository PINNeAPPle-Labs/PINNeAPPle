"""Generate independently remeshed real civil bracket geometries with seeded LHS.
All cases including failures retained; geometry-level split assigned before fitting.
"""
import json,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from fixture import BOUNDS,NAMES
rng=np.random.default_rng(813);perm=rng.permutation(36);split={int(i):'train' for i in perm[:26]};split.update({int(i):'validation' for i in perm[26:30]});split.update({int(i):'test' for i in perm[30:]});params=qmc.scale(qmc.LatinHypercube(len(NAMES),seed=2026).random(36),BOUNDS[:,0],BOUNDS[:,1]);Path('dataset').mkdir(exist_ok=True)
manifest=[]
for i,p in enumerate(params):
 path=Path('dataset')/f'case{i:02d}';log=Path('dataset')/f'case{i:02d}.log';cmd=[sys.executable,'-u','fixture.py','--out',str(path),'--size','7','--params',*map(str,np.round(p,5))];t=time.monotonic()
 with log.open('w') as f:
  try:r=subprocess.run(['nice','-n','8',*cmd],stdout=f,stderr=subprocess.STDOUT,timeout=100);rc=r.returncode
  except subprocess.TimeoutExpired:rc=124
 if rc==0 and (path/'report.json').exists():
  a=json.loads((path/'report.json').read_text());status='SUCCESS' if a['relative_free_residual']<1e-7 and a['force_balance_relative']<1e-7 and a['relative_volume_error']<.005 else 'REVIEW_INVALID';
 else:a={};status='FAILED'
 row={'id':i,'path':str(path),'split':split[i],'params':dict(zip(NAMES,map(float,p))),'status':status,'rc':rc,'elapsed_s':time.monotonic()-t,'report':a};manifest.append(row);Path('manifest.json').write_text(json.dumps({'design':'36 seeded Latin-hypercube independent bracket geometries','seed':2026,'split_seed':813,'entries':manifest},indent=2));print(i,split[i],status,row['elapsed_s'],a.get('nodes'),a.get('peak_nodal_von_mises_mpa'),flush=True)
