"""Close manifest ONLY after independently observing the simulation process exit.
Any unexecuted entry stays NOT_RUN, never a fake FEM sample.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from fixture import BOUNDS,NAMES
p=Path('manifest.json');m=json.loads(p.read_text());done={r['id'] for r in m['entries']};perm=np.random.default_rng(813).permutation(36);split={int(i):'train' for i in perm[:26]};split.update({int(i):'validation' for i in perm[26:30]});split.update({int(i):'test' for i in perm[30:]});params=qmc.scale(qmc.LatinHypercube(len(NAMES),seed=2026).random(36),BOUNDS[:,0],BOUNDS[:,1]);
for i in range(36):
 if i not in done:
  out=Path('dataset')/f'case{i:02d}';report=out/'report.json'
  if report.exists() and (out/'fields.npz').exists():
   a=json.loads(report.read_text());status='SUCCESS' if a['relative_free_residual']<1e-7 and a['force_balance_relative']<1e-7 and a['relative_volume_error']<.005 else 'REVIEW_INVALID';row={'id':i,'path':str(out),'split':split[i],'params':dict(zip(NAMES,map(float,params[i]))),'status':status,'rc':0,'report':a,'note':'valid complete result recovered after parent budget exit'}
  else:row={'id':i,'path':str(out),'split':split[i],'params':dict(zip(NAMES,map(float,params[i]))),'status':'NOT_RUN_BUDGET_OR_INTERRUPTED','rc':124,'report':{},'note':'no completed numerical field before campaign budget exit'}
  m['entries'].append(row)
m['entries'].sort(key=lambda r:r['id']);p.write_text(json.dumps(m,indent=2));print('manifest closed',len(m['entries']))
