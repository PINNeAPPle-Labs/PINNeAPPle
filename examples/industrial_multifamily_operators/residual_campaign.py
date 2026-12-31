"""Second preregistered cycle. Prior opened first-cycle tests excluded from all fitting/selection.
Six fresh locked tests (two per topology) and six new training shapes for new families.
"""
import json,sys,subprocess,time,os
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from families import FAMILY_BOUNDS
old=json.load(open('manifest.json'))['entries'];rows=[r for r in old if r['split']!='test' and r['status']=='SUCCESS'];plans=[]
for family,seed in [('mount',9811),('angle',9812),('flange',9813)]:
 n=2 if family=='mount' else 5;params=qmc.scale(qmc.LatinHypercube(9,seed=seed).random(n),FAMILY_BOUNDS[family][:,0],FAMILY_BOUNDS[family][:,1]);
 for i,p in enumerate(params):plans.append({'id':f'{family}_cycle2_{i:02d}','family':family,'split':'test' if i<2 else 'train','params':np.round(p,5).tolist()})
Path('locked_cycle2_plan.json').write_text(json.dumps(plans,indent=2));
def persist():Path('cycle2_manifest.json').write_text(json.dumps({'first_cycle_opened_test_excluded':True,'fresh_test_ids':[p['id'] for p in plans if p['split']=='test'],'entries':rows},indent=2))
persist()
for plan in plans:
 name=plan['id'];family=plan['family'];attempts=[];t0=time.monotonic();policies=[('1' if family=='angle' else '0',7.),('0' if family=='angle' else '1',7.4)]
 for j,(opt,h) in enumerate(policies):
  path=Path('data')/(name+('_retry' if j else ''));log=Path('data')/(path.name+'.log')
  with log.open('w') as f:
   try:r=subprocess.run(['nice','-n','8',sys.executable,'-u','families.py','--family',family,'--out',str(path),'--size',str(h),'--params',*map(str,plan['params'])],env=dict(os.environ,MESH_OPT=opt),stdout=f,stderr=subprocess.STDOUT,timeout=40);rc=r.returncode
   except subprocess.TimeoutExpired:rc=124
  attempts.append({'path':str(path),'rc':rc,'mesh_opt':opt,'mesh_size':h});status='FAILED'
  if rc==0 and (path/'report.json').exists():
   r=json.load(open(path/'report.json'));status='SUCCESS' if r['relative_volume_error']<.005 and r['relative_free_residual']<1e-7 and r['force_balance_relative']<1e-7 else 'REVIEW_INVALID'
   if status=='SUCCESS':break
 rows.append({**plan,'status':status,'path':str(path),'attempts':attempts,'seconds':time.monotonic()-t0});persist();print(name,plan['split'],status,len(attempts),time.monotonic()-t0,flush=True)
