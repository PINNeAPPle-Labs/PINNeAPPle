import json,sys,subprocess,time,os,shutil
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from families import FAMILY_BOUNDS,FAMILY_NAMES
# Prior opened test geometries excluded entirely. Retain prior train and calibration only.
prior_root=Path(os.environ.get('PRIOR_FIXTURE_ROOT','/tmp/industrial_fixture'));prior=json.load(open(prior_root/'manifest.json'))['entries'];rows=[];Path('data').mkdir(exist_ok=True)
for r in prior:
 if r['status']!='SUCCESS' or r['split']=='test':continue
 src=prior_root/r['path'];dst=Path('data')/f'mount_prior_{r["id"]:02d}';dst.mkdir(exist_ok=True)
 for name in ('design.step','design.stl','fields.npz','spec.json','report.json'):shutil.copy2(src/name,dst/name)
 report=json.loads((dst/'report.json').read_text());report['family']='mount';report['geometry_meta']['family']='mount';(dst/'report.json').write_text(json.dumps(report,indent=2));rows.append({'id':dst.name,'family':'mount','split':r['split'],'path':str(dst),'status':'SUCCESS','source':'prior train/validation only; old heldout excluded'})
# New splits locked before dataset/model fitting; no geometry reused across modes.
plans=[]
for family,n,seed in [('angle',12,821),('flange',12,836),('mount',4,852)]:
 params=qmc.scale(qmc.LatinHypercube(9,seed=seed).random(n),FAMILY_BOUNDS[family][:,0],FAMILY_BOUNDS[family][:,1]);order=np.random.default_rng(seed+10).permutation(n);sp={int(i):'train' for i in order[:8]} if family!='mount' else {i:'test' for i in range(n)}
 if family!='mount':sp.update({int(i):'validation' for i in order[8:10]});sp.update({int(i):'test' for i in order[10:]})
 for i,p in enumerate(params):plans.append({'id':f'{family}_new_{i:02d}','family':family,'split':sp[i],'params':[float(v) for v in np.round(p,5)]})
Path('locked_new_plan.json').write_text(json.dumps(plans,indent=2));
def persist():Path('manifest.json').write_text(json.dumps({'prior_opened_test_excluded':True,'planned_new_count':len(plans),'entries':rows},indent=2))
persist()
for plan in plans:
 name=plan['id'];family=plan['family'];out=Path('data')/name;attempts=[];t0=time.monotonic();policies=[('1' if family=='angle' else '0',7.),('0' if family=='angle' else '1',7.4)]
 for j,(opt,h) in enumerate(policies):
  path=out if j==0 else Path('data')/(name+'_retry');log=Path('data')/(path.name+'.log');cmd=[sys.executable,'-u','families.py','--family',family,'--out',str(path),'--size',str(h),'--params',*map(str,plan['params'])];env=dict(os.environ,MESH_OPT=opt)
  with log.open('w') as stream:
   try:r=subprocess.run(['nice','-n','8',*cmd],env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=40);rc=r.returncode
   except subprocess.TimeoutExpired:rc=124
  attempts.append({'path':str(path),'mesh_opt':opt,'mesh_size_mm':h,'rc':rc,'log':str(log)});status='FAILED'
  if rc==0 and (path/'report.json').exists():
   r=json.loads((path/'report.json').read_text());status='SUCCESS' if r['relative_volume_error']<.005 and r['relative_free_residual']<1e-7 and r['force_balance_relative']<1e-7 else 'REVIEW_INVALID'
   if status=='SUCCESS':break
 rows.append({**plan,'status':status,'path':str(path),'attempts':attempts,'elapsed_s':time.monotonic()-t0,'source':'new real native FEM'});persist();print(name,plan['split'],status,len(attempts),time.monotonic()-t0,flush=True)
