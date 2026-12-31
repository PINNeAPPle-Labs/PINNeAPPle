"""One documented retry for failed validation case using a distinct meshing strategy.
No label fabrication or split reassignment; original failure remains recorded.
"""
import json,time,subprocess,sys
from pathlib import Path
from fixture import NAMES
p=Path('manifest.json');m=json.loads(p.read_text());rows=m['entries'];failed=[r for r in rows if r['status']!='SUCCESS' and r['split']=='validation']
for row in failed[:1]:
 out=Path('retry')/f'case{row["id"]:02d}';out.parent.mkdir(exist_ok=True);log=out.parent/(out.name+'.log');cmd=[sys.executable,'-u','fixture_retry.py','--out',str(out),'--size','7.5','--params',*[str(round(row['params'][k],5)) for k in NAMES]];t=time.monotonic()
 with log.open('w') as f:
  try:r=subprocess.run(['nice','-n','8',*cmd],stdout=f,stderr=subprocess.STDOUT,timeout=60);rc=r.returncode
  except subprocess.TimeoutExpired:rc=124
 record={'original_path':row['path'],'original_status':row['status'],'original_rc':row['rc'],'retry_path':str(out),'retry_rc':rc,'retry_seconds':time.monotonic()-t,'retry_mesh_size_mm':7.5,'strategy':'HXT mesh; high-order optimization disabled; same exact parameterization/load; positive Jacobians and equilibrium required'}
 if rc==0 and (out/'report.json').exists():
  a=json.loads((out/'report.json').read_text());
  if a['relative_free_residual']<1e-7 and a['force_balance_relative']<1e-7 and a['relative_volume_error']<.005:
   row.update(path=str(out),status='SUCCESS',rc=rc,report=a)
 row['retry']=record;print(record,flush=True)
p.write_text(json.dumps(m,indent=2))
