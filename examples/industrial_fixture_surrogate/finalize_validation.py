"""Numerical reliability checks, OOD/hash ingress and actual prediction replay."""
import json,hashlib,tempfile,shutil
from pathlib import Path
import numpy as np,joblib
from surrogate_query import predict_guarded,sha256
from fixture import BOUNDS,NAMES
from train_fixture import metrics
manifest=json.load(open('manifest.json'))['entries'];rows=[r for r in manifest if r['status']=='SUCCESS'];hashes={}
for r in rows:
 p=Path(r['path']);hashes[p.name]={'step':sha256(p/'design.step'),'fields':sha256(p/'fields.npz')}
Path('geometry_hash_manifest.json').write_text(json.dumps(hashes,indent=2))
b=joblib.load('surrogate.joblib');test=[r for r in rows if r['split']=='test'];first=Path(test[0]['path']);actual=predict_guarded(first,b,hashes);f=np.load(first/'fields.npz');np.testing.assert_allclose(actual['predicted_von_mises_mpa'],f['predicted'],atol=1e-9,rtol=1e-9)
checks={'exact_prediction_replay':True,'invalid_parameter_envelope_rejected':False,'unrecognized_hash_rejected':False}
with tempfile.TemporaryDirectory() as td:
 root=Path(td);report=json.loads((first/'report.json').read_text());report['params'][NAMES[0]]=BOUNDS[0,1]+1;(root/'report.json').write_text(json.dumps(report));
 try:predict_guarded(root,b,hashes)
 except ValueError as e:checks['invalid_parameter_envelope_rejected']='outside declared' in str(e)
try:predict_guarded(first,b,{})
except ValueError as e:checks['unrecognized_hash_rejected']='unrecognized geometry' in str(e)
assert all(checks.values())
# No external validation: preserve actual per-case solver and mesh evidence.
report={'checks':checks,'successful_cases':len(rows),'failed_cases':[{'id':r['id'],'split':r['split'],'status':r['status'],'rc':r['rc']} for r in manifest if r['status']!='SUCCESS'],'max_relative_free_residual':max(r['report']['relative_free_residual'] for r in rows),'max_force_balance_relative':max(r['report']['force_balance_relative'] for r in rows),'max_relative_volume_error':max(r['report']['relative_volume_error'] for r in rows),'physical_experimental_test':'NOT_RUN','mesh_convergence':'REVIEW separate tracked refinement','industrial_certification':'NOT_RUN','scope':'geometry-disjoint numerical FEM reference only'};Path('verification_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
