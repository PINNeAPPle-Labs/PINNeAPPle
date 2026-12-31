"""Frozen previous single-family MLP evaluated only on new locked mount geometries.
No old test reused, no model retuning, not applicable to new topologies.
"""
import sys,json,argparse
from pathlib import Path
import numpy as np,joblib
from train_operators import metric
sys.path.insert(0,'/tmp/industrial_fixture')
from train_fixture import features,physical_scale
ap=argparse.ArgumentParser();ap.add_argument('--manifest',default='manifest.json');ap.add_argument('--output',default='historical_mlp_fresh_test.json');a=ap.parse_args();b=joblib.load('/tmp/industrial_fixture/surrogate.joblib');rows=json.load(open(a.manifest))['entries'];out=[]
for row in rows:
 if row['status']!='SUCCESS' or row['split']!='test' or row['family']!='mount':continue
 p=Path(row['path']);r=json.load(open(p/'report.json'));d=np.load(p/'fields.npz');x=features(d['nodes'],r);pred=np.maximum(0,np.expm1(b['y_scaler'].inverse_transform(b['model'].predict(b['x_scaler'].transform(x))[:,None]).ravel()))*physical_scale(r);out.append({'id':row['id'],**metric(d['von_mises'],pred)})
report={'scope':'frozen previous checkpoint, new mount test only; other topology structurally incompatible, no prediction asserted','test':out,'mean_relative_l2':float(np.mean([x['relative_l2'] for x in out])),'mean_mae_mpa':float(np.mean([x['mae_mpa'] for x in out]))};Path(a.output).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
