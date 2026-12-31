"""Guarded inference on the declared fixture family and exact locally generated CAD data.
Load only trusted model artifacts; joblib is not a safe format for untrusted files.
"""
from pathlib import Path
import hashlib,json,argparse
import numpy as np,joblib
from train_fixture import features,design_vector,physical_scale
from fixture import BOUNDS

def sha256(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def predict_guarded(root,bundle,hash_manifest):
    root=Path(root);r=json.loads((root/'report.json').read_text());params=design_vector(r)
    if not np.isfinite(params).all() or np.any(params<BOUNDS[:,0]) or np.any(params>BOUNDS[:,1]):raise ValueError('outside declared design and loading envelope; run new CAD/FEA')
    key=str(root.resolve());expected=hash_manifest.get(key) or hash_manifest.get(root.name)
    if not expected or sha256(root/'design.step')!=expected['step'] or sha256(root/'fields.npz')!=expected['fields']:raise ValueError('unrecognized geometry/mesh provenance; require validated CAD/FEA')
    d=np.load(root/'fields.npz');x=features(d['nodes'],r);y=np.maximum(0,np.expm1(bundle['y_scaler'].inverse_transform(bundle['model'].predict(bundle['x_scaler'].transform(x))[:,None]).ravel()))*physical_scale(r)
    if not np.isfinite(y).all():raise ValueError('nonfinite model prediction; run FEA')
    q=bundle.get('geometry_conformal_halfwidth_mpa');return {'predicted_von_mises_mpa':y,'lower_mpa':np.maximum(0.,y-q) if q is not None else None,'upper_mpa':y+q if q is not None else None,'scope':'known CAD/mesh and declared parameter envelope only; numerical research estimate'}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('path',type=Path);args=a.parse_args();r=predict_guarded(args.path,joblib.load('surrogate.joblib'),json.load(open('geometry_hash_manifest.json')));print({k:(float(v.max()) if isinstance(v,np.ndarray) else v) for k,v in r.items()})
