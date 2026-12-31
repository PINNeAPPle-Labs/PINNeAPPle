"""Export the fitted MLP as portable NumPy tensors; verify exact prediction against sklearn."""
from pathlib import Path
import json
import joblib,numpy as np
from train import features,normal,ROOT,OUT
r=ROOT/"results"
model=joblib.load(r/"geometry_surrogate.joblib")
m=model["mlp"];s=model["scaler"]
np.savez_compressed(r/"implicit_mlp_weights.npz",mean=s.mean_,scale=s.scale_,**{f"W{i}":w for i,w in enumerate(m.coefs_)},**{f"b{i}":b for i,b in enumerate(m.intercepts_)})
with np.load(r/"implicit_mlp_weights.npz",allow_pickle=False) as d:
    n_layers=len(m.coefs_)
    def pure(p,pts):
        x=((features(p,pts)-d["mean"])/d["scale"]).astype(np.float32)
        for i in range(n_layers):
            x=x@d[f"W{i}"]+d[f"b{i}"]
            if i<n_layers-1:x=np.maximum(0,x)
        return x.ravel()
    best=0;queries=0
    for i in json.loads((OUT/"splits.json").read_text())["test"]:
        with np.load(OUT/f"case_{i:03d}.npz") as case:
            p=case["parameters"];xyz=case["center"];z=m.predict(s.transform(features(p,xyz)))
            best=max(best,float(np.max(np.abs(pure(p,xyz)-z))));queries+=len(xyz)
    assert best<1e-5
(r/"portable_mlp_check.json").write_text(json.dumps({"layers":list(m.hidden_layer_sizes),"query_count":queries,
    "max_abs_normalized_error_vs_sklearn":best,"FEM_ref":"87eb6da50e2636f6d14485bc57d19c6045f6b37a",
    "pressure_target":"von_mises_Pa/(F/(W*T))","selected":model["selected"]},indent=2));print(best,queries)
