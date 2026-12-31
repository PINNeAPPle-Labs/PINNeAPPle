from pathlib import Path
import json,numpy as np
from matplotlib import colormaps
root=Path(__file__).resolve().parent;out=root/"panel3";out.mkdir(exist_ok=True)
sp=json.loads((root/"dataset"/"splits.json").read_text()); ids=sp["test"][:3]
cases=[]
for i in ids:
    with np.load(root/"dataset"/f"case_{i:03d}.npz") as d,np.load(root/"results"/f"prediction_{i:03d}.npz") as pr:
        f=d["face_nodes"];s=np.concatenate([f[:,[0,3,5]],f[:,[3,1,4]],f[:,[5,4,2]],f[:,[3,4,5]]])
        cases.append((i,d["nodes"].copy(),s,d["parameters"].copy(),d["boundary_vm"].copy()/1e6,pr["pred_surface"].copy()/1e6))
smax=max(float(np.max(np.r_[a[-2],a[-1]])) for a in cases);emax=max(float(np.max(np.abs(a[-2]-a[-1]))) for a in cases)
# Shared MPa scales, not per-case autoscaled.
for i,verts,tri,p,t,pred in cases:
    colors=[np.tile(colormaps[cm](np.clip(v/cap,0,1)),(4,1)).tolist() for v,cap,cm in [(t,smax,"turbo"),(pred,smax,"turbo"),(abs(t-pred),emax,"magma")]]
    (out/f"mesh_{i:03d}.json").write_text(json.dumps({"case":i,"nodes":verts.tolist(),"triangles":tri.tolist(),"colors":colors,"params":p.tolist()}))
(out/"scales.json").write_text(json.dumps({"cases":ids,"stress_max_MPa":smax,"error_max_MPa":emax},indent=2))
