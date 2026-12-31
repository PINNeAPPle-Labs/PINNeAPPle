import json, pathlib, numpy as np
from matplotlib import colormaps
root=pathlib.Path(__file__).resolve().parent;out=root/"visual";out.mkdir(exist_ok=True)
sector_names=["petroleum_elbow","manufacturing_fixture","mining_conveyor_channel"]; selection={}
for name in sector_names:
    # fixed validation and locked test geometry IDs, not chosen by stress result
    indices=[2,4];cases=[]
    for i in indices:
        folder=root/"cases"/name/f"case_{i:02d}"
        with np.load(folder/"fields.npz") as d:
            fn=d["face_nodes"];sf=np.concatenate([fn[:,[0,3,5]],fn[:,[3,1,4]],fn[:,[5,4,2]],fn[:,[3,4,5]]])
            cases.append((i,d["nodes"].copy(),sf,d["face_vm"].copy()/1e6,json.loads((folder/"report.json").read_text())))
    cap=max(float(c[3].max()) for c in cases);selection[name]={"cases":indices,"stress_scale_max_MPa":cap}
    for i,x,tri,v,m in cases:
        rgb=np.tile(colormaps["turbo"](v/cap),(4,1)).tolist()
        (out/f"{name}_{i}.json").write_text(json.dumps({"nodes":x.tolist(),"triangles":tri.tolist(),"colors":rgb,"meta":m}))
(out/"selection.json").write_text(json.dumps(selection,indent=2))
