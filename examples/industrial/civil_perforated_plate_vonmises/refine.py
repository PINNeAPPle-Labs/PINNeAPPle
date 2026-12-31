"""Predeclared mesh sensitivity: 3 locked test geometries chosen by split index."""
from pathlib import Path
import numpy as np,json,time
from generate import solve,ROOT,OUT
p=np.load(OUT/"design.npy"); sp=json.loads((OUT/"splits.json").read_text()); ids=sp["test"][:3]
out=ROOT/"refinement";out.mkdir(exist_ok=True)
for i in ids:
    rows=[]
    for h in (.012,.009,.0065):
        if h==.009 and (OUT/f"case_{i:03d}.json").exists():
            a=json.loads((OUT/f"case_{i:03d}.json").read_text())
        else:
            data,a=solve(p[i],h,2)
            np.savez_compressed(out/f"case_{i:03d}_h{h:.4f}.npz",**data)
        a["h_m"]=h;rows.append(a)
        print(i,h,a["n_tets"],a["p99_roi_MPa"],a["surface_peak_roi_MPa"],a["max_displacement_mm"],flush=True)
    result={k:abs(rows[1][k]-rows[2][k])/max(abs(rows[2][k]),1e-20)
            for k in ("p99_roi_MPa","peak_roi_MPa","surface_peak_roi_MPa","max_displacement_mm")}
    (out/f"case_{i:03d}.json").write_text(json.dumps({"id":i,"levels":rows,"relative_medium_to_fine":result},indent=2))
