"""Render actual native P2 FEM boundary for the fixed DIC pilot (steel)."""
import json,hashlib
from pathlib import Path
import numpy as np
src=Path("results/steel_finest.npz")
with np.load(src,allow_pickle=False) as d:
    X=d["nodes"]; T=d["tets"]; U=d["displacement"]
assert T.shape[1]==10 and X.shape==U.shape and np.isfinite(X).all() and np.isfinite(U).all()
faces=((1,2,3),(0,3,2),(0,1,3),(0,2,1))
edges={(min(a,b),max(a,b)):4+i for i,(a,b) in enumerate([(0,1),(1,2),(2,0),(3,0),(3,2),(3,1)])}
owners={}
for tet in T:
    for i,j,k in faces:
        a,b,c=tet[[i,j,k]]
        key=tuple(sorted([int(a),int(b),int(c)]))
        mids=[tet[edges[tuple(sorted(pair))]] for pair in ((i,j),(j,k),(k,i))]
        owners.setdefault(key,[]).append((a,b,c,*mids))
        assert len(owners[key])<=2
tri=[]
for uses in owners.values():
    if len(uses)==1:
        a,b,c,ab,bc,ca=uses[0]
        tri.extend([(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)])
tri=np.asarray(tri,dtype=int);used=np.unique(tri);tri=np.searchsorted(used,tri)
source={"source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),"source_file":"steel_finest.npz",
        "coords_m":(X[used]+U[used]).tolist(),"triangles":tri.tolist(),"displacement_z_mm":(-1000*U[used,2]).tolist(),
        "source_node_ids":used.tolist(),"deformation_scale":1,"coord_unit":"m","field_unit":"mm",
        "scope":"Actual native linear FEM displacement, not measured spatial field"}
Path("results/steel_surface.json").write_text(json.dumps(source,allow_nan=False))
print("boundary",len(used),len(tri),min(source["displacement_z_mm"]),max(source["displacement_z_mm"]),source["source_sha256"])

