"""Representative locked test refinement at actual physical query points."""
import json,time
from pathlib import Path
import numpy as np
from generate import ROOT,OUT,solve,SECTORS
from pinneapple_simulation.numerical_solvers import tet_fem as fem
dest=ROOT/"refinement";dest.mkdir(exist_ok=True)
for name in SECTORS:
    src=OUT/name/"case_04";p=np.load(src/"fields.npz")["parameters"]; orig=json.loads((src/"report.json").read_text()); hh=orig["target_h_m"]
    target=hh*.76
    folder=dest/name
    if not (folder/"report.json").exists():
        # Refine with CAD-aware high-order optimization; failure is explicit and preserved.
        try:
            new=solve(name,p,target,folder,high_order_optimize=True)
        except Exception as e:
            folder.mkdir(exist_ok=True,parents=True)
            (folder/"failed.json").write_text(json.dumps({"reason":repr(e),"h":target},indent=2))
            print("FAIL",name,e,flush=True);continue
    new=json.loads((folder/"report.json").read_text())
    with np.load(src/"fields.npz") as a,np.load(folder/"fields.npz") as b:
        rng=np.random.default_rng(613)
        ids=np.flatnonzero(a["roi"])
        iq=rng.choice(ids,min(1500,len(ids)),replace=False,p=a["volume"][ids]/a["volume"][ids].sum())
        pts=a["centers"][iq]; mesh=fem.TetMesh(b["nodes"],b["tets"],2)
        tet,lam=fem._bary(mesh,pts)
        good=(lam.min(1)>=-2e-6)&(lam.max(1)<=1+2e-6)
        if good.sum()<1:raise RuntimeError("No common queries located")
        E=orig["parameters"]["E_Pa"];nu=orig["parameters"]["nu"]
        sol=fem.TetElasticSolution(mesh,b["displacement"],E,nu)
        a_ref=a["vm"][iq][good];b_ref=sol.von_mises(pts[good],tet=tet[good])
        err=float(np.linalg.norm(a_ref-b_ref)/np.linalg.norm(b_ref))
    key=("roi_peak_surface_MPa","roi_p99_cell_MPa","max_displacement_mm")
    row={"sector":name,"case_id":4,"original_h_m":hh,"fine_h_m":target,"original_tets":orig["tetrahedra"],"fine_tets":new["tetrahedra"],
         "sampled_queries":len(good),"common_located_queries":int(good.sum()),"common_rel_L2":err,
         "relative_change":{k:abs(orig[k]-new[k])/max(abs(new[k]),1e-20) for k in key},
         "original_values":{k:orig[k] for k in key},"fine_values":{k:new[k] for k in key}}
    (folder/"comparison.json").write_text(json.dumps(row,indent=2));print("PASS",row,flush=True)
