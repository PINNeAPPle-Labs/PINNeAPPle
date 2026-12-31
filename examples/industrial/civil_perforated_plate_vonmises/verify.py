"""Verify a manufactured affine elastic patch and pointwise mesh sensitivity."""
import json
from pathlib import Path
import numpy as np
from pinneapple_simulation.numerical_solvers import tet_fem as T
from pinneapple_simulation.immersed.bcs import Displacement
from generate import ROOT,OUT
def field(data,pts):
    mesh=T.TetMesh(data["nodes"],data["tets"],2)
    tet,lam=T._bary(mesh,pts)
    good=(lam.min(1)>=-2e-6)&(lam.max(1)<=1+2e-6)
    sol=T.TetElasticSolution(mesh,data["u"],data["parameters"][9],data["parameters"][10])
    s=np.empty(len(pts));s[:]=np.nan
    s[good]=sol.von_mises(pts[good],tet=tet[good])
    return s,good
# Affine displacement u_x=e*x, u_y=-nu*e*y, u_z=-nu*e*z; exact uniform sigma_xx=E*e.
E=70e9; nu=.31;strain=1e-4
mesh=T.gmsh_mesh(lambda g:g.model.occ.addBox(0,0,0,.06,.04,.015),size=.012,order=2,threads=1,high_order_optimize=False)
analytic=lambda x:x*np.array([strain,-nu*strain,-nu*strain])
sol=T.solve_elasticity(mesh,E,nu,bcs=[Displacement(analytic)],solver="direct")
q=np.einsum("b,mbi->mi",T.shape(2,np.full((1,4),.25))[0],mesh.nodes[mesh.tets])
s=sol.von_mises(q,tet=np.arange(len(q)))
patch={"n_tets":len(q),"analytic_MPa":E*strain/1e6,"computed_range_MPa":[float(s.min()/1e6),float(s.max()/1e6)],
       "relative_L2":float(np.linalg.norm(s-E*strain)/np.linalg.norm(np.full_like(s,E*strain))),
       "nodal_displacement_max_error_m":float(np.max(np.abs(sol.u-analytic(mesh.nodes))))}
assert patch["relative_L2"] < 1e-8
report={"analytic_patch":patch,"common_point_refinement":[]}
ids=json.loads((OUT/"splits.json").read_text())["test"][:3]
for i in ids:
    sets=[np.load(ROOT/"refinement"/f"case_{i:03d}_h0.0120.npz"),
          np.load(OUT/f"case_{i:03d}.npz"),
          np.load(ROOT/"refinement"/f"case_{i:03d}_h0.0065.npz")]
    p=sets[1]["parameters"];L,W,H,r1,r2,x1,x2,y1,y2=p[:9]
    rng=np.random.default_rng(i+111);xyz=rng.uniform([.1,.03,.08],[.9,.97,.92],(10000,3))*np.array([L,W,H])
    for x,y,r in [(x1,y1,r1),(x2,y2,r2)]:
        xyz=xyz[np.hypot(xyz[:,0]-x*L,xyz[:,1]-y*W)>r+.0007]
    # Fix physical query points independently from mesh. Report unlocated count; never extrapolate.
    xyz=xyz[:1800]
    vals=[field(d,xyz) for d in sets]; ok=np.logical_and.reduce([v[1] for v in vals])
    v=[x[0][ok] for x in vals]; assert ok.sum()>=.98*len(ok)
    rel=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b))
    row={"id":i,"points":len(ok),"located_all_levels":int(ok.sum()),"coarse_medium_rel_L2":rel(v[0],v[1]),"medium_fine_rel_L2":rel(v[1],v[2]),
         "abs_p99_change_MPa":float(abs(np.quantile(v[1],.99)-np.quantile(v[2],.99))/1e6)}
    report["common_point_refinement"].append(row)
    print(row,flush=True)
    for d in sets:d.close()
(ROOT/"refinement"/"independent_checks.json").write_text(json.dumps(report,indent=2))
print(patch,flush=True)
