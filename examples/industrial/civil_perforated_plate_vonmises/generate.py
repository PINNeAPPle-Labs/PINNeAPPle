"""Civil plate coupon benchmark: native PINNeAPPle tetra FEM, group-disjoint stress surrogate."""
from pathlib import Path
import os, json, time, sys
import numpy as np
from scipy.stats import qmc
from pinneapple_simulation.numerical_solvers import tet_fem as fem
from pinneapple_simulation.immersed.bcs import Displacement, Force

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"dataset"
OUT.mkdir(exist_ok=True)
PARAMS=["L_m","W_m","T_m","r1_m","r2_m","x1_L","x2_L","y1_W","y2_W","E_Pa","nu","F_N"]
# The two nonoverlapping through holes represent civil mechanical support plate manufacturing features.
MIN=np.array([.12,.065,.007,.006,.006,.30,.65,.37,.37,65e9,.27,1400.])
MAX=np.array([.18,.095,.012,.012,.012,.38,.73,.63,.63,210e9,.34,6500.])
def design(n=80):
    p=qmc.scale(qmc.LatinHypercube(len(PARAMS),seed=14523).random(n),MIN,MAX)
    return p
def geometry(p):
    L,W,T,r1,r2,x1,x2,y1,y2,E,nu,F=p
    def build(g):
        occ=g.model.occ
        box=occ.addBox(0,0,0,L,W,T)
        cutters=[(3,occ.addCylinder(x*L,y*W,-.001,0,0,T+.002,r)) for x,y,r in ((x1,y1,r1),(x2,y2,r2))]
        tags,_=occ.cut([(3,box)],cutters)
        occ.synchronize()
        return tags[0][1]
    return build
def solve(p,h,order=2):
    L,W,T,r1,r2,x1,x2,y1,y2,E,nu,F=p
    mesh=fem.gmsh_mesh(geometry(p),size=h,order=order,optimize=True,threads=1,high_order_optimize=False)
    conditions=[Displacement([0,0,0],lambda x:np.isclose(x[:,0],0,atol=1e-8)),
                Force([F,0,0],lambda x:np.isclose(x[:,0],L,atol=1e-8))]
    sol=fem.solve_elasticity(mesh,E=E,nu=nu,bcs=conditions,solver="direct")
    tets=mesh.tets; nodes=mesh.nodes
    center=np.einsum("b,mbi->mi",fem.shape(order,np.full((1,4),.25))[0],nodes[tets])
    stress=sol.von_mises(center,tet=np.arange(len(tets)))
    stress_tensor=sol.stress(center,tet=np.arange(len(tets)))
    tags,faces=mesh.boundary_faces()
    face_nodes=mesh.face_nodes(tags,faces)
    # Evaluate at P2 face centroid; mids lie on actual curved CAD.
    face_w=np.array([-1/9]*3+[4/9]*3) if order==2 else np.full(3,1/3)
    facecenter=np.einsum("b,mbi->mi",face_w,nodes[face_nodes])
    boundary_vm=sol.von_mises(facecenter,tet=tags)
    area=W*T
    nom=F/area
    roi=(center[:,0]>.10*L)&(center[:,0]<.90*L)
    sroi=(facecenter[:,0]>.10*L)&(facecenter[:,0]<.90*L)
    # Quadrature-consistent volume of each element (native helper).
    vw=fem._volume(mesh).w.sum(1)
    jac=np.linalg.det(mesh._jacobians(np.full((1,4),.25))[:,0])
    assert np.all(jac>0) and np.all(np.isfinite(stress)) and vw.min()>0
    assert abs(sol.balance["applied_N"][0]-F)/F <1e-8
    meta={"n_nodes":len(nodes),"n_tets":len(tets),"nominal_MPa":nom/1e6,"volume_m3":float(vw.sum()),
          "analytic_volume_m3":float(L*W*T-np.pi*(r1*r1+r2*r2)*T),
          "balance":sol.balance,"info":sol.info,"max_displacement_mm":float(np.linalg.norm(sol.u,axis=1).max()*1e3),
          "p99_roi_MPa":float(np.quantile(stress[roi],.99)/1e6),"peak_roi_MPa":float(stress[roi].max()/1e6),
          "surface_peak_roi_MPa":float(boundary_vm[sroi].max()/1e6)}
    return dict(parameters=p,nodes=nodes,tets=tets,center=center,volume=vw,u=sol.u,vm=stress,stress_tensor=stress_tensor,
                face_nodes=face_nodes,facecenter=facecenter,boundary_vm=boundary_vm,roi=roi,sroi=sroi),meta
def main():
    n=int(sys.argv[1]) if len(sys.argv)>1 else 80
    p=design(n)
    np.save(OUT/"design.npy",p)
    rng=np.random.default_rng(9123); ids=rng.permutation(n)
    splits=dict(train=ids[:int(.65*n)].tolist(),valid=ids[int(.65*n):int(.75*n)].tolist(),
                calibration=ids[int(.75*n):int(.875*n)].tolist(),test=ids[int(.875*n):].tolist())
    (OUT/"splits.json").write_text(json.dumps(splits,indent=2))
    for i,par in enumerate(p):
        f=OUT/f"case_{i:03d}.npz"; j=OUT/f"case_{i:03d}.json"
        if f.exists() and j.exists():continue
        t=time.perf_counter()
        # h tracks thinner dimension; one geometry family with variable holes, thickness and span.
        arrays,meta=solve(par,0.009,order=2)
        meta.update(id=i,mesh_h_m=.009,order=2,elapsed_s=time.perf_counter()-t,parameters=dict(zip(PARAMS,par.tolist())))
        np.savez_compressed(f,**arrays)
        j.write_text(json.dumps(meta,indent=2))
        print(i,meta["n_tets"],round(meta["elapsed_s"],2),meta["balance"]["imbalance"],round(meta["peak_roi_MPa"],3),flush=True)
if __name__=="__main__":main()
