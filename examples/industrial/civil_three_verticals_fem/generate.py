"""Civil industrial FEM geometry benchmark: pressure elbow, fixture and conveyor frame."""
from pathlib import Path
import sys,json,time
import numpy as np
from scipy.stats import qmc
from pinneapple_simulation.numerical_solvers import tet_fem as fem
from pinneapple_simulation.immersed.bcs import Displacement, Force, Pressure
ROOT=Path(__file__).resolve().parent; OUT=ROOT/"cases";OUT.mkdir(exist_ok=True)
SECTORS={
 "petroleum_elbow":{"names":["bend_radius_m","inner_radius_m","wall_m","E_Pa","nu","pressure_Pa"],
  "min":[.09,.022,.004,190e9,.28,1.0e6],"max":[.135,.032,.007,210e9,.31,2.5e6],"h":.0135},
 "manufacturing_fixture":{"names":["length_m","width_m","base_m","boss_outer_radius_m","bore_radius_m","boss_height_m","rib_m","mount_radius_m","E_Pa","nu","Fz_N","Fx_N"],
  "min":[.14,.09,.010,.021,.008,.037,.008,.005,68e9,.28,1800,300],"max":[.18,.119,.014,.027,.013,.052,.011,.007,205e9,.34,4500,950],"h":.013},
 "mining_conveyor_channel":{"names":["length_m","width_m","height_m","wall_m","bore_radius_m","E_Pa","nu","Fz_N"],
  "min":[.22,.076,.044,.006,.006,190e9,.28,3500],"max":[.285,.105,.064,.010,.010,210e9,.31,7500],"h":.014}
}
def design(name,n=6):
    p=SECTORS[name];seed=41+list(SECTORS).index(name)
    return qmc.scale(qmc.LatinHypercube(len(p["names"]),seed=seed).random(n),p["min"],p["max"])
def geometry(name,p,step=None,geom_meta=None,unit_scale=1.0):
    p=np.asarray(p,float).copy()
    for i,key in enumerate(SECTORS[name]["names"]):
        if key.endswith("_m"):p[i]*=unit_scale
    e001=.001*unit_scale;e002=.002*unit_scale;e0005=.0005*unit_scale;e0004=.0004*unit_scale
    def build(g):
        o=g.model.occ
        if name=="petroleum_elbow":
            R,r,t,E,nu,pressure=p
            outer=o.addTorus(0,0,0,R,r+t,angle=np.pi/2)
            inner=o.addTorus(0,0,0,R,r,angle=np.pi/2)
            v,_=o.cut([(3,outer)],[(3,inner)])
        elif name=="manufacturing_fixture":
            L,W,B,R,r,H,S,rb,E,nu,Fz,Fx=p;cx=L/2;cy=W/2
            base=o.addBox(0,0,0,L,W,B)
            boss=o.addCylinder(cx,cy,B-e0005,0,0,H+e0005,R)
            # Four integral gusset/web blocks distribute machine-load boss to supporting base.
            rl=.25*L; rw=.32*W; zg=.48*H
            ribs=[o.addBox(cx-rl,cy-S/2,B-e0005,2*rl,S,zg+e0005),
                  o.addBox(cx-S/2,cy-rw,B-e0005,S,2*rw,zg+e0005)]
            v,_=o.fuse([(3,base)],[(3,boss)]+[(3,i) for i in ribs])
            holes=[o.addCylinder(cx,cy,-e001,0,0,B+H+e002,r)]
            for x in (.14*L,.86*L):
                for y in (.17*W,.83*W):holes.append(o.addCylinder(x,y,-e001,0,0,B+e002,rb))
            v,_=o.cut(v,[(3,i) for i in holes])
        elif name=="mining_conveyor_channel":
            L,W,H,t,r,E,nu,Fz=p
            bottom=o.addBox(0,0,0,L,W,t)
            walls=[o.addBox(0,0,t-e0004,L,t,H-t+e0004),o.addBox(0,W-t,t-e0004,L,t,H-t+e0004)]
            v,_=o.fuse([(3,bottom)],[(3,i) for i in walls])
            # Through holes on each side (service/idler mounting holes), away from end clamps.
            cutters=[o.addCylinder(x,-e001,z,0,W+e002,0,r) for x in (.2*L,.8*L) for z in (.52*H,)]
            v,_=o.cut(v,[(3,i) for i in cutters])
        else:raise ValueError(name)
        o.synchronize()
        if len(v)!=1:raise RuntimeError(f"expected one connected CAD solid: {v}")
        if geom_meta is not None:
            geom_meta["occ_volume_m3"]=float(o.getMass(*v[0]));geom_meta["occ_bounds"]=list(o.getBoundingBox(*v[0]))
        if step is not None:g.write(str(step))
        return v[0][1]
    return build
def conditions(name,p):
    if name=="petroleum_elbow":
        R,r,t,E,nu,pr=p
        def inner(q):
            cross=np.hypot(np.hypot(q[:,0],q[:,1])-R,q[:,2])
            return abs(cross-r)<.43*t
        c=[Displacement([0,0,0],lambda x:abs(x[:,1])<1e-8),
           Force([-pr*np.pi*r*r,0,0],lambda x:abs(x[:,0])<1e-8),
           Pressure(pr,inner)]
        expect=np.array([0.,pr*np.pi*r*r,0.])
        desc="Rigidly clamped inlet face; equivalent closed-end pressure thrust on outlet annulus plus internal surface pressure; external surface traction-free."
    elif name=="manufacturing_fixture":
        L,W,B,R,r,H,S,rb,E,nu,Fz,Fx=p
        c=[Displacement([0,0,0],lambda x:abs(x[:,2])<1e-8),
           Force([Fx,0,-Fz],lambda x:abs(x[:,2]-(B+H))<1e-8)]
        expect=np.array([Fx,0,-Fz])
        desc="Rigid foundation underside; boss annular top loaded by distributed downward force plus tangential shear (no screw contact); mounting holes free."
    elif name=="mining_conveyor_channel":
        L,W,H,t,r,E,nu,Fz=p
        c=[Displacement([0,0,0],lambda x:(abs(x[:,0])<1e-8)|(abs(x[:,0]-L)<1e-8)),
           Force([0,0,-Fz],lambda x:abs(x[:,2]-H)<1e-8)]
        expect=np.array([0,0,-Fz])
        desc="Open U-channel crossmember, ends clamped on fixtures; vertical distributed force on two top rail caps (equivalent conveyor load, no contacts)."
    return E,nu,c,expect,desc
def roi_selector(name,p,q):
    if name=="petroleum_elbow":
        angle=np.arctan2(q[:,1],q[:,0])
        return (angle>.15)&(angle<np.pi/2-.15)
    if name=="manufacturing_fixture":
        # exclude immediate clamp and load-rim neighborhoods; keep explicit full-geometry maxima as well.
        B=p[2];H=p[5];return (q[:,2]>.003)&(q[:,2]<B+H-.003)
    L=p[0];return (q[:,0]>.08*L)&(q[:,0]<.92*L)
def solve(name,p,h,out,high_order_optimize=False):
    t0=time.perf_counter();out.mkdir(exist_ok=True,parents=True)
    E,nu,c,expect,desc=conditions(name,p);gmeta={}
    mesh=fem.gmsh_mesh(geometry(name,p,out/"part.step",gmeta),size=h,order=2,threads=1,optimize=True,high_order_optimize=high_order_optimize)
    lam,w=fem._rule(3,3);det=np.linalg.det(mesh._jacobians(lam))
    if not np.isfinite(det).all() or det.min()<=0:raise RuntimeError(f"Invalid P2 Jacobian min {det.min()}")
    fv=fem._faces(mesh);owner=fem._owner(c,fv);facecounts=[int(np.sum(owner==i)) for i in range(len(c))]
    if min(facecounts)<=0:raise RuntimeError(f"Empty BC selection: {facecounts}")
    # Independent quadrature of applied load, especially pressure; retain load error vs analytic resultant.
    if name=="petroleum_elbow":
        idx=np.flatnonzero(owner==2);areaint=float(fv.w[idx].sum());target_area=(np.pi/2)*p[0]*(2*np.pi*p[1])
        pressure_area_rel_error=abs(areaint-target_area)/target_area
        if pressure_area_rel_error>.045:raise RuntimeError(f"Pressure surface mis-selection: {pressure_area_rel_error}")
    else:areaint=None;target_area=None;pressure_area_rel_error=None
    sol=fem.solve_elasticity(mesh,E,nu,bcs=c,solver="direct")
    q=np.einsum("b,mbi->mi",fem.shape(2,np.full((1,4),.25))[0],mesh.nodes[mesh.tets]); tets=np.arange(len(q))
    vm=sol.von_mises(q,tet=tets);s=sol.stress(q,tet=tets)
    tags,faces=mesh.boundary_faces();fn=mesh.face_nodes(tags,faces)
    fpts=np.einsum("b,mbi->mi",np.array([-1/9]*3+[4/9]*3),mesh.nodes[fn]); fvm=sol.von_mises(fpts,tet=tags)
    roi=roi_selector(name,p,q);sroi=roi_selector(name,p,fpts)
    if not(np.isfinite(vm).all() and np.isfinite(fvm).all() and np.any(roi) and np.any(sroi)):raise RuntimeError("Nonfinite result or empty ROI")
    applied=np.array(sol.balance["applied_N"]);load_err=float(np.linalg.norm(applied-expect)/np.linalg.norm(expect))
    if load_err>(.05 if name=="petroleum_elbow" else 1e-8):raise RuntimeError(f"Applied load disagrees expected: {load_err}")
    vol=(np.abs(det)*w[None]/6).sum(1)
    if sol.balance["imbalance"]>1e-8:raise RuntimeError("Force balance failed")
    meta={"sector":name,"source":"native PINNeAPPle TET10","parameters":dict(zip(SECTORS[name]["names"],p.tolist())),
          "parameter_order":SECTORS[name]["names"],"boundary_conditions":desc,"target_h_m":h,"order":2,"high_order_optimize":high_order_optimize,
          "nodes":len(mesh.nodes),"tetrahedra":len(q),"face_count":len(fn),"bc_face_counts":facecounts,
          "expected_net_load_N":expect.tolist(),"expected_net_load_relative_error":load_err,"balance":sol.balance,
          "pressure_surface_area_m2":areaint,"pressure_surface_analytic_m2":target_area,
          "pressure_surface_relative_error":pressure_area_rel_error,"mesh_volume_m3":float(vol.sum()),
          "CAD_volume_m3":gmeta["occ_volume_m3"],"CAD_volume_relative_error":abs(float(vol.sum())-gmeta["occ_volume_m3"])/gmeta["occ_volume_m3"],
          "min_sampled_p2_jacobian":float(det.min()),"info":sol.info,"max_displacement_mm":float(np.linalg.norm(sol.u,axis=1).max()*1e3),
          "peak_all_cell_MPa":float(vm.max()/1e6),"peak_all_surface_MPa":float(fvm.max()/1e6),
          "roi_p99_cell_MPa":float(np.quantile(vm[roi],.99)/1e6),"roi_peak_cell_MPa":float(vm[roi].max()/1e6),
          "roi_peak_surface_MPa":float(fvm[sroi].max()/1e6),"elapsed_s":time.perf_counter()-t0}
    np.savez_compressed(out/"fields.npz",parameters=p,nodes=mesh.nodes,tets=mesh.tets,centers=q,volume=vol,displacement=sol.u,
                        vm=vm,stress_tensor=s,face_nodes=fn,face_centers=fpts,face_vm=fvm,roi=roi,surface_roi=sroi)
    (out/"report.json").write_text(json.dumps(meta,indent=2))
    return meta
def main():
    n=int(sys.argv[1]) if len(sys.argv)>1 else 6
    for name in SECTORS:
        vals=design(name,n); dest=OUT/name;dest.mkdir(exist_ok=True)
        np.save(dest/"design.npy",vals)
        splits={"train":[0,1,3,5],"validation":[2],"locked_test":[4]} if n==6 else {"pilot":list(range(n))}
        (dest/"splits.json").write_text(json.dumps(splits,indent=2))
        for k,p in enumerate(vals):
            folder=dest/f"case_{k:02d}"
            if (folder/"report.json").exists():continue
            # deterministic candidate size ladder, only finer fallback when rejected by geometry validity.
            for attempt,h in enumerate([SECTORS[name]["h"],SECTORS[name]["h"]*.82,SECTORS[name]["h"]*.68]):
                try:
                    m=solve(name,p,h,folder);m["case_id"]=k;m["attempt"]=attempt
                    (folder/"report.json").write_text(json.dumps(m,indent=2))
                    print("PASS",name,k,h,m["tetrahedra"],round(m["roi_peak_surface_MPa"],3),round(m["elapsed_s"],2),flush=True)
                    break
                except Exception as e:
                    print("FAIL",name,k,attempt,repr(e),flush=True)
                    folder.mkdir(exist_ok=True,parents=True)
                    (folder/f"failed_{attempt}.json").write_text(json.dumps({"h":h,"error":repr(e)},indent=2))
if __name__=="__main__":main()
