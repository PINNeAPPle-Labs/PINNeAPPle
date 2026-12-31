"""Unchanged locked fixture: targeted junction sizing; finite offset probes and singular peak audit."""
import os,json,math,time
from pathlib import Path
import numpy as np
import generate as g
from pinneapple_simulation.numerical_solvers import tet_fem as fem
import gmsh
ROOT=g.ROOT; sector='manufacturing_fixture'; dest=ROOT/'refinement'/sector/'local'
dest.mkdir(parents=True,exist_ok=True)
p=np.load(g.OUT/sector/'case_04'/'fields.npz')['parameters']
L,W,B,R,r,H,S,rb,E,nu,Fz,Fx=p
cx,cy=L/2,W/2
z=B+.48*H
a=math.sqrt(R*R-(S/2)**2)
corners=np.array([(cx+dx,cy+dy,z) for dx,dy in [(a,S/2),(a,-S/2),(-a,S/2),(-a,-S/2),(S/2,a),(-S/2,a),(S/2,-a),(-S/2,-a)]])
levels=[.003,.002,.0013]
global_h=.0081016
original_geometry=g.geometry
original_set=gmsh.option.setNumber
def geometry_local(name,p,step=None,geom_meta=None,unit_scale=1.0):
    base=original_geometry(name,p,step,geom_meta,unit_scale)
    def build(m):
        v=base(m)
        # Isotropic size near all eight CAD reentrant web-boss corner points.
        def callback(dim,tag,x,y,z,lc):
            d=np.sqrt(np.min(np.sum((corners-[x,y,z])**2,axis=1)))
            local_h=min(global_h,local+0.65*max(0.,d-.002))
            return min(lc,local_h)
        m.model.mesh.setSizeCallback(callback)
        return v
    return build
def setup_size(name,val):
    if name=='Mesh.MeshSizeMin': val=local*.8
    original_set(name,val)

if __name__=='__main__':
    import sys
    k=int(sys.argv[1]);local=levels[k];folder=dest/f'level_{k}'
    g.geometry=geometry_local;gmsh.option.setNumber=setup_size
    try:
        if not (folder/'report.json').exists():
            rep=g.solve(sector,p,global_h,folder,high_order_optimize=True)
            rep['target_local_h_m']=local
            rep['same_geometry']=True
            rep['mesh_control']='eight CAD reentrant web-boss corners; transition 0.65, 2 mm core; unchanged loading/CAD'
            (folder/'report.json').write_text(json.dumps(rep,indent=2))
        print((folder/'report.json').read_text(),flush=True)
    except Exception as exc:
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'failure.json').write_text(json.dumps({'reason':repr(exc),'local_h_m':local}))
        raise
    finally:
        g.geometry=original_geometry;gmsh.option.setNumber=original_set
