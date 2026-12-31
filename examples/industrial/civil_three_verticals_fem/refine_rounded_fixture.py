"""Separate manufacturable 1.5 mm junction fillet; same nominal material and loaded faces."""
import sys,json
import numpy as np
import gmsh
from refine_local_fixture import *
radius=.0015
# Frozen exact construction edge IDs verified geometrically: top rib/boss circular intersection
# arcs and 8 vertical web/boss lines. No change to base underside or load annulus.
edges=[41,44,47,50,53,42,43,45,46,48,49,51,52]
local_levels=[.0017,.0011]
def rounded(name,p,step=None,geom_meta=None,unit_scale=1.0):
    def build(m):
        v=original_geometry(name,p,None,None,unit_scale)(m)
        o=m.model.occ; sc=unit_scale
        for e in edges:
            bb=np.array(o.getBoundingBox(1,e))/sc
            if abs(.5*(bb[0]+bb[3])-cx)>R+.002 or abs(.5*(bb[1]+bb[4])-cy)>R+.002 or abs(bb[5]-z)>1e-6:
                raise RuntimeError('unexpected junction CAD edge')
        out=o.fillet([v],edges,[radius*sc]);o.synchronize()
        if len(out)!=1 or out[0][0]!=3:raise RuntimeError("missing single rounded solid")
        v=out[0][1]
        if geom_meta is not None:
            geom_meta['occ_volume_m3']=float(o.getMass(3,v));geom_meta['occ_bounds']=list(o.getBoundingBox(3,v))
        if step is not None:m.write(str(step))
        if sc==1.:
            def callback(dim,tag,x,y,zz,lc):
                # All 8 corner neighborhoods plus a transition into the web/boss seam.
                d=np.sqrt(np.min(np.sum((corners-[x,y,zz])**2,axis=1)))
                return min(lc,global_h,local+.65*max(0.,d-.004))
            m.model.mesh.setSizeCallback(callback)
        return v
    return build
def setsize(name,val):
    if name=='Mesh.MeshSizeMin':val=local*.6
    original_set(name,val)
if __name__=='__main__':
    i=int(sys.argv[1]);local=local_levels[i];fold=dest.parent/'rounded_variant'/f'level_{i}';g.geometry=rounded;gmsh.option.setNumber=setsize
    try:
        m=g.solve(sector,p,global_h,fold,high_order_optimize=True)
        m.update({'variant':'different CAD: 1.5 mm fillet at 5 circular top junction segments and 8 vertical web/boss seams','fillet_radius_m':radius,'target_local_h_m':local,'same_original_geometry':False,'unchanged_boundary_conditions':True})
        (fold/'report.json').write_text(json.dumps(m,indent=2));print(json.dumps(m),flush=True)
        # Build CAD directly in mm; roundtrip independent volume check rather than scaling STEP spline.
        (fold/'part.step').rename(fold/'raw_unscaled_diagnostic.step')
        gmsh.initialize();gmsh.option.setNumber('General.Terminal',0);gmsh.model.add('physical_mm');rounded(sector,p,fold/'part.step',unit_scale=1000)(gmsh);gmsh.finalize()
        gmsh.initialize();gmsh.option.setNumber('General.Terminal',0);gmsh.model.add('audit');o=gmsh.model.occ;o.importShapes(str(fold/'part.step'));o.synchronize();solids=gmsh.model.getEntities(3);vol=sum(o.getMass(*d) for d in solids)*1e-9;gmsh.finalize()
        err=abs(vol-m['CAD_volume_m3'])/m['CAD_volume_m3']
        assert len(solids)==1 and err<1e-5
        (fold/'step_audit.json').write_text(json.dumps({'volume_m3':vol,'relative_volume_vs_native_FEM_CAD':err,'physical_units':'mm'},indent=2))
    except Exception as exc:
        fold.mkdir(parents=True,exist_ok=True)
        (fold/'failure.json').write_text(json.dumps({'reason':repr(exc),'local_h_m':local,'fillet_radius_m':radius}))
        raise
    finally:
        g.geometry=original_geometry;gmsh.option.setNumber=original_set
