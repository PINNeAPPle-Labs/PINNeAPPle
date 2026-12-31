"""Export native metre-scale geometry as a true physical millimetre STEP and independently round-trip it."""
from pathlib import Path
import json,numpy as np,gmsh
from generate import ROOT,OUT,SECTORS,geometry
def export_step(name,p,out):
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal',0);gmsh.model.add('native_geometry')
        geom={}
        tag=geometry(name,p,None,geom,unit_scale=1000.)(gmsh)
        gmsh.model.occ.synchronize()
        gmsh.write(str(out))
        expected_volume=geom['occ_volume_m3']
    finally:gmsh.finalize()
    text=out.read_text(errors='ignore')
    if 'SI_UNIT(.MILLI.,.METRE.)' not in text:raise RuntimeError('Unexpected STEP length unit')
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal',0);gmsh.model.add('roundtrip')
        gmsh.option.setString('Geometry.OCCTargetUnit','MM')
        g=gmsh.model.occ.importShapes(str(out));gmsh.model.occ.synchronize()
        vols=[x for x in g if x[0]==3];assert len(vols)==1
        volume=float(gmsh.model.occ.getMass(*vols[0]));bounds=np.array(gmsh.model.occ.getBoundingBox(*vols[0]))
        expected_bounds=np.array(geom['occ_bounds'])
        rel=abs(volume-expected_volume)/expected_volume
        extent=bounds[3:]-bounds[:3];target=expected_bounds[3:]-expected_bounds[:3]
        err=float(np.max(np.abs(extent-target))/np.max(target))
        if rel>1e-5 or err>1e-5:raise RuntimeError(f'STEP roundtrip mismatch relative volume {rel}, bounds {err}')
        return {'length_unit':'mm','scale_from_native_metres':1000.,'imported_volume_mm3':volume,'expected_volume_mm3':expected_volume,'relative_volume_error':rel,
                'imported_extent_mm':extent.tolist(),'bounding_extent_relative_error':err,'connected_solids':len(vols)}
    finally:gmsh.finalize()
if __name__=='__main__':
    allrows=[]
    for name in SECTORS:
        for folder in sorted((OUT/name).glob('case_*')):
            if not (folder/'report.json').exists():continue
            report=json.loads((folder/'report.json').read_text());p=np.load(folder/'fields.npz')['parameters']
            if (folder/'part.step').exists() and not (folder/'raw_unscaled_diagnostic.step').exists():
                (folder/'part.step').rename(folder/'raw_unscaled_diagnostic.step')
            r=export_step(name,p,folder/'part.step'); r['relative_volume_vs_native_FEM_CAD']=abs(r['imported_volume_mm3']-report['CAD_volume_m3']*1e9)/(report['CAD_volume_m3']*1e9); assert r['relative_volume_vs_native_FEM_CAD']<1e-5; (folder/'step_audit.json').write_text(json.dumps(r,indent=2))
            report['STEP_unit_audit']=r;(folder/'report.json').write_text(json.dumps(report,indent=2))
            allrows.append({'sector':name,'case':folder.name,**r});print(name,folder.name,r['relative_volume_error'],r['imported_extent_mm'],flush=True)
        folder=ROOT/'refinement'/name
        if (folder/'report.json').exists():
            p=np.load(folder/'fields.npz')['parameters']
            if (folder/'part.step').exists() and not (folder/'raw_unscaled_diagnostic.step').exists():(folder/'part.step').rename(folder/'raw_unscaled_diagnostic.step')
            r=export_step(name,p,folder/'part.step');(folder/'step_audit.json').write_text(json.dumps(r,indent=2))
            report=json.loads((folder/'report.json').read_text());report['STEP_unit_audit']=r;(folder/'report.json').write_text(json.dumps(report,indent=2))
    (ROOT/'step_audit.json').write_text(json.dumps(allrows,indent=2))
