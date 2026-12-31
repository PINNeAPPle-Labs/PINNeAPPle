"""Bounded surrogate-only query on freshly generated *same-family* CAD and P2 mesh.
No mechanics solve is performed; no actual reference stress is implied. The file
contains predicted field and uncertainty only, suitable for research screening.
"""
import argparse,json,time
from pathlib import Path
import numpy as np,gmsh,joblib
from fixture import BOUNDS,NAMES,build,TetMesh
from train_fixture import features,physical_scale

def query(params,out,bundle):
    params=np.asarray(params,float)
    if params.shape!=(9,) or not np.isfinite(params).all() or np.any(params<BOUNDS[:,0]) or np.any(params>BOUNDS[:,1]):raise ValueError('outside declared design/loading bounds: run new FEA and retrain')
    # Distance guard in scaled design space; no arbitrary CAD/topology input accepted.
    train=np.asarray(bundle['train_designs']);delta=(train-params)/(BOUNDS[:,1]-BOUNDS[:,0]);delta[:,7]=0
    near=float(np.min(np.linalg.norm(delta,axis=1)));limit=bundle.get('validated_nearest_design_distance_limit')
    if limit is None or near>limit:raise ValueError('outside demonstrated geometry-distance envelope: run FEA')
    t0=time.monotonic();meta,volume=build(params,out);cad_s=time.monotonic()-t0;t1=time.monotonic()
    gmsh.initialize(interruptible=False)
    try:
      gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',1);gmsh.option.setString('Geometry.OCCTargetUnit','MM');gmsh.model.add('fixture_query');gmsh.model.occ.importShapes(str(out/'design.step'));gmsh.model.occ.synchronize();gmsh.option.setNumber('Mesh.CharacteristicLengthMin',3.85);gmsh.option.setNumber('Mesh.CharacteristicLengthMax',7.);gmsh.option.setNumber('Mesh.ElementOrder',2);gmsh.option.setNumber('Mesh.HighOrderOptimize',1);gmsh.model.mesh.generate(3);gmsh.model.mesh.setOrder(2);tags,xyz,_=gmsh.model.mesh.getNodes();nodes=np.asarray(xyz).reshape(-1,3);et,_,en=gmsh.model.mesh.getElements(3);raw=np.array(en[list(et).index(11)]).reshape(-1,10);idx=np.argsort(tags);conn=idx[np.searchsorted(np.asarray(tags)[idx],raw)]
    finally:gmsh.finalize()
    mesh_s=time.monotonic()-t1;t2=time.monotonic();m=TetMesh(nodes,conn,2);ti,fi=m.boundary_faces();f=m.face_nodes(ti,fi);tri=np.concatenate([f[:,[0,3,5]],f[:,[3,1,4]],f[:,[5,4,2]],f[:,[3,4,5]]]);r={'params':dict(zip(NAMES,params.tolist())),'geometry_meta':meta};x=features(nodes,r);y=np.maximum(0,np.expm1(bundle['y_scaler'].inverse_transform(bundle['model'].predict(bundle['x_scaler'].transform(x))[:,None]).ravel()))*physical_scale(r)
    if not np.isfinite(y).all():raise ValueError('surrogate returned nonfinite predictions')
    q=bundle.get('geometry_conformal_halfwidth_mpa');np.savez_compressed(out/'predicted_fields.npz',nodes=nodes,elements=conn,triangles=tri,predicted_von_mises_mpa=y,lower_mpa=np.maximum(0,y-q) if q is not None else np.full_like(y,np.nan),upper_mpa=y+q if q is not None else np.full_like(y,np.nan));report={**r,'status':'SURROGATE_ONLY_RESEARCH','actual_fem_run':False,'nodes':len(nodes),'tet10':len(conn),'cad_volume_mm3':volume,'predicted_peak_mpa':float(y.max()),'nearest_train_design_distance':near,'distance_guard_limit':limit,'interval_halfwidth_mpa':q,'cad_seconds':cad_s,'mesh_seconds':mesh_s,'field_inference_and_postprocess_seconds':time.monotonic()-t2,'warning':'No actual mechanics solve, stress verification, or approval for this design.'};(out/'prediction_report.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--params',nargs=9,type=float,required=True);args=a.parse_args();print(json.dumps(query(args.params,args.out,joblib.load('surrogate.joblib')),indent=2))
