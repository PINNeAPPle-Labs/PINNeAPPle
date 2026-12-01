"""Opt-in real CAD/FEM/operator smoke benchmark; no fabricated measurements."""
import argparse
import json
import secrets
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--epochs",type=int,default=10)
    args=p.parse_args()
    from piginot.cad.importing_3d import generate_3d_mounting_lug_step, import_cad_3d, classify_faces_by_bbox
    from piginot.geometry.mesh3d import CellType3D
    from piginot.contracts import MaterialSpec, Quantity, Unit
    from piginot.fem.backend_3d import TractionBC3D
    from piginot.training.energy_engine_3d import LoadCase3D, PlanarClampLifting3D, Surface3DTrainingConfig
    from pinneapple_simulation.external_solvers.formamech_3d import run_3d
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    step=generate_3d_mounting_lug_step(root/"lug.step")
    imported=import_cad_3d(step,mesh_size_mm=6.2,element_type=CellType3D.TET10)
    clamp=classify_faces_by_bbox(imported)["z_min"]
    bore=min([f for f in imported.faces if f.kind=="cylindrical" and f.centroid_mm[2]>10],key=lambda f:f.centroid_mm[2])
    loaded=(bore.name,)
    material=MaterialSpec(name="nh",model="compressible_neo_hookean",properties={
        "elastic_modulus":Quantity(15.,Unit.MPA).to_canonical(),
        "poisson_ratio":Quantity(.35,Unit.ONE).to_canonical()})
    def case(i):
        t=.3+.025*i
        return LoadCase3D(str(i),(t,), (TractionBC3D("load",loaded,(0.,0.,t)),))
    start=time.perf_counter()
    result=run_3d(step,root/"run",mesh_size_mm=6.2,material=material,
        clamped_face_tags=clamp,loaded_face_tags=loaded,
        lifting=PlanarClampLifting3D(axis="z",plane_coord=0.,extent_mm=23.,displacement_scale_mm=2.5),
        train_cases=[case(i) for i in (0,4,8,12,16)],
        calibration_cases=[case(i) for i in (1,2,3,5,6,7,9,10,11)],
        holdout_cases=[case(i) for i in (13,14,15)],
        displacement_tol=.1,stress_tol=.1,parity_tol=.02,
        refinement_sizes=(10.,8.,6.2),mesh_tol=.03,
        signing_key=secrets.token_bytes(32),require_experiment=False,
        training_config=Surface3DTrainingConfig(epochs=args.epochs))
    result["wall_time_s"]=time.perf_counter()-start
    result["scope"]="numerical smoke benchmark; ephemeral signing key"
    (root/"benchmark.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
