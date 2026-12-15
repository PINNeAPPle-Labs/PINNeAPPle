"""Fixed-solid TET10 CAD, dual FEM and held-out 3D operator workflow."""
import json
import math
from dataclasses import replace
from pathlib import Path


def run_3d(step, output, *, mesh_size_mm, material, clamped_face_tags,
           loaded_face_tags, lifting, train_cases, holdout_cases,
           displacement_tol, stress_tol, parity_tol,
           operator_config=None, training_config=None, calibration_cases=(),
           refinement_sizes=(), mesh_tol=0.02, signing_key=None,
           experiment_path=None, laboratory_key=None, experiment_tol=2.0,
           require_experiment=True, alpha=0.1, min_coverage=0.9):
    """Train on explicit cases and qualify with cold dual-backend FEM.

    Both backends share upstream constitutive kernels. This is discrete
    numerical verification, not independent experimental validation.
    """
    import numpy as np
    from piginot.cad.importing_3d import import_cad_3d
    from piginot.fem.backend_3d import (
        DirichletBC3D,
        FemRequest3D,
        ScikitFemBackend3D,
        TorchFemBackend3D,
    )
    from piginot.geometry.mesh3d import CellType3D
    from piginot.training.energy_engine_3d import (
        qualify_3d_bundle,
        save_surface_3d_bundle,
        train_surface_3d_operator,
    )

    from pinneapple_veriphysics.surrogate_gates import SurrogateGateReport, SurrogateGateResult
    train_cases, holdout_cases = tuple(train_cases), tuple(holdout_cases)
    if not train_cases or not holdout_cases:
        raise ValueError("Nonempty training and holdout required")
    for t in (mesh_size_mm, displacement_tol, stress_tol, parity_tol):
        if not math.isfinite(t) or t <= 0:
            raise ValueError("Positive finite mesh size and tolerances required")
    calibration_cases = tuple(calibration_cases)
    cases = train_cases + calibration_cases + holdout_cases
    ids = [c.case_id for c in cases]
    vectors = [tuple(c.parameter_vector) for c in cases]
    loads = [tuple(sorted((tuple(sorted(b.face_tags)), tuple(b.traction_mpa))
                          for b in c.traction_bcs)) for c in cases]
    if len(set(ids)) != len(ids) or len(set(vectors)) != len(vectors) or len(set(loads)) != len(loads):
        raise ValueError("Duplicate case identity, parameters or loads")
    if any(not v or not all(math.isfinite(x) for x in v) for v in vectors):
        raise ValueError("Invalid parameter vector")
    if len({len(v) for v in vectors}) != 1:
        raise ValueError("Inconsistent parameter dimensions")
    if any(c.fem_result is not None for c in cases):
        raise ValueError("Precomputed FEM results are not accepted")
    step = Path(step)
    if step.suffix.lower() not in {".step", ".stp"} or not step.is_file():
        raise ValueError("Existing STEP solid required")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    imported = import_cad_3d(step, mesh_size_mm=mesh_size_mm, element_type=CellType3D.TET10)
    mesh = imported.mesh
    clamp, loaded = tuple(clamped_face_tags), tuple(loaded_face_tags)
    if not clamp or not loaded or set(clamp)&set(loaded) or not set(clamp+loaded)<=set(mesh.semantic_face_tags):
        raise ValueError("Invalid explicit face tags")
    if any(not c.traction_bcs or any(not set(b.face_tags)<=set(loaded) for b in c.traction_bcs) for c in cases):
        raise ValueError("Invalid loaded faces")
    torch_solver, scikit_solver = TorchFemBackend3D(), ScikitFemBackend3D()
    report = SurrogateGateReport(model="FormaMech3D", field="displacement, von Mises")
    def gate(name, value, tol):
        report.results.append(SurrogateGateResult(name, math.isfinite(value) and value<=tol,
                                                 value, tol, "3D numerical comparison"))
    def solve(case, solver, active_mesh=mesh):
        req = FemRequest3D(request_id=case.case_id, mesh=active_mesh, material=material,
            dirichlet_bcs=(DirichletBC3D("clamp", clamp, ("x","y","z"), (0.,0.,0.)),),
            traction_bcs=case.traction_bcs, load_steps=3)
        res = solver.solve(req)
        if not res.converged or not math.isfinite(res.min_det_f) or res.min_det_f<=0:
            raise RuntimeError("FEM failed: "+case.case_id)
        if not np.isfinite(res.nodal_displacement).all() or not math.isfinite(res.peak_von_mises_mpa):
            raise RuntimeError("Nonfinite FEM result")
        return res
    anchors = [replace(c, fem_result=solve(c, torch_solver)) for c in train_cases]
    bundle = train_surface_3d_operator(mesh, material, clamped_face_tags=clamp,
        loaded_face_tags=loaded, lifting=lifting, train_cases=anchors,
        operator_config=operator_config, training_config=training_config)
    save_surface_3d_bundle(bundle, root/"candidate")
    refs = []
    for c in calibration_cases + holdout_cases:
        a, b = solve(c, torch_solver), solve(c, scikit_solver)
        gate(c.case_id+"/dual_fem_u", float(np.linalg.norm(a.nodal_displacement-b.nodal_displacement)/
             max(np.linalg.norm(b.nodal_displacement), 1e-12)), parity_tol)
        gate(c.case_id+"/dual_fem_vm", abs(a.peak_von_mises_mpa-b.peak_von_mises_mpa)/
             max(abs(b.peak_von_mises_mpa),1e-12), parity_tol)
        refs.append(replace(c, fem_result=b))
    result = qualify_3d_bundle(bundle, refs[len(calibration_cases):], backend=scikit_solver,
        max_mean_displacement_rel_l2=displacement_tol, max_mean_peak_vm_rel_error=stress_tol)
    (root/"upstream-qualification.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (root/"veriphysics.json").write_text(json.dumps(report.to_dict(), indent=2, allow_nan=False))
    if not calibration_cases or not refinement_sizes or signing_key is None:
        return {"candidate":str(root/"candidate"),"deployment_status":"NOT_APPROVED",
                "reason":"Calibration, refinement or signing key missing"}
    from pinneapple_veriphysics.formamech_3d_qualification import (
        bundle_digest,
        deployment_receipt,
        mesh_convergence,
        qualify_cases,
    )
    from pinneapple_veriphysics.formamech_evidence import load_experiment, sign_evidence
    cal = qualify_3d_bundle(bundle, refs[:len(calibration_cases)], backend=scikit_solver,
        max_mean_displacement_rel_l2=displacement_tol, max_mean_peak_vm_rel_error=stress_tol)
    qualification = qualify_cases([c.case_id for c in train_cases], cal["cases"], result["cases"],
        displacement_tol=displacement_tol, stress_tol=stress_tol, alpha=alpha, min_coverage=min_coverage)
    def refine(h):
        m = import_cad_3d(step, mesh_size_mm=h, element_type=CellType3D.TET10).mesh
        qois = []
        det = float("inf")
        for case in holdout_cases:
            res = solve(case, scikit_solver, m)
            qois.extend([res.max_displacement_mm, res.total_strain_energy_n_mm])
            det = min(det,res.min_det_f)
        return {"converged":True,"min_det_f":det,"qois":qois}
    refinement_sizes = tuple(refinement_sizes)
    if not math.isclose(refinement_sizes[-1],mesh_size_mm):
        raise ValueError("Finest refinement must match training mesh size")
    refinement = mesh_convergence(refine, refinement_sizes, tolerance=mesh_tol)
    candidate = root/"candidate"
    experiment = None
    if experiment_path is not None:
        experiment = load_experiment(experiment_path,laboratory_key,
            bundle_sha256=bundle_digest(candidate),threshold=experiment_tol)
    receipt = deployment_receipt(candidate,qualification,refinement,report.to_dict(),
        experiment,require_experiment=require_experiment)
    # Restrict serving to the exact evaluated load cases; no interpolation claim.
    evidence = {"receipt":receipt,"qualification":qualification,"refinement":refinement,
                "parity":report.to_dict(),"experiment":experiment,
                "calibration":cal,"holdout":result,
                "approved_cases":[{"parameters":list(c.parameter_vector),
                    "tractions":[b.document() for b in c.traction_bcs]} for c in holdout_cases]}
    signed = sign_evidence(evidence,signing_key)
    (root/"deployment.json").write_text(json.dumps(signed,indent=2,allow_nan=False))
    return {"candidate":str(candidate),"deployment_status":"APPROVED" if receipt["approved"] else "NOT_APPROVED",
            "evidence":str(root/"deployment.json")}


def predict_approved_3d(bundle_dir, case, evidence_path, signing_key, *, require_experiment=True):
    """Serve only authenticated, explicitly evaluated loads."""
    from piginot.training.energy_engine_3d import load_surface_3d_bundle, predict_3d_bundle

    from pinneapple_veriphysics.formamech_evidence import authorize
    doc = authorize(bundle_dir,json.loads(Path(evidence_path).read_text()),signing_key,
                    require_experiment=require_experiment)
    request = {"parameters":list(case.parameter_vector),
               "tractions":[b.document() for b in case.traction_bcs]}
    if request not in doc["approved_cases"] or case.fem_result is not None:
        raise PermissionError("Load not explicitly qualified")
    return predict_3d_bundle(load_surface_3d_bundle(bundle_dir),case,mode="fast")
