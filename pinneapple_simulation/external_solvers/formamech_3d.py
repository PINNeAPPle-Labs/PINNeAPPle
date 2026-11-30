"""Fixed-solid TET10 CAD, dual FEM and held-out 3D operator workflow."""
from pathlib import Path
from dataclasses import replace
import json
import math


def run_3d(step, output, *, mesh_size_mm, material, clamped_face_tags,
           loaded_face_tags, lifting, train_cases, holdout_cases,
           displacement_tol, stress_tol, parity_tol,
           operator_config=None, training_config=None):
    """Train on explicit cases and qualify with cold dual-backend FEM.

    Both backends share upstream constitutive kernels. This is discrete
    numerical verification, not independent experimental validation.
    """
    import numpy as np
    from piginot.cad.importing_3d import import_cad_3d
    from piginot.geometry.mesh3d import CellType3D
    from piginot.fem.backend_3d import (DirichletBC3D, FemRequest3D,
        TorchFemBackend3D, ScikitFemBackend3D)
    from piginot.training.energy_engine_3d import (train_surface_3d_operator,
        qualify_3d_bundle, save_surface_3d_bundle)
    from pinneapple_veriphysics.surrogate_gates import SurrogateGateReport, SurrogateGateResult
    train_cases, holdout_cases = tuple(train_cases), tuple(holdout_cases)
    if not train_cases or not holdout_cases:
        raise ValueError("Nonempty training and holdout required")
    for t in (mesh_size_mm, displacement_tol, stress_tol, parity_tol):
        if not math.isfinite(t) or t <= 0:
            raise ValueError("Positive finite mesh size and tolerances required")
    cases = train_cases + holdout_cases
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
    def solve(case, solver):
        req = FemRequest3D(request_id=case.case_id, mesh=mesh, material=material,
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
    for c in holdout_cases:
        a, b = solve(c, torch_solver), solve(c, scikit_solver)
        gate(c.case_id+"/dual_fem_u", float(np.linalg.norm(a.nodal_displacement-b.nodal_displacement)/
             max(np.linalg.norm(b.nodal_displacement), 1e-12)), parity_tol)
        gate(c.case_id+"/dual_fem_vm", abs(a.peak_von_mises_mpa-b.peak_von_mises_mpa)/
             max(abs(b.peak_von_mises_mpa),1e-12), parity_tol)
        refs.append(replace(c, fem_result=b))
    result = qualify_3d_bundle(bundle, refs, backend=scikit_solver,
        max_mean_displacement_rel_l2=displacement_tol, max_mean_peak_vm_rel_error=stress_tol)
    # Upstream qualification uses means; require each individual case as well.
    # Do not promote automatically: preserve candidate and evidence separately.
    (root/"upstream-qualification.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (root/"veriphysics.json").write_text(json.dumps(report.to_dict(), indent=2, allow_nan=False))
    return {"candidate": str(root/"candidate"), "dual_fem_passed": report.ok,
            "upstream_qualification": result, "deployment_status": "NOT_APPROVED"}
