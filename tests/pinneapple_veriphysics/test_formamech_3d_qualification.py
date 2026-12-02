import pytest
from pinneapple_veriphysics.formamech_3d_qualification import (
    conformal_radius, mesh_convergence, experimental_gate, qualify_cases,
    deployment_receipt, require_deployment,
)


def test_conformal_finite_sample():
    assert conformal_radius(range(1, 10), .1) == 9
    with pytest.raises(ValueError):
        conformal_radius([1, 2], .1)


def test_mesh_refinement():
    def solve(h):
        return {"converged": True, "min_det_f": 1., "qois": [10+h*h]}
    assert mesh_convergence(solve, [.2,.1,.05], tolerance=.01)["passed"]
    assert not mesh_convergence(solve, [2,1,.5], tolerance=.01)["passed"]


def test_experimental():
    assert experimental_gate([10], [10.1], [.2], max_normalized_error=2)["passed"]
    assert not experimental_gate([10], [11], [.2], max_normalized_error=2)["passed"]


def test_qualification_rejects_bad_case():
    def case(i, e):
        return {"case_id": str(i), "displacement_rel_l2_error": e,
                "peak_von_mises_rel_error": e, "min_det_f": 1.}
    cal = [case(i,.01) for i in range(9)]
    holdout = [case(10,.01),case(11,.5)]
    result = qualify_cases(["train"],cal,holdout,displacement_tol=.05,stress_tol=.05)
    assert not result["report"]["ok"]
    with pytest.raises(ValueError):
        qualify_cases(["0"],cal,holdout,displacement_tol=.05,stress_tol=.05)


def test_deployment_requires_experiment_and_unchanged_bundle(tmp_path):
    for name in ("bundle3d.json","mesh3d.json","weights.safetensors"):
        (tmp_path/name).write_bytes(b"test")
    args = (tmp_path, {"report":{"ok":True}}, {"passed":True}, {"ok":True})
    receipt = deployment_receipt(*args)
    with pytest.raises(PermissionError):
        require_deployment(tmp_path,receipt)
    receipt = deployment_receipt(*args, experimental={"passed":True})
    require_deployment(tmp_path,receipt)
    (tmp_path/"weights.safetensors").write_bytes(b"changed")
    with pytest.raises(PermissionError):
        require_deployment(tmp_path,receipt)
