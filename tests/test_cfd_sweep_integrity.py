"""Civil CFD input, provenance and split regressions (synthetic fixtures, not CFD results)."""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pinneapple_simulation.pipelines.freecad_openfoam import Sweep
from pinneapple_simulation.pipelines.freecad_openfoam.post import validate_internal_fields
from pinneapple_simulation.pipelines.freecad_openfoam.studies import heated_pipe
from pinneapple_simulation.pipelines.freecad_openfoam.sweep import fit_surrogate, predict_screened


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_resume_rejects_changed_geometry_bc_and_resolution(tmp_path):
    spec = heated_pipe(8, backend="fake", procs=1)
    folder = tmp_path / "sweep"
    a = Sweep(spec, [{"Re": 80}], folder)
    a.save()
    assert Sweep.load(folder).pending() == ["c000"]
    original = (folder / "design.json").read_bytes()
    with pytest.raises(ValueError, match="identity"):
        Sweep(spec, [{"Re": 81}], folder).save()
    with pytest.raises(ValueError, match="identity"):
        Sweep(heated_pipe(12, backend="fake", procs=1), [{"Re": 80}], folder).save()
    assert (folder / "design.json").read_bytes() == original


def test_legacy_and_unsealed_terminal_fail_closed(tmp_path):
    spec = heated_pipe(8, backend="fake", procs=1)
    sweep = Sweep(spec, [{}], tmp_path)
    result = tmp_path / "cases" / "c000"
    result.mkdir(parents=True)
    (result / "run.json").write_text('{"state":"passed"}')
    with pytest.raises(ValueError, match="legacy"):
        sweep.save()
    (result / "run.json").unlink()
    sweep.save()
    (result / "run.json").write_text('{"state":"passed"}')
    with pytest.raises(ValueError, match="evidence"):
        sweep.table()


def _rows():
    """Analytic fixture, not field evidence: 12 independent geometry IDs × 2 conditions."""
    rows = []
    for i in range(12):
        for j in range(2):
            key = f"{i}:{j}"
            d, speed = .010 + i * .001, .003 + j * .001
            rows.append(dict(id=key, state="passed", geometry_group=f"g{i}",
                             case_sha256=_sha(key), evidence_sha256=_sha("fixture:" + key),
                             evidence_status="integrity_checked", diameter=d, speed=speed,
                             dp_pa=32 * .001 * speed / d**2))
    return rows


def test_fit_geometry_disjoint_and_ood_rejects():
    rows = _rows()
    rows.append(dict(rows[0], state="rejected", dp_pa=9e9))
    fit = fit_surrogate(rows, ["diameter", "speed"], ["dp_pa"], methods=["ridge"], budget=1)
    assert fit.data.n == 24
    assert fit.data.meta["excluded_rows"] == 1
    sets = [set(fit.data.groups[getattr(fit.splits, key)])
            for key in ("train", "val", "test", "shift")]
    assert all(sets) and not any(a & b for i, a in enumerate(sets) for b in sets[i + 1:])
    pred = predict_screened(fit, {"diameter": [1.0], "speed": [.003]})
    assert pred["refused"] == 1 and pred["outputs"]["dp_pa"] == [None]
    assert pred["deployment_authorized"] is False
    assert fit.trust["deployment_authorized"] is False


@pytest.mark.parametrize("problem", ["missing_evidence", "duplicate", "nonfinite", "no_groups", "missing_group"])
def test_fit_fail_closed(problem):
    rows = _rows()
    if problem == "missing_evidence":
        rows[0].pop("evidence_status")
    elif problem == "duplicate":
        rows.append(dict(rows[0], case_sha256=_sha("other")))
    elif problem == "nonfinite":
        rows[0]["dp_pa"] = float("nan")
    elif problem == "no_groups":
        rows = [dict(r, geometry_group="g") for r in rows]
    else:
        rows[0].pop("geometry_group")
    with pytest.raises(ValueError):
        fit_surrogate(rows, ["diameter", "speed"], ["dp_pa"], methods=["ridge"])


def test_native_field_headers_and_conservation(tmp_path):
    dims = {"U": "0 1 -1 0 0 0 0", "p": "0 2 -2 0 0 0 0", "phi": "0 3 -1 0 0 0 0"}
    paths = {}
    for name, dim in dims.items():
        paths[name] = tmp_path / name
        paths[name].write_text(f"dimensions [{dim}];")
    fd = SimpleNamespace(files=paths, phi=(np.empty(0), np.array([-1.0, 1.0])),
                         patches=[{"name": "inlet", "nFaces": 1}, {"name": "outlet", "nFaces": 1}])
    fv = SimpleNamespace(nc=1, V=np.array([1.0]), Smag=np.ones(2), ni=0,
                         bvals=lambda *_: None, flux=lambda *args: np.concatenate(args[-1]),
                         sum_faces=lambda flux: np.array([flux.sum()]))
    res = SimpleNamespace(time=1., fv=fv, fd=fd, scalar=None,
                          U=np.ones((1, 3)), p=np.ones(1))
    kinds = {"inlet": "inlet", "outlet": "outlet"}
    assert validate_internal_fields(res, kinds)["native_cell_flux_l1_relative_error"] == 0
    paths["p"].write_text("dimensions [1 -1 -2 0 0 0 0];")  # actual Pa, not kinematic p
    with pytest.raises(ValueError, match="dimensions"):
        validate_internal_fields(res, kinds)
    paths["p"].write_text(f"dimensions [{dims['p']}];")
    fd.phi = None
    with pytest.raises(ValueError, match="native face flux"):
        validate_internal_fields(res, kinds)


def test_case_evidence_not_overwritten_on_stale_identity(tmp_path):
    sw = Sweep(heated_pipe(8, backend="fake", procs=1), [{"Re": 80}], tmp_path)
    sw.save()
    manifest = json.loads((tmp_path / "sweep_identity.json").read_text())
    assert manifest["cases"][0]["inputs"]["Pr"] == 2.0
    assert len(manifest["cases"][0]["geometry_group"]) == 64


def _native_log(name, steps, fields, residual):
    lines = ["Build : 1912", f"Exec : {name}", "Version: v1912"]
    for t in steps:
        lines += [f"Time = {t}"]
        lines += [f"PCG: Solving for {v}, Initial residual = {residual}, Final residual = 1e-13, No Iterations 2"
                  for v in fields]
    return "\n".join(lines + ["End", ""])


def test_scalar_time_and_residual_gate(tmp_path):
    from pinneapple_simulation.pipelines.freecad_openfoam.steps import validate_native_completion
    (tmp_path / "log.simpleFoam").write_text(_native_log("simpleFoam", [113, 114], ["Ux", "Uy", "Uz", "p"], 9e-7))
    scalar_log = tmp_path / "log.scalarTransport"
    scalar_log.write_text(_native_log("scalarTransportFoam", [133, 134], ["T"], 9e-8))
    snapshot, field_time = tmp_path / "flow_snapshot", tmp_path / "134"
    snapshot.mkdir()
    field_time.mkdir()
    (snapshot / "flow_time").write_text("114")
    for name in ("U", "p", "phi"):
        for d in (snapshot, field_time):
            (d / name).write_text(name)
    physics = {"solver": "simpleFoam", "residual_tol": 1e-6, "scalar": {"name": "T"}}
    with pytest.raises(ValueError, match="not the final native"):
        validate_native_completion(tmp_path, physics, 120)
    assert validate_native_completion(tmp_path, physics, 134)["native_scalar_final_time"] == 134
    (field_time / "U").write_text("tampered")
    with pytest.raises(ValueError, match="frozen flow"):
        validate_native_completion(tmp_path, physics, 134)
    scalar_log.write_text(_native_log("scalarTransportFoam", [133, 134], ["T"], 2e-6))
    with pytest.raises(ValueError, match="exceeds declared"):
        validate_native_completion(tmp_path, physics, 134)


def test_scalar_native_export_requires_exact_final_snapshot():
    from pinneapple_simulation.pipelines.freecad_openfoam.mesh import allrun_script
    run = allrun_script("simpleFoam", 1, scalar=True)
    assert "writeInterval 1;" in run and 'N=$((L + 20))' in run
    assert '[ -f "$N/T" ]' in run and 'flow_snapshot/flow_time' in run


def test_cfd_locked_qoi_accuracy_has_explicit_coordinates():
    from examples.cfd_civil_evidence.verify_surrogate import _Bundle
    from pinneapple_veriphysics.surrogate_gates import run_surrogate_gates

    cases = np.array([2, 8, 5])
    exact = np.array([1., 3., 2.])
    truth = _Bundle({"dp_pa": exact}, cases)
    prediction = _Bundle({"dp_pa": exact * 1.01}, cases)
    result = run_surrogate_gates(prediction, reference=truth, field="dp_pa", gates=("accuracy",))
    assert result.decision() == "APPROVED"
    assert result.get("accuracy").value == pytest.approx(.01)
    wrong = _Bundle({"dp_pa": exact}, cases[::-1])
    result = run_surrogate_gates(prediction, reference=wrong, field="dp_pa", gates=("accuracy",))
    assert result.decision() == "REVIEW" and result.get("accuracy").passed is None
    legacy = SimpleNamespace(manifest=truth.manifest, field_array=truth.field_array)
    result = run_surrogate_gates(prediction, reference=legacy, field="dp_pa", gates=("accuracy",))
    assert result.decision() == "REVIEW" and result.get("accuracy").passed is None
    with pytest.raises(ValueError, match="unique locked case"):
        _Bundle({"dp_pa": exact}, [2, 2, 5])
