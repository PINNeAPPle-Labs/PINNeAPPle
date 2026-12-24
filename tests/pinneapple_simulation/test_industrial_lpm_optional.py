"""Optional native hull-panel and elastoplastic coupon LPM registry extensions."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from pinneapple_neural.lpm_pipeline import DesignSpec

from examples.industrial_lpm import elastoplastic, ship
from examples.industrial_lpm.run import (
    CASES,
    PipelineConfig,
    archive_native,
    run_pipeline,
    verify_saved_run,
)


@pytest.mark.parametrize(("case_name", "module", "field"), [
    ("civil_hull_panel", ship, "von_mises"),
    ("elastoplastic_coupon", elastoplastic, "equivalent_plastic_strain"),
])
def test_registered_factory_metadata(case_name, module, field, tmp_path):
    assert CASES[case_name][:2] == (module.__name__.split(".")[-1], "attention")
    problem, simulate = module.make(case_name, tmp_path)
    assert problem.name == case_name and field in problem.field_names
    assert problem.geometry_params and problem.operating_params
    assert callable(simulate)


@pytest.mark.skipif(shutil.which("ccx") is None, reason="Actual CalculiX runtime required")
@pytest.mark.parametrize(("case_name", "module", "field"), [
    ("civil_hull_panel", ship, "von_mises"),
    ("elastoplastic_coupon", elastoplastic, "equivalent_plastic_strain"),
])
def test_one_native_optional_case(case_name, module, field, tmp_path):
    problem, simulate = module.make(case_name, tmp_path)
    def midpoint(params):
        return {k: (lo+hi)/2 for k, (lo, hi) in params.items()}
    spec = DesignSpec(midpoint(problem.geometry_params), midpoint(problem.operating_params),
                      0, "custom-0000000")
    case = simulate(spec)
    design = case.design(problem)
    assert case.spec == spec and design.query.shape[1] == 3
    assert np.isfinite(case.target).all()
    assert np.all(case.target[:, problem.field_names.index(field)] >= 0.)
    artifact = archive_native(tmp_path, spec.label, spec)
    assert "provenance.json" in artifact["files"] and len(artifact["files"]) > 1


def _toy_factory(case_name, native_dir):
    """Test-only analytical callback: check mandatory gates, not engineering accuracy."""
    import pinneapple as pp

    problem = pp.lpm.problem(
        case_name, dim=2, fields={"equivalent_plastic_strain": "1", "von_mises": "Pa"},
        geometry_params={"L": (.7, 1.3)}, operating_params={"q": (1., 2.)},
        field_scale=(.02, 1.e6), characteristic_length_m=1.,
        reference={"name": "test-only", "implements": "analytical fixture",
                   "provenance": "test fixture, no native claim", "licence": "test-only"},
    )

    def simulate(spec):
        L, q = spec.geometry["L"], spec.operating["q"]
        e = np.linspace(.05, .95, 5)
        z, o = np.zeros_like(e), np.ones_like(e)
        points = np.concatenate([np.c_[z,e], np.c_[o,e], np.c_[e,z], np.c_[e,o]])*L
        normals = np.repeat([[-1.,0.],[1.,0.],[0.,-1.],[0.,1.]], len(e), axis=0)
        query = np.c_[e,e]*L
        target = np.c_[q*query[:,0]*.01, q*query[:,0]*1.e6]
        raw = native_dir/spec.label
        raw.mkdir()
        np.savez(raw/"test_arrays.npz", query=query, target=target)
        (raw/"provenance.json").write_text('{"test_only": true}')
        return pp.lpm.case(spec, points=points, normals=normals, query=query, target=target)

    return problem, simulate


def test_mandatory_optional_domains_in_common_verification(tmp_path):
    # Test fixture only, exercise the actual runner and verify that optional
    # fields are covered automatically, not via a manually invoked helper.
    output = tmp_path/"fixture"
    result = run_pipeline("fixture", PipelineConfig(geometries=6,conditions=1,epochs=1,
                          width=16,ensemble_heads=2), output, factory=_toy_factory)
    report = json.loads((output/"locked_veriphysics.json").read_text())
    for row in report["locked_case_reports"]:
        assert {"equivalent_plastic_strain.physical_domain", "von_mises.physical_domain"} <= {
            c["check_id"] for c in row["checks"]}
    row = result["locked_predictions"][0]
    p = output/row["npz"]
    with np.load(p, allow_pickle=False) as data:
        changed = {k: data[k] for k in data.files}
    # Intentionally invalid test-fixture predictions, not native labels:
    # preserve target/fitted checkpoint, verify fail-closed field-domain test.
    changed["prediction"][:, 0] = -.1
    changed["prediction"][:, 1] = -1.
    np.savez(p, **changed)
    report = verify_saved_run(output)
    checks = next(c["checks"] for c in report["locked_case_reports"] if c["label"] == row["label"])
    for check in ("equivalent_plastic_strain.physical_domain", "von_mises.physical_domain"):
        assert next(c for c in checks if c["check_id"] == check)["status"] == "failed"
    assert report["verdict"] == "REJECT" and report["production_approved"] is False
