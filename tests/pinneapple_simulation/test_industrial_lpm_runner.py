"""Pipeline orchestration tests with a deliberately analytical test-only callback.

These do not claim any native solver did work. Native callback campaigns are
separately run on the real engines.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from examples.industrial_lpm.run import (
    PipelineConfig,
    archive_native,
    audit_split,
    run_pipeline,
    thermal_envelope,
    verification_decision,
    verify_saved_run,
)


@pytest.mark.parametrize("kwargs", [
    {"geometries": 2},
    {"holdout_fraction": .1},
    {"locked_fraction": .01},
    {"width": 31},
    {"conditions": True},
    {"architecture": "unknown"},
    {"ensemble_heads": 1},
])
def test_invalid_predeclared_config(kwargs):
    with pytest.raises(ValueError):
        PipelineConfig(**kwargs)


@pytest.mark.parametrize(("statuses", "expected"), [
    (["passed", "failed"], "REJECT"),
    (["passed", "not run"], "REVIEW"),
    ([], "REVIEW"),
    (["passed"], "REVIEW"),
])
def test_verification_never_auto_approves(statuses, expected):
    assert verification_decision(statuses) == expected


def test_fixed_thermal_envelope_detects_reference_or_model_failure():
    o = {"cold_inlet_k": 290., "hot_inlet_k": 320.}
    # Slack = 1 K was declared on native admission before any fit.
    good = thermal_envelope("exchanger_cht", o, [289.2, 320.1], [290., 320.])
    assert good["status"] == "passed"
    bad = thermal_envelope("exchanger_cht", o, [287., 322.], [290., 320.])
    assert bad["status"] == "failed" and bad["prediction_violating_points"] == 2
    bad_ref = thermal_envelope("exchanger_cht", o, [290., 320.], [288., 320.])
    assert bad_ref["status"] == "failed" and bad_ref["reference_violating_points"] == 1
    wall = thermal_envelope("furnace_wall", {"cold_bulk_k": 300., "hot_bulk_k": 1500.},
                            [297.9, 1500.], [300., 1500.])
    assert wall["status"] == "failed" and wall["tolerance"] == 2.


def test_split_group_audit_catches_leakage():
    manifest = {"designs": [{"label": str(n), "geometry_id": n//2} for n in range(6)]}
    view = {"designs": [{"label": str(n), "geometry_id": n//2,
                         "split": ("train", "validation", "locked")[n//2]} for n in range(6)]}
    accepted = audit_split(manifest, view)
    assert accepted["geometry_count"] == {"train": 1, "validation": 1, "locked": 1}
    view["designs"][1]["split"] = "locked"
    with pytest.raises(ValueError, match="leakage"):
        audit_split(manifest, view)


def test_native_archive_requires_actual_artifact(tmp_path):
    import pinneapple as pp
    case = pp.lpm.case(points=[[0., 0.]], normals=[[1., 0.]], geometry={"L": 1.},
                       operating={"q": 2.}, geometry_id=0)
    native = tmp_path/"custom-0000000"
    native.mkdir()
    (native/"provenance.json").write_text('{"test_only": true}')
    with pytest.raises(ValueError, match="no native numerical"):
        archive_native(tmp_path, native.name, case.spec)


def _test_factory(case_name, native_dir):
    import pinneapple as pp

    problem = pp.lpm.problem(
        case_name, dim=2, fields={"u": "1"}, geometry_params={"L": (.7, 1.3)},
        operating_params={"q": (1., 2.)}, field_scale=(2.,), characteristic_length_m=1.,
        reference={"name": "test-only function", "implements": "analytical test fixture",
                   "provenance": "runner test, not engineering simulation", "licence": "test-only"},
        tolerance=.5,
    )

    def simulate(spec):
        L, q = spec.geometry["L"], spec.operating["q"]
        edge = np.linspace(.05, .95, 8)
        z, o = np.zeros_like(edge), np.ones_like(edge)
        points = np.concatenate([np.c_[z, edge], np.c_[o, edge],
                                 np.c_[edge, z], np.c_[edge, o]])*L
        normals = np.repeat([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]], 8, axis=0)
        x, y = np.meshgrid(np.linspace(.1, .9, 5)*L, np.linspace(.1, .9, 5)*L)
        query = np.c_[x.ravel(), y.ravel()]
        target = (q*query[:, :1]+.1)
        raw = Path(native_dir)/spec.label
        raw.mkdir()
        np.savez(raw/"test_fixture.npz", query=query, field=target)
        (raw/"provenance.json").write_text('{"test_only": true, "source": "analytical fixture"}')
        return pp.lpm.case(spec, points=points, normals=normals, query=query, target=target)

    return problem, simulate


def test_real_lpm_lifecycle_on_test_fixture(tmp_path):
    # Test the public LPM API, actual learner, saved model, reload and split,
    # with deliberately simple synthetic analytical input (no solver claim).
    output = tmp_path/"research"
    result = run_pipeline("fixture", PipelineConfig(geometries=6, conditions=1, epochs=2,
                         width=16, architecture="attention", ensemble_heads=2),
                         output, factory=_test_factory)
    assert result["production_approved"] is False
    assert result["dataset"]["designs"] == 6
    assert result["split"]["geometry_count"] == {"train": 3, "validation": 1, "locked": 2}
    assert len(result["locked_predictions"]) == 2
    assert (output/"model"/"model.pt").is_file()
    evidence = json.loads((output/"model"/"industrial_veriphysics.json").read_text())
    report = json.loads((output/"locked_veriphysics.json").read_text())
    status = json.loads((output/"pipeline_status.json").read_text())
    assert evidence["verdict"] == report["verdict"] == status["verification"]
    assert report["production_approved"] is False and report["required_checks_not_run"] == 3
    assert set(report["field_metrics"]) == {"u"}
    assert result["locked_veriphysics"]["verdict"] == report["verdict"]
    card = json.loads((output/"model"/"card.json").read_text())
    assert card["locked_test"]["used_for_selection"] is False
    for row in result["locked_predictions"]:
        with np.load(output/row["npz"], allow_pickle=False) as data:
            assert data["prediction"].shape == data["target"].shape
            assert np.isfinite(data["prediction"]).all()
    # For existing artifacts, a missing OOD report is "not run" rather than
    # silently assuming in-domain. An explicit flagged geometry fails.
    missing = verify_saved_run(output, prediction_reports=[])
    assert all(x["checks"][0]["status"] == "not run" for x in missing["locked_case_reports"])
    flags = [{"label": row["label"], "ood": True} for row in result["locked_predictions"]]
    flagged = verify_saved_run(output, prediction_reports=flags)
    assert flagged["verdict"] == "REJECT"
    assert all(x["checks"][0]["status"] == "failed" for x in flagged["locked_case_reports"])
    # A modified target is never accepted as a new ground truth.
    locked_file = output/result["locked_predictions"][0]["npz"]
    with np.load(locked_file, allow_pickle=False) as data:
        modified = {k: data[k] for k in data.files}
    modified["target"] = modified["target"]+1.
    np.savez(locked_file, **modified)
    with pytest.raises(ValueError, match="target changed"):
        verify_saved_run(output)
    with pytest.raises(FileExistsError):
        run_pipeline("fixture", PipelineConfig(), output, factory=_test_factory)


def test_failed_native_callback_cannot_fit(tmp_path):
    def factory(name, native_dir):
        problem, _ = _test_factory(name, native_dir)

        def fail(_):
            raise RuntimeError("fixture native failure")

        return problem, fail

    out = tmp_path/"failed"
    with pytest.raises(RuntimeError, match="fixture native failure"):
        run_pipeline("fixture", PipelineConfig(), out, factory=factory)
    state = json.loads((out/"pipeline_status.json").read_text())
    assert state["stage"] == "native_generation" and state["state"] == "failed"
    assert not (out/"model"/"model.pt").exists()


def test_research_and_large_profiles_cover_every_registered_case():
    from examples.industrial_lpm import campaign_profiles, run

    assert set(campaign_profiles.CASE_BUDGETS) == set(run.CASES)
    for name in run.CASES:
        for profile in ("research", "large"):
            config = PipelineConfig(**campaign_profiles.profile_parameters(name, profile))
            plan = campaign_profiles.plan_details(name, profile, config)
            assert plan["state"] == "plan_only" and plan["production_approved"] is False
            assert plan["native_designs"] >= 384
            assert sum(plan["geometry_groups"].values()) == config.geometries
            assert min(plan["geometry_groups"].values()) >= 12
            assert config.epochs >= 300 and config.ensemble_heads >= 8
            assert sum(plan["native_design_counts"].values()) == plan["native_designs"]
            assert plan["configuration"]["code"] >= 32
            assert plan["configuration"]["attention_layers"] >= 2


def test_generate_only_then_fit_existing_keeps_native_bytes_and_config(tmp_path):
    from examples.industrial_lpm.run import fit_existing_run

    path = tmp_path/"staged"
    config = PipelineConfig(geometries=6, conditions=1, epochs=2, width=16, code=16,
                            architecture="attention", ensemble_heads=2)
    initial=run_pipeline("fixture",config,path,factory=_test_factory,generate_only=True)
    assert initial["state"] == "dataset_ready"
    # Simulate callback must never be invoked by the staged fit.
    def reconstruct(case, native_dir):
        problem, callback = _test_factory(case, native_dir)
        def forbidden(spec):
            raise AssertionError(f"fit-existing reran native case {spec.label}")
        return problem, forbidden
    native_bytes=(path/"native_manifest.json").read_bytes()
    config_bytes=(path/"configuration.json").read_bytes()
    # Reject even an innocuous config mutation prior to fitting.
    (path/"configuration.json").write_bytes(config_bytes+b"\n")
    with pytest.raises(ValueError,match="configuration.json hash"):
        fit_existing_run(path,factory=reconstruct)
    (path/"configuration.json").write_bytes(config_bytes)
    result=fit_existing_run(path,factory=reconstruct)
    assert result["state"] == "research_measured"
    assert (path/"native_manifest.json").read_bytes() == native_bytes
    assert (path/"configuration.json").read_bytes() == config_bytes
    with pytest.raises(ValueError,match="unfitted"):
        fit_existing_run(path,factory=reconstruct)
