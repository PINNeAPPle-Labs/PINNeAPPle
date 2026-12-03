"""V -- the VeriPhysics transversal: one door, five stages, and one gate table instead of two.

The campaign's sentence is "o VeriPhysics deve atuar transversalmente em todas as etapas". What was true instead: the
package had the checks, the pipeline called them once (at the end of training), and the two tables that reported them
disagreed -- ``trust.point_gates`` said "not applicable" for the three physical gates because it waited for an
``identity_checks`` hook that none of the seventy families defines, while ``gates.surface_gates`` ran them for the
twelve that declare ``field_integral``/``field_boundaries``/``field_residual``.

These tests hold the two halves of the fix: ``verify(stage, artifact)`` exists for the five stages and fails closed,
and the trust table reports the card's recorded gates instead of contradicting them.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_data.schema import AxisSpec, Field, PhysicsDataBundle
from pinneapple_data.schema.models import ArrayRef, Mesh
from pinneapple_data.split_artifact import SplitArtifact
from pinneapple_veriphysics.verify import STAGES, Report, UnknownStage, verify, verify_all


def _bundle(unit: str = "m/s") -> PhysicsDataBundle:
    x = np.linspace(0.0, 1.0, 6)
    u = np.sin(x)
    return PhysicsDataBundle.from_arrays({"axis:x": x, "field:u": u},
                                         fields=[Field.from_array("u", u, unit=unit, axes=("x",))],
                                         axes=[AxisSpec("x", "m")], source="fixture", license="cc-by-4.0")


# ── the five stages ────────────────────────────────────────────────────────────────────────────────────────
def test_the_five_stages_are_named_and_anything_else_is_refused():
    assert STAGES == ("data", "geometry", "training", "evaluation", "publication")
    with pytest.raises(UnknownStage, match="no stage"):
        verify("validacao", _bundle())


def test_the_data_stage_checks_the_digest_and_the_units():
    report = verify("data", _bundle())
    assert report.ok, report.to_dict()
    assert {c.check_id for c in report.checks} == {"integrity", "units"}


def test_the_data_stage_fails_a_tampered_bundle(tmp_path):
    bundle = _bundle()
    bundle.save(tmp_path / "b.ppb")                          # the digest is filled when the bundle is written
    bundle.arrays["field:u"] = bundle.arrays["field:u"] + 1.0
    report = verify("data", bundle)
    assert report.ok is False
    assert report.failed[0].check_id == "integrity"
    with pytest.raises(ValueError, match="did not pass"):
        report.require()


def test_the_geometry_stage_knows_a_cloud_without_points_is_not_a_cloud():
    mesh = Mesh(kind="grid", dimension=1, axes=[AxisSpec("x", "m", data=ArrayRef(key="axis:x", shape=(6,),
                                                                                  dtype="float64"))])
    bundle = PhysicsDataBundle(manifest=_bundle().manifest.model_copy(update={"mesh": mesh}),
                               arrays=_bundle().arrays)
    assert verify("geometry", bundle).ok
    cloud = Mesh(kind="none")
    bare = PhysicsDataBundle(manifest=_bundle().manifest.model_copy(update={"mesh": cloud}), arrays=_bundle().arrays)
    assert verify("geometry", bare).ok, "a table bundle has no mesh and that is not a failure"


def test_the_training_stage_checks_the_split_and_the_normalizer_carriage():
    split = SplitArtifact.make(40, seed=1, digest="a" * 64)
    without = verify("training", split)
    assert [c.check_id for c in without.checks] == ["split", "normalization"]
    assert without.checks[1].status == "not run", "a split with no normalizer says so, and does not pass silently"
    assert without.ok is False

    fitted = SplitArtifact.make(40, seed=1, digest="a" * 64).fit_normalization({"x": np.arange(40.0)})
    assert verify("training", fitted).ok


def test_the_evaluation_stage_reports_the_card_gates_as_recorded():
    card = {"gates": {"accuracy": {"status": "passed", "value": 0.03, "tolerance": 0.05, "detail": "L2"},
                      "residual": {"status": "not applicable", "value": None, "tolerance": None, "detail": "no hook"}}}
    report = verify("evaluation", card)
    assert [c.status for c in report.checks] == ["passed", "not applicable"]
    assert report.ok is True, ("a family declaring it has no such physics is neutral; what is not a pass is 'not run', "
                               "which the next test holds")


def test_a_card_with_no_gates_is_not_run_rather_than_passed():
    report = verify("evaluation", {"family": {"name": "pp_fin"}})
    assert report.checks[0].status == "not run"
    assert report.ok is False


def test_the_publication_stage_refuses_noncommercial_data_in_a_commercial_model():
    card = {"licence": {"data": "cc-by-nc-4.0", "usage": "client-delivery"}}
    report = verify("publication", card)
    assert report.ok is False
    assert {c.check_id for c in report.failed} == {"usage"}
    ok = verify("publication", {"licence": {"data": "cc-by-4.0", "usage": "client-delivery"}})
    assert ok.failed == []


def test_the_publication_stage_reports_an_unsealed_evidence_as_not_run():
    report = verify("publication", {"licence": {"data": "cc-by-4.0", "usage": "internal-benchmark"}})
    ledger = next(c for c in report.checks if c.check_id == "ledger")
    assert ledger.status == "not run"
    sealed = verify("publication", {"licence": {"data": "cc-by-4.0", "usage": "internal-benchmark"},
                                    "evidence": {"ledger": "sha256:abc"}})
    assert next(c for c in sealed.checks if c.check_id == "ledger").status == "passed"


def test_all_five_stages_in_one_call():
    reports = verify_all({"data": _bundle(), "geometry": _bundle(), "training": SplitArtifact.make(4, seed=1)})
    assert set(reports) == {"data", "geometry", "training"}
    assert all(isinstance(report, Report) for report in reports.values())


# ── one gate table, not two ───────────────────────────────────────────────────────────────────────────────
def test_the_trust_table_reports_the_cards_gates_instead_of_contradicting_them():
    from pinneapple_neural.lpm_stages.trust import point_gates

    class Family:
        name = "pp_airfoil"
        tolerance = 0.05

    report = {"within_tolerance": True, "relative_l2": 0.03, "beats_baseline": True,
              "constant_field_baseline_relative_l2": 0.9, "n_holdout_designs": 14}
    evidence = {"conservation": {"status": "failed", "value": 0.31, "tolerance": 0.05, "detail": "cl 355% off"}}
    gates = point_gates(report, Family(), evidence=evidence)
    by_name = {gate["check"]: gate for gate in gates}
    assert by_name["conservation"]["status"] == "failed", "the card said failed and this table says failed"
    assert by_name["conservation"]["value"] == 0.31
    assert by_name["boundary"]["status"] == "not run" and by_name["boundary"]["status"] != "not applicable"


def test_without_evidence_the_three_gates_are_not_run_and_not_a_claim_about_the_family():
    from pinneapple_neural.lpm_stages.trust import point_gates

    class Family:
        name = "pp_fin"
        tolerance = 0.05

    report = {"within_tolerance": False, "relative_l2": 0.2, "beats_baseline": True,
              "constant_field_baseline_relative_l2": 0.9, "n_holdout_designs": 30}
    gates = {gate["check"]: gate for gate in point_gates(report, Family())}
    assert gates["accuracy"]["status"] == "failed"
    for name in ("conservation", "boundary", "residual"):
        assert gates[name]["status"] == "not run"
        assert "identity_checks" not in gates[name]["detail"], "the table no longer asks a hook nobody defines"
