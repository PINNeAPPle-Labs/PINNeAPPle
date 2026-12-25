import json
from copy import deepcopy

import pytest

import pinneapple as pp
from pinneapple_analysis.trust.trust_report import TrustReport, checagem_erro_relativo
from pinneapple_veriphysics.check_record import CheckReport, CheckResult
from pinneapple_veriphysics.remediation import RemediationBudget, RemediationContext, advise
from pinneapple_veriphysics.surrogate_gates import SurrogateGateReport, SurrogateGateResult
from pinneapple_veriphysics.verify import Check, Report


def test_public_api_and_deterministic_reports():
    raw = {
        "verdict": "REJECT",
        "gates": [
            {"check_id": "pressure_pa.accuracy", "passed": False, "value": 0.75, "tolerance": 0.15}
        ],
    }
    original = deepcopy(raw)
    context = RemediationContext(train_geometry_groups=14, conditions_per_geometry=2, epochs=80)
    result = pp.veriphysics.advise(raw, context=context)
    assert raw == original and result.original_verdict == "REJECT"
    assert result.to_dict() == advise(raw, context=context).to_dict()
    d = result.diagnostics[0]
    assert d["field"] == "pressure_pa" and d["margin_to_threshold"] == pytest.approx(-0.6)
    assert d["value_to_threshold_ratio"] == pytest.approx(5)
    assert d["comparison_direction"] == "upper"
    pilot = next(x for x in result.plan if x["id"] == "group_budget_pilot")
    assert pilot["budget"]["new_training_geometry_groups"] == 14
    assert pilot["budget"]["new_native_designs"] == 36
    assert pilot["budget"]["kind"] == "bounded_development_pilot"
    assert result.training_diagnostic["additional_epochs"] is None
    assert "acceptance" in result.render()
    json.dumps(result.to_dict(), allow_nan=False)


def test_locked_group_prioritizes_native_and_missing_physics():
    raw = {
        "verdict": "REJECT",
        "locked_case_reports": [
            {
                "label": "geometry-locked-3",
                "checks": [
                    {
                        "check_id": "temperature_k.accuracy",
                        "status": "passed",
                        "value": 0.04,
                        "tolerance": 0.15,
                    },
                    {
                        "check_id": "pressure_loss_pa.accuracy",
                        "status": "failed",
                        "value": 0.75,
                        "tolerance": 0.15,
                    },
                    {
                        "check_id": "native_reference.energy_balance",
                        "status": "failed",
                        "value": 0.02,
                        "tolerance": 0.01,
                    },
                ],
            }
        ],
        "required_independent_checks": [
            {"check_id": "surrogate_conservation_boundary_residual_locked", "status": "not run"}
        ],
        "field_metrics": {
            "pressure_loss_pa": {
                "relative_l2": 0.75,
                "constant_baseline_relative_l2": 0.8,
                "rmse": 12.0,
            }
        },
    }
    a = advise(
        raw,
        context={
            "domain": "civil heat exchanger",
            "declared_equations": ("declared heat balance",),
            "declared_boundary_conditions": ("declared inlet",),
        },
    )
    assert len(a.diagnostics) == 3
    assert a.diagnostics[0]["stage"] == "native_reference"
    assert a.next_experiment["id"] == "native"
    plan = {p["id"]: p for p in a.plan}
    assert "native" in plan["accuracy"]["blocked_by"]
    assert "physical" in plan["group_budget_pilot"]["blocked_by"]
    assert plan["accuracy"]["fields"] == ["pressure_loss_pa"]
    assert plan["accuracy"]["field_comparisons"]["pressure_loss_pa"]["beats_baseline"]
    assert plan["physical"]["declared_equations_to_check"] == ["declared heat balance"]
    assert a.diagnostics[-1]["group"] == "geometry-locked-3"


def test_report_formats_preserve_legacy_and_not_applicable():
    s = SurrogateGateReport(
        model="civil test",
        field="temperature",
        results=[
            SurrogateGateResult("accuracy", False, 0.2, 0.1),
            SurrogateGateResult("residual", None, detail="operator absent"),
        ],
    )
    before = s.to_dict()
    assert s.to_dict(include_remediation=True)["remediation"]["original_verdict"] is False
    assert s.to_dict() == before and not s.ok
    c = CheckReport.of("civil test", [CheckResult("constitutive_relative", "fail", 0.2, 0.1)])
    assert c.remediation().original_verdict == "fail"
    assert (
        c.to_dict(include_remediation=True)["remediation"]["diagnostics"][0]["stage"]
        == "verification"
    )
    stage = Report(
        "geometry",
        [Check("axes", "not applicable"), Check("nodes", "failed", detail="missing points")],
    )
    assert len(stage.remediation().diagnostics) == 1
    assert stage.remediation().diagnostics[0]["stage"] == "geometry"
    assert stage.to_dict(include_remediation=True)["ok"] is False
    tr = TrustReport(
        [
            checagem_erro_relativo(
                "held-out pressure within the zoo acceptance limit", 0.4, 0.1, critica=True
            )
        ]
    )
    assert tr.decisao == "REJECT"
    assert tr.remediation().diagnostics[0]["threshold"] == 0.1
    assert tr.to_dict(include_remediation=True)["decisao"] == "REJECT"
    assert "VeriPhysics remediation" in tr.to_markdown()


def curve(train, validation, split="development"):
    return tuple(
        {
            "epoch": e,
            "train_error": t,
            "validation_error": v,
            "metric": "relative_l2",
            "protocol_id": "development-v1",
            "split": split,
            "comparable": True,
        }
        for e, t, v in zip((20, 40, 80), train, validation, strict=True)
    )


def test_learning_evidence_overfit_plateau_and_bounded_more():
    raw = {
        "verdict": "REJECT",
        "gates": [{"check_id": "accuracy", "passed": False, "value": 0.2, "tolerance": 0.1}],
    }
    improving = advise(
        raw,
        context={"learning_curve": curve((0.6, 0.4, 0.2), (0.7, 0.5, 0.3))},
        budget=RemediationBudget(max_additional_epochs=12, max_new_geometry_groups=5),
    )
    assert improving.training_diagnostic["status"] == "still_improving"
    assert improving.training_diagnostic["additional_epochs"] == 12
    assert (
        next(p for p in improving.plan if p["id"] == "training_budget_pilot")["budget"][
            "additional_epochs"
        ]
        == 12
    )
    group = next(p for p in improving.plan if p["id"] == "group_budget_pilot")["budget"]
    assert (
        group["new_training_geometry_groups"]
        + group["new_validation_geometry_groups"]
        + group["new_locked_geometry_groups"]
        <= 5
    )
    overfit = advise(raw, context={"learning_curve": curve((0.6, 0.4, 0.2), (0.3, 0.4, 0.5))})
    assert overfit.training_diagnostic["status"] == "overfit_signal"
    assert all(p["id"] != "training_budget_pilot" for p in overfit.plan)
    plateau = advise(raw, context={"learning_curve": curve((0.2, 0.2001, 0.2), (0.3, 0.299, 0.3))})
    assert plateau.training_diagnostic["status"] == "plateau_signal"
    locked = advise(
        raw, context={"learning_curve": curve((0.6, 0.4, 0.2), (0.7, 0.5, 0.3), "locked")}
    )
    assert locked.training_diagnostic["status"] == "insufficient_evidence"


def test_sample_evidence_and_no_guess():
    raw = {"gates": {"accuracy": {"status": "failed", "value": 0.5, "tolerance": 0.15}}}

    def points(errors):
        return tuple(
            {
                "geometry_groups": g,
                "validation_error": e,
                "metric": "relative_l2",
                "protocol_id": "dev-v1",
                "split": "development",
                "comparable": True,
            }
            for g, e in zip((4, 8, 16), errors, strict=True)
        )

    yes = advise(raw, context={"sample_curve": points((0.8, 0.6, 0.4))})
    assert yes.sample_diagnostic["status"] == "improving_signal"
    assert yes.sample_diagnostic["observed_fractional_improvement_range"] == pytest.approx(
        [0.25, 1 / 3]
    )
    no = advise(raw, context={"sample_curve": points((0.4, 0.41, 0.42))})
    assert no.sample_diagnostic["status"] == "no_consistent_gain"
    assert not any(p["id"] == "group_budget_pilot" for p in no.plan)
    unknown = advise(
        {"checks": [{"name": "new_metric", "status": "failed", "value": 0.1, "threshold": 0.2}]}
    )
    assert unknown.diagnostics[0]["category"] == "unknown"
    assert unknown.diagnostics[0]["margin_to_threshold"] is None
    assert unknown.next_experiment["id"] == "unknown"


def test_native_ref_violation_and_restricted_scope():
    report = {
        "verdict": "REJECT",
        "locked_case_reports": [
            {
                "label": "g1",
                "checks": [
                    {
                        "check_id": "temperature_k.engineering_envelope",
                        "status": "failed",
                        "value": 10.0,
                        "tolerance": 1.0,
                        "reference_violating_points": 2,
                    }
                ],
            }
        ],
    }
    result = advise(report)
    assert result.diagnostics[0]["stage"] == "native_reference"
    assert result.next_experiment["id"] == "native"
    restricted = advise(report, context={"domain": "missile targeting system"})
    assert restricted.restricted and not restricted.plan and not restricted.diagnostics
    assert restricted.original_verdict == "REJECT"
    assert "new_training_geometry_groups" not in restricted.render()
    direct = SurrogateGateReport(
        model="attack drone", results=[SurrogateGateResult("accuracy", False, 0.2, 0.1)]
    )
    assert direct.remediation().restricted


def test_card_context_and_explicit_no_retry():
    card = {
        "family": {"name": "civil thermal"},
        "split": {"n_train_geometries": 14, "n_holdout_geometries": 2},
        "dataset": {"n_geometries": 20, "n_designs": 1000, "conditions_per_geometry": 1},
        "training": {"epochs": 80, "loss_first": 1.0, "loss_last": 0.001},
    }
    ctx = pp.veriphysics.context_from_lpm_card(card)
    assert ctx.train_geometry_groups == 14 and ctx.locked_geometry_groups == 4
    assert not ctx.learning_curve
    with pytest.raises(ValueError):
        RemediationBudget(max_new_geometry_groups=-1)
    result = advise(
        {"verdict": "REJECT", "checks": [{"name": "accuracy", "status": "failed"}]},
        context=ctx,
        budget={"max_new_geometry_groups": 0, "max_additional_epochs": 0},
    )
    assert not any("budget_pilot" in p["id"] for p in result.plan)


def test_legacy_external_grade_codes_preserve_status_and_measured_residual_rows():
    raw = {
        "decision": "REJECT",
        "policy": {"reference_tol": .05, "critical": ["grade.reference", "grade.conditions", "grade.pde_residual"]},
        "checks": [
            {"code": "grade.reference", "status": "fail",
             "value": 1.0006852784387676, "detail": "relative L2 error 1.00e+00 on 401 reference points (allowed 0.05)"},
            {"code": "grade.conditions", "status": "fail",
             "value": [{"condition": "dirichlet x_min: u=0", "rel_rms": .1},
                       {"condition": "dirichlet x_max: u=0", "rel_rms": .2}]},
            {"code": "grade.pde_residual", "status": "fail",
             "value": [{"equation": "u_xx = f", "rel_rms": .53}]},
            {"code": "grade.applicability", "status": "inconclusive", "value": None,
             "detail": "the model declares no validity box"},
            {"code": "grade.robustness", "status": "fail", "value": 2.0},
        ],
    }
    original = deepcopy(raw)
    report = advise(raw)
    assert raw == original and report.original_verdict == "REJECT"
    diags = {d["check_id"]: d for d in report.diagnostics}
    assert set(diags) == {c["code"] for c in raw["checks"]}
    d = diags["grade.reference"]
    assert d["category"] == "accuracy" and d["recorded_status"] == "fail"
    assert d["value"] == raw["checks"][0]["value"] and d["field"] == ""
    assert d["threshold"] is None and d["margin_to_threshold"] is None
    # Legacy policy is not used as numeric evidence: explicit call tolerances
    # could differ, and rounded display prose is not a source of exact values.
    for key, i, expected in [("grade.conditions", 1, .2), ("grade.pde_residual", 2, .53)]:
        d = diags[key]
        assert d["category"] == "physical" and d["field"] == ""
        assert d["value"] == expected and d["recorded_value"] == raw["checks"][i]["value"]
        assert d["threshold"] is None and d["margin_to_threshold"] is None
    assert diags["grade.applicability"]["status"] == "not run"
    assert diags["grade.robustness"]["category"] == "process"
    assert diags["grade.robustness"]["severity"] == "review"
    assert diags["grade.reference"]["severity"] == "blocker"
    missing = advise({"decision": "REVIEW", "checks": [
        {"code": "grade.reference", "status": "inconclusive", "value": None}]})
    assert missing.diagnostics[0]["category"] == "reference"
    # A missing or malformed structured residual cannot be turned into a
    # spurious maximum or zero discrepancy.
    bad = advise({"decision": "REJECT", "checks": [
        {"code": "grade.conditions", "status": "fail",
         "value": [{"condition": "bad", "rel_rms": float("nan")}]}]})
    assert bad.diagnostics[0]["value"] is None
    json.dumps(bad.to_dict(), allow_nan=False)
