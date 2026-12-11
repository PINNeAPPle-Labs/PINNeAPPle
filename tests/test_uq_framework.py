"""The unified uncertainty framework: one prediction contract, measured coverage, cost, gate, verdict and record."""
import json

import numpy as np
import pytest

from pinneapple_analysis.uncertainty.framework import (
    METHODS,
    AleatoricMeanStdHead,
    UQAcceptance,
    UQAssessment,
    UQFramework,
    assess_uncertainty,
)
from pinneapple_analysis.uncertainty.heads import MeanStdHead
from pinneapple_analysis.uncertainty.recalibration import VarianceScaling


def f(x):
    return np.sin(2.0 * np.asarray(x, dtype=float)) + 0.2 * np.asarray(x, dtype=float)


class Callable:  # noqa: D401 - a numpy model, no attributes to speak of
    """A deterministic NumPy model (no torch), so the whole measurement path runs without a network."""

    def __init__(self, bias: float = 0.0):
        self.bias = float(bias)

    def __call__(self, X):
        X = np.asarray(X, dtype=float)
        return f(X) + self.bias


@pytest.fixture
def split():
    rng = np.random.default_rng(0)
    X_cal = rng.uniform(-1, 1, (800, 1))
    X_test = rng.uniform(-0.95, 0.95, (1000, 1))
    noise_cal = rng.normal(0.0, 0.1, X_cal.shape)
    noise_test = rng.normal(0.0, 0.1, X_test.shape)
    return {"X_cal": X_cal, "y_cal": f(X_cal) + noise_cal, "X_test": X_test, "y_test": f(X_test) + noise_test,
            "X_ref": rng.uniform(-1, 1, (800, 1))}


# ==================================================================================================== fitting
def test_methods_cover_the_estimators_the_package_offers():
    assert {"ensemble", "mc_dropout", "conformal", "gp", "aleatoric"} <= set(METHODS)


def test_unknown_method_is_refused(split):
    with pytest.raises(ValueError, match="method must be one of"):
        UQFramework.fit(model=Callable(), method="magic", X_cal=split["X_cal"], y_cal=split["y_cal"])


def test_ensemble_needs_members(split):
    with pytest.raises(ValueError, match="members"):
        UQFramework.fit(method="ensemble", X_cal=split["X_cal"], y_cal=split["y_cal"])


def test_conformal_records_its_quantile_and_guarantee(split):
    fw = UQFramework.fit(model=Callable(), method="conformal", X_cal=split["X_cal"], y_cal=split["y_cal"],
                         level=0.9)
    q = fw.fitted["conformal"]
    assert q["n_cal"] == 800 and q["guarantee"] is True and q["quantile"] > 0
    assert "exchangeable" in q["exchangeability"]


def test_short_calibration_reports_no_guarantee():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (5, 1))
    fw = UQFramework.fit(model=Callable(), method="conformal", X_cal=X, y_cal=f(X), level=0.99)
    assert fw.fitted["conformal"]["guarantee"] is False


# ================================================================================================= prediction
def test_prediction_contract_shapes_and_symmetry(split):
    fw = UQFramework.fit(method="ensemble", X_cal=split["X_cal"], y_cal=split["y_cal"],
                         members=[Callable(0.0), Callable(0.3), Callable(-0.3)])
    out = fw.predict(split["X_test"])
    assert out.n_cases == 1000
    assert out.value.shape == out.std.shape == out.lower.shape == out.upper.shape == (1000, 1)
    assert np.allclose(out.half_width, 0.5 * (out.upper - out.lower))
    assert np.allclose(out.std, out.half_width / 1.6448536, rtol=1e-6)       # z(0.90)
    assert np.all(out.lower <= out.value) and np.all(out.value <= out.upper)


def test_prediction_at_another_level_widens_the_interval(split):
    fw = UQFramework.fit(method="ensemble", X_cal=split["X_cal"], y_cal=split["y_cal"],
                         members=[Callable(0.0), Callable(0.3)])
    narrow, wide = fw.predict(split["X_test"], 0.5), fw.predict(split["X_test"], 0.99)
    assert np.all(wide.half_width > narrow.half_width)


def test_recalibration_factor_is_applied_to_the_width(split):
    fw = UQFramework.fit(method="ensemble", X_cal=split["X_cal"], y_cal=split["y_cal"],
                         members=[Callable(0.0), Callable(0.4)])
    base = fw.predict(split["X_test"]).half_width
    widened = UQFramework(head=fw.head, method="ensemble", level=fw.level,
                          recalibrator=VarianceScaling(factor=2.0)).predict(split["X_test"]).half_width
    assert np.allclose(widened, 2.0 * base)


def test_recalibration_on_the_calibration_split_is_recorded(split):
    fw = UQFramework.fit(method="ensemble", X_cal=split["X_cal"], y_cal=split["y_cal"],
                         members=[Callable(0.0), Callable(0.01)], recalibrate_width="variance")
    assert fw.fitted["recalibration"]["kind"] == "variance"
    assert "calibration_before_recalibration" in fw.fitted
    with pytest.raises(ValueError, match="recalibrate_width"):
        UQFramework.fit(method="ensemble", X_cal=split["X_cal"], y_cal=split["y_cal"],
                        members=[Callable(0.0), Callable(1.0)], recalibrate_width="magic")


# ================================================================================================= assessment
def test_assessment_measures_everything_it_reports(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         X_ref=split["X_ref"], level=0.9)
    a = fw.assess(split["X_test"], split["y_test"])
    assert isinstance(a, UQAssessment)
    cov = a.coverage
    assert cov["n_cases"] == 1000 and cov["nominal"] == pytest.approx(0.9)
    assert 0.0 <= cov["lower_bound"] <= cov["empirical_case"] <= 1.0
    assert cov["mean_width"] > 0 and len(cov["wilson_ci"]) == 2
    assert 0.0 <= a.calibration["ece"] <= 1.0 and np.isfinite(a.calibration["nll"])
    assert a.reliability["mae"] > 0 and a.reliability["mean_width"] > 0
    assert [row["level"] for row in a.by_level] == sorted(row["level"] for row in a.by_level)
    assert a.cost["n_calls"] == 1 and a.cost["unit"] == "model calls"
    assert a.ood is not None and a.ood["share_outside"] == 0.0


def test_the_level_curve_rises_with_the_level(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         level=0.9)
    rows = fw.assess(split["X_test"], split["y_test"]).by_level
    coverages = [r["coverage"] for r in rows]
    assert coverages == sorted(coverages)


def test_cost_counts_the_passes_of_the_method(split):
    ensemble = UQFramework.fit(method="ensemble", X_cal=split["X_cal"], y_cal=split["y_cal"],
                               members=[Callable(0.0), Callable(0.1), Callable(-0.1)])
    assert ensemble.assess(split["X_test"], split["y_test"]).cost["n_calls"] == 3
    # a head the framework cannot reach into is counted per head call, and the record says so
    counting = UQFramework(head=_CountingHead(ensemble.head), method="custom", level=0.9)
    cost = counting.assess(split["X_test"], split["y_test"]).cost
    assert cost["n_calls"] == 1 and cost["unit"] == "head evaluations"


class _CountingHead(MeanStdHead):
    def __init__(self, head):
        self.head, self.level, self.name = head, head.level, "custom"

    def mean_std(self, X):
        return self.head.mean_std(X)


def test_mismatched_targets_are_refused(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"])
    with pytest.raises(ValueError, match="y_test"):
        fw.assess(split["X_test"], split["y_test"][:10])


# ==================================================================================================== verdict
def test_a_well_calibrated_interval_is_accepted(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         level=0.9)
    a = fw.assess(split["X_test"], split["y_test"], acceptance=UQAcceptance(min_coverage=0.85))
    assert a.approved, a.verdict["reasons"]
    assert a.verdict["status"] == "accept" and a.verdict["coverage_bound"] >= 0.85


def test_a_narrow_interval_is_rejected_on_coverage(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         level=0.9)
    narrow = UQFramework(head=fw.head, method="conformal", level=0.9, recalibrator=VarianceScaling(factor=0.2))
    a = narrow.assess(split["X_test"], split["y_test"], acceptance=UQAcceptance(min_coverage=0.85))
    assert not a.approved
    assert "coverage lower confidence bound below requirement" in a.verdict["reasons"]
    assert a.coverage["lower_bound"] < 0.85


def test_a_wide_interval_is_rejected_on_width(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         level=0.9)
    wide = UQFramework(head=fw.head, method="conformal", level=0.9, recalibrator=VarianceScaling(factor=50.0))
    a = wide.assess(split["X_test"], split["y_test"],
                    acceptance=UQAcceptance(min_coverage=0.85, max_mean_width=0.5))
    assert not a.approved and "interval width exceeds tolerance" in a.verdict["reasons"]


def test_a_thin_sample_cannot_be_admitted(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         level=0.9)
    a = fw.assess(split["X_test"][:20], split["y_test"][:20],
                  acceptance=UQAcceptance(min_coverage=0.85, min_samples=200))
    assert not a.approved and "insufficient independent evaluation cases" in a.verdict["reasons"]


def test_calibration_and_domain_criteria_are_gated_only_when_stated(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         level=0.9)
    default = fw.assess(split["X_test"], split["y_test"], acceptance=UQAcceptance(min_coverage=0.5))
    assert not any("calibration error" in r for r in default.verdict["reasons"])
    strict = fw.assess(split["X_test"], split["y_test"],
                       acceptance=UQAcceptance(min_coverage=0.5, max_ece=1e-9))
    assert any("calibration error" in r for r in strict.verdict["reasons"])


# ======================================================================================================= gate
def test_domain_gate_flags_and_detects_outside_cases(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         X_ref=split["X_ref"], level=0.9)
    outside = np.full((30, 1), 2.5)
    X = np.concatenate([split["X_test"][:100], outside])
    y = np.concatenate([split["y_test"][:100], f(outside)])
    labels = np.concatenate([np.zeros(100, bool), np.ones(30, bool)])
    a = fw.assess(X, y, ood_labels=labels)
    assert a.ood["share_outside"] > 0.2
    assert a.ood["recall"] is not None and a.ood["recall"] > 0.9
    assert a.ood["auroc"] is not None and a.ood["auroc"] > 0.9
    assert a.ood["verified_ranges"][0]["name"] == "x0"
    pred = fw.predict(X)
    assert pred.in_domain[:100].all() and not pred.in_domain[100:].any()


def test_ood_labels_must_match_the_cases(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         X_ref=split["X_ref"])
    with pytest.raises(ValueError, match="ood_labels"):
        fw.assess(split["X_test"], split["y_test"], ood_labels=np.zeros(3, bool))


# ================================================================================================= propagation
def test_propagation_carries_the_model_error_into_the_margin(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         X_ref=split["X_ref"], level=0.9)
    space = {"x": {"low": -0.3, "high": 0.3}}
    out = fw.propagate(lambda X: f(X), space, limits=(-0.25, 0.25), n=400, seed=0)
    assert out["n"] == 400 and out["p_within_with_model_error"] <= out["p_within"]
    assert out["half_width_mean"] > 0 and out["cost"]["n_calls"] >= 1
    assert out["share_outside"] == 0.0


def test_propagation_refuses_mismatched_limits(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"])
    with pytest.raises(ValueError, match="limits"):
        fw.propagate(lambda X: np.column_stack([f(X), f(X)]), {"x": {"low": -0.3, "high": 0.3}},
                     limits=((-1.0, 1.0), (2.0, 3.0), (0.0, 1.0)), n=10)
    with pytest.raises(ValueError, match="outputs"):
        fw.propagate(lambda X: np.column_stack([f(X), f(X)]), {"x": {"low": -0.3, "high": 0.3}},
                     limits={"a": (-1.0, 1.0), "b": (2.0, 3.0), "c": (0.0, 1.0)}, n=10)


# ==================================================================================================== record
def test_record_round_trip_keeps_the_method_the_domain_and_the_quantile(split, tmp_path):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"],
                         X_ref=split["X_ref"], level=0.9)
    path = fw.save(str(tmp_path / "uq.json"))
    record = json.loads(open(path).read())
    assert record["schema"] == "pinneapple-uq-framework/v1" and record["domain"]["reference"]
    back = UQFramework.from_dict(record, model=Callable())
    assert back.fitted["conformal"]["quantile"] == pytest.approx(fw.fitted["conformal"]["quantile"])
    assert np.allclose(back.predict(split["X_test"]).half_width, fw.predict(split["X_test"]).half_width)
    assert np.array_equal(back.predict(split["X_test"]).status, fw.predict(split["X_test"]).status)


def test_assessment_record_round_trip(split):
    fw = UQFramework.fit(method="conformal", model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"])
    a = fw.assess(split["X_test"], split["y_test"])
    d = json.loads(json.dumps(a.to_dict()))
    back = UQAssessment.from_dict(d)
    assert back.verdict == a.verdict and back.coverage["lower_bound"] == a.coverage["lower_bound"]
    assert "verdict:" in back.render()


def test_acceptance_record_round_trip():
    acc = UQAcceptance(min_coverage=0.8, max_mean_width=1.5, max_ece=0.05, confidence=0.9)
    assert UQAcceptance.from_dict(acc.to_dict()) == acc


# ============================================================================================== aleatoric head
def test_aleatoric_head_reads_a_two_column_output():
    class TwoColumns:
        def __call__(self, X):
            x = np.asarray(X, dtype=float)
            mean = f(x)
            return np.column_stack([mean.ravel(), np.full(mean.size, np.log(0.04))])

    head = AleatoricMeanStdHead(model=TwoColumns())
    mean, std = head.mean_std(np.zeros((3, 1)))
    assert mean.shape == std.shape == (3, 1)
    assert np.allclose(std, 0.2)


def test_aleatoric_head_reads_a_tuple_and_refuses_a_single_column():
    class Pair:
        def __call__(self, X):
            x = np.asarray(X, dtype=float)
            return f(x), np.zeros_like(f(x)) + np.log(0.01)

    mean, std = AleatoricMeanStdHead(model=Pair()).mean_std(np.zeros((2, 1)))
    assert np.allclose(std, 0.1)

    class Single:
        def __call__(self, X):
            return f(np.asarray(X, dtype=float))

    with pytest.raises(ValueError, match="two columns"):
        AleatoricMeanStdHead(model=Single()).mean_std(np.zeros((2, 1)))


def test_aleatoric_noise_floor_keeps_a_zero_variance_from_being_certain():
    class Perfect:
        def __call__(self, X):
            x = np.asarray(X, dtype=float)
            return f(x), np.full_like(f(x), -np.inf)

    mean, std = AleatoricMeanStdHead(model=Perfect(), noise_floor=0.05).mean_std(np.zeros((2, 1)))
    assert np.allclose(std, 0.05)


# ================================================================================================== decompose
def test_components_splits_aleatoric_from_epistemic_when_the_model_has_a_variance_head():
    torch = pytest.importorskip("torch")

    class VarianceNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Dropout(0.2),
                                            torch.nn.Linear(8, 2))

        def forward(self, x):
            return self.body(x)

    torch.manual_seed(0)
    net = VarianceNet()
    net.eval()
    fw = UQFramework(head=AleatoricMeanStdHead(model=net), method="aleatoric")
    parts = fw.components(np.zeros((4, 1)), n_samples=20)
    assert parts["total"] is not None and parts["aleatoric"] is not None
    assert np.allclose(parts["total"], np.sqrt(parts["aleatoric"] ** 2 + parts["epistemic"] ** 2), rtol=1e-3)
    with pytest.raises(ValueError, match="single model"):
        UQFramework(head=_CountingHead(fw.head), method="custom").components(np.zeros((4, 1)))


# ================================================================================================== one call
def test_assess_uncertainty_is_fit_plus_assess(split):
    a = assess_uncertainty(model=Callable(), X_cal=split["X_cal"], y_cal=split["y_cal"], X_test=split["X_test"],
                           y_test=split["y_test"], method="conformal",
                           acceptance=UQAcceptance(min_coverage=0.5))
    assert a.method == "conformal" and a.n_cases == 1000


# ========================================================================================================= gp
def test_gp_method_reads_the_process_own_standard_deviation(split):
    class GP:
        def predict(self, X, return_std=False):
            X = np.asarray(X, dtype=float)
            mean = f(X)
            return (mean, np.full_like(mean, 0.1)) if return_std else mean

    fw = UQFramework.fit(model=GP(), method="gp", X_cal=split["X_cal"], y_cal=split["y_cal"], level=0.9)
    out = fw.predict(split["X_test"])
    assert np.allclose(out.std, 0.1)
    assert np.allclose(out.half_width, 1.6448536 * 0.1, rtol=1e-5)
    assert fw.assess(split["X_test"], split["y_test"]).cost["n_calls"] == 1


# ====================================================================================================== fields
def test_a_field_surrogate_scores_per_case_and_gates_on_the_flattened_inputs():
    rng = np.random.default_rng(4)
    X_cal = rng.uniform(-1, 1, (300, 4, 4))
    X_test = rng.uniform(-0.9, 0.9, (200, 4, 4))
    field = lambda X: np.tanh(np.asarray(X, dtype=float))          # noqa: E731 - one expression, used twice
    y_cal = field(X_cal) + rng.normal(0, 0.05, X_cal.shape)
    y_test = field(X_test) + rng.normal(0, 0.05, X_test.shape)
    fw = UQFramework.fit(model=field, method="conformal", X_cal=X_cal, y_cal=y_cal, X_ref=X_cal, level=0.9)
    out = fw.predict(X_test)
    assert out.value.shape == (200, 4, 4) and out.status.shape == (200,)
    a = fw.assess(X_test, y_test, acceptance=UQAcceptance(min_coverage=0.5))
    assert a.n_cases == 200 and a.n_elements == 200 * 16
    assert a.coverage["empirical_case"] >= a.coverage["lower_bound"]
    assert a.ood["verified_ranges"] and len(a.ood["verified_ranges"]) == 16
