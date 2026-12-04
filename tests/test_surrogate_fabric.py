"""Surrogate fabric (#944): every candidate family is scored per target on one held-out split, one
family is chosen per target under a combined criterion and an R² floor, and the whole decision is
serialized.

The reference for each check is independent of the fabric: a synthetic target with an analytic form
(a power law, a pure noise column, a known additive noise level) whose expected ranking, error level
or interval coverage follows from the construction, and, for the metric arithmetic and the selection
rule, a test double whose prediction is a formula the test recomputes from the held-out rows.

The two doubles are not model families: they are oracles that reproduce the truth and then distort it
by a known factor, because the failure the R² floor exists for — a candidate that is accurate on the
median row and poor on the spread of the target — cannot be produced reliably by a genuinely fitted
family on a synthetic table: a total-error criterion as well as a variance one both punish a family
that misses a whole regime.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pinneapple_neural.trainer.surrogate_fabric import (
    Candidate,
    FabricBundle,
    fit,
    register_family,
)

# ---------------------------------------------------------------------------------------------
# tables, with the number each check derives from the construction
# ---------------------------------------------------------------------------------------------


def _power_law_table(n: int = 400, seed: int = 1, noise: float = 0.03) -> pd.DataFrame:
    """Pressure drop over a pipe stretch: ``dp = 3 * d**1.5 * v**0.5`` with 3% log-normal scatter.

    ``log dp`` is an affine function of ``(log d, log v)``, so the family that regresses on the log
    of its inputs reproduces the surface down to the scatter, and its R² is
    ``1 - noise**2 / var(log dp)``: with ``d`` in [5, 50] mm and ``v`` in [0.5, 3] m/s the spread of
    ``log dp`` is about 1.5, which puts the expected R² above 0.999 — far above the 0.9 floor.
    """
    rng = np.random.default_rng(seed)
    diameter = rng.uniform(5.0, 50.0, n)
    velocity = rng.uniform(0.5, 3.0, n)
    drop = 3.0 * diameter**1.5 * velocity**0.5 * np.exp(noise * rng.normal(size=n))
    return pd.DataFrame({"d_mm": diameter, "v_ms": velocity, "dp_kpa": drop})


def _additive_table(n: int = 600, seed: int = 3, noise: float = 0.10) -> pd.DataFrame:
    """``y = 2 + x1 + 0.5 * x2`` with homoscedastic additive noise of standard deviation 0.10.

    Additive, constant-variance noise is what a constant-width conformal interval is calibrated for:
    the residual magnitude does not follow the prediction, so the split-conformal coverage should
    land on its nominal value rather than below it.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.0, 10.0, n)
    x2 = rng.uniform(0.0, 4.0, n)
    y = 2.0 + x1 + 0.5 * x2 + noise * rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y_kn": y})


def _noise_only_table(n: int = 400, seed: int = 4) -> pd.DataFrame:
    """``y = exp(N(0, 1))``: noise with no dependence on the inputs at all, kept positive.

    A family scored on rows it was fitted to would recover that noise and reach R² near 1; scored on
    rows it never saw, it can only reach the R² of predicting the mean, which is about 0 with a
    sampling spread of about ``2/sqrt(n_holdout)`` = 0.2 for the 100 held-out rows of a 400-row
    table. The target is positive so that the log family is not skipped for a reason unrelated to
    leakage.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.1, 1.0, n)
    x2 = rng.uniform(0.1, 1.0, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": np.exp(rng.normal(0.0, 1.0, n))})


# ---------------------------------------------------------------------------------------------
# test doubles: oracles with a known error pattern, used to exercise the rule
# ---------------------------------------------------------------------------------------------


class _ScaledTruth:
    """Oracle double: reproduces the target, then scales it by a factor chosen per row.

    ``factor(y)`` returns the multiplier applied to the true value, so the relative error of the
    oracle on a row is exactly ``|factor - 1|``; the test recomputes the metrics from that formula.
    """

    family = "scaled_truth"

    def __init__(self, truth, factor, seed: int = 0) -> None:
        self.truth = truth
        self.factor = factor
        self.seed = int(seed)
        self.mu = 0.0

    def fit(self, x, y):  # noqa: D401 - an oracle needs no fitting
        self.mu = float(np.mean(x))
        return self

    def predict(self, x):
        row = np.asarray(x, dtype=np.float64)[:, 0]
        return self.truth(row) * self.factor(self.truth(row))

    def to_state(self) -> dict:
        return {"mu": self.mu}

    @classmethod
    def from_state(cls, state) -> _ScaledTruth:
        raise NotImplementedError(
            "the oracle doubles exist to exercise the selection rule and are not reloadable: they "
            "carry the target itself as a Python callable"
        )


register_family("scaled_truth", _ScaledTruth)

#: Regime of the floor test: for ``x > 9.55``, 5% of a uniform design, the response jumps to 8.
_JUMP_AT, _JUMP_TO = 9.55, 8.0

#: The two regimes are told apart by the value of the response: the bulk never reaches 3, the tail
#: is 8.
_REGIME_ABOVE = 5.0


def _jump_truth(x: np.ndarray) -> np.ndarray:
    """``1 + 0.2 * x`` below the jump, ``8`` above it: a high-load regime 5% of the runs reach."""
    return np.where(x > _JUMP_AT, _JUMP_TO, 1.0 + 0.2 * np.asarray(x, dtype=np.float64))


def _two_regime_table(n: int = 400, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.0, 10.0, n)
    return pd.DataFrame({"x1": x, "y": _jump_truth(x)})


# ---------------------------------------------------------------------------------------------
# no leakage
# ---------------------------------------------------------------------------------------------


def test_the_holdout_rows_are_disjoint_from_the_training_rows_and_cover_the_table():
    df = _power_law_table(n=200)
    bundle = fit(df, ["d_mm", "v_ms"], ["dp_kpa"], seed=11)

    train, holdout = set(bundle.train_index), set(bundle.holdout_index)
    assert not train & holdout
    assert train | holdout == set(range(len(df)))
    assert len(holdout) == round(bundle.holdout_fraction * len(df))
    assert bundle.conformal["dp_kpa"].n_calibration + bundle.conformal["dp_kpa"].n_check == len(
        holdout
    )


def test_held_out_rows_are_not_memorised():
    """On a target that carries no signal, a leaked split would recover the noise (R² near 1)."""
    df = _noise_only_table()
    bundle = fit(df, ["x1", "x2"], ["y"], seed=13)

    for row in bundle.metrics["y"]:
        assert row.status == "ok", row.reason
        assert row.r2 is not None and row.r2 < 0.3, (row.candidate, row.r2)


def test_the_metrics_agree_with_a_recomputation_on_the_held_out_rows():
    """The double's prediction is a formula, so every metric can be recomputed from the table."""
    df = _two_regime_table()
    factor = lambda value: np.where(value > _REGIME_ABOVE, 1.6, 1.0005)  # noqa: E731
    candidate = Candidate(
        "bulk_oracle", lambda seed: _ScaledTruth(_jump_truth, factor, seed), min_rows=12
    )
    bundle = fit(df, ["x1"], ["y"], [candidate], seed=17)

    scores = {row.candidate: row for row in bundle.metrics["y"]}
    assert scores["bulk_oracle"].status == "ok", scores["bulk_oracle"].reason

    held = np.asarray(bundle.holdout_index)
    truth = df["y"].to_numpy()[held]
    predicted = truth * factor(truth)
    errors = predicted - truth

    assert scores["bulk_oracle"].rmse == pytest.approx(float(np.sqrt(np.mean(errors**2))))
    relative = np.abs(errors) / np.abs(truth)
    assert scores["bulk_oracle"].mape == pytest.approx(float(relative.mean()))
    assert scores["bulk_oracle"].mape_median == pytest.approx(float(np.median(relative)))
    spread = float(np.sum((truth - truth.mean()) ** 2))
    assert scores["bulk_oracle"].r2 == pytest.approx(1.0 - float(np.sum(errors**2)) / spread)
    assert scores["bulk_oracle"].combined == pytest.approx(
        0.5 * (float(relative.mean()) + float(np.median(relative)))
    )


# ---------------------------------------------------------------------------------------------
# the R² floor
# ---------------------------------------------------------------------------------------------


def test_the_r2_floor_rejects_the_candidate_that_wins_on_the_combined_criterion():
    """5% of the runs sit in a high-load regime the bulk oracle scales by 1.6; that is 60% relative
    error on those rows and most of the variance, so the same double is accurate on the median row
    and poor on the spread.

    Derived for this construction: a share ``p`` of high-load rows puts the oracle's combined
    criterion at ``(0.0005 + 0.6 * p) / 2``, below the ``0.02`` of a 2% constant-bias double for any
    ``p`` under 6.5% — the held-out rows are drawn at random, so ``p`` is 3% here and the criterion
    is 0.0095. Its R² is about ``1 - 0.36 * 8**2 / 2.05`` = 0.44 once those rows carry the variance,
    below the 0.9 floor. With the floor in force the constant-bias double, R² about 0.998, is
    selected instead.
    """
    df = _two_regime_table()
    def twelfths(value):
        return np.full_like(value, 1.02)

    bulk = Candidate(
        "bulk_oracle",
        lambda seed: _ScaledTruth(
            _jump_truth, lambda value: np.where(value > _REGIME_ABOVE, 1.6, 1.0005), seed
        ),
        min_rows=12,
    )
    uniform = Candidate(
        "uniform_oracle", lambda seed: _ScaledTruth(_jump_truth, twelfths, seed), min_rows=12
    )

    unguarded = fit(df, ["x1"], ["y"], [bulk, uniform], seed=19, r2_floor=0.0)
    guarded = fit(df, ["x1"], ["y"], [bulk, uniform], seed=19, r2_floor=0.9)

    best_combined = min(unguarded.metrics["y"], key=lambda row: row.combined)
    assert best_combined.candidate == "bulk_oracle"
    assert best_combined.r2 < 0.9
    assert unguarded.selections["y"].candidate == "bulk_oracle"

    chosen = guarded.selections["y"]
    assert chosen.candidate == "uniform_oracle"
    assert chosen.floor_met
    assert chosen.metrics.r2 >= 0.9
    assert "floor 0.900" in chosen.reason
    assert {row.candidate: row.eligible for row in guarded.metrics["y"]} == {
        "bulk_oracle": False,
        "uniform_oracle": True,
    }


def test_a_target_nothing_explains_is_reported_and_flagged():
    """Pure noise: no candidate reaches the floor, so the best R² is reported and flagged."""
    df = _noise_only_table()
    bundle = fit(df, ["x1", "x2"], ["y"], seed=23, r2_floor=0.9)

    choice = bundle.selections["y"]
    assert not choice.floor_met
    assert "no candidate reached the R2 floor" in choice.reason
    assert not any(row.eligible for row in bundle.metrics["y"])


# ---------------------------------------------------------------------------------------------
# the acceptance case: a multiplicative target
# ---------------------------------------------------------------------------------------------


def test_a_multiplicative_target_is_carried_by_the_log_family_and_clears_the_floor():
    df = _power_law_table()
    bundle = fit(df, ["d_mm", "v_ms"], ["dp_kpa"], seed=29)

    choice = bundle.selections["dp_kpa"]
    assert choice.candidate == "log_polynomial"
    assert choice.floor_met and choice.metrics.r2 >= 0.9

    scores = {row.candidate: row for row in bundle.metrics["dp_kpa"]}
    # The polynomial in the raw inputs cannot follow a 1.5 exponent over a decade of diameter.
    assert scores["log_polynomial"].mape < scores["polynomial"].mape
    assert scores["log_polynomial"].combined < scores["polynomial"].combined


def test_every_candidate_is_reported_for_every_target_not_only_the_winner():
    df = _power_law_table(n=320)
    df["head_m"] = df["v_ms"] ** 2 + 0.01 * df["d_mm"]
    bundle = fit(df, ["d_mm", "v_ms"], ["dp_kpa", "head_m"], seed=31)

    assert set(bundle.candidates) == {row.candidate for row in bundle.metrics["dp_kpa"]}
    for target in ("dp_kpa", "head_m"):
        rows = bundle.metrics[target]
        assert {row.candidate for row in rows} == set(bundle.candidates)
        assert bundle.selections[target].candidate in bundle.candidates
        assert bundle.selections[target].metrics in rows
        for row in rows:
            if row.status == "ok":
                assert None not in (row.mape, row.mape_median, row.rmse, row.r2, row.combined)
    assert bundle.predict(df).keys() == {"dp_kpa", "head_m"}


# ---------------------------------------------------------------------------------------------
# conformal interval
# ---------------------------------------------------------------------------------------------


def test_the_conformal_interval_covers_its_nominal_share_of_unseen_rows():
    """Nominal 0.9; 600 rows give 75 calibration and 75 check rows, so the measured coverage has a
    binomial standard deviation of ``sqrt(0.9 * 0.1 / 75) = 0.035``, and a fresh sample of 2000 rows
    one of 0.0067. The bands asserted below are far wider than three of those."""
    df = _additive_table()
    bundle = fit(df, ["x1", "x2"], ["y_kn"], seed=37, alpha=0.1)

    interval = bundle.conformal["y_kn"]
    assert interval.status == "ok" and interval.radius is not None
    assert interval.nominal == pytest.approx(0.9)
    assert 0.80 <= interval.coverage <= 1.0

    rng = np.random.default_rng(1000)
    fresh = pd.DataFrame(
        {"x1": rng.uniform(0.0, 10.0, 2000), "x2": rng.uniform(0.0, 4.0, 2000)}
    )
    fresh["y_kn"] = 2.0 + fresh["x1"] + 0.5 * fresh["x2"] + 0.10 * rng.normal(size=2000)
    lower, upper = bundle.predict_interval(fresh)["y_kn"]
    inside = (fresh["y_kn"].to_numpy() >= lower) & (fresh["y_kn"].to_numpy() <= upper)
    coverage = float(inside.mean())
    assert 0.86 <= coverage <= 0.94, coverage
    assert np.allclose(upper - lower, 2.0 * interval.radius)


def test_the_validity_envelope_reports_the_box_the_model_was_fitted_in():
    df = _additive_table(n=300)
    bundle = fit(df, ["x1", "x2"], ["y_kn"], seed=41)

    envelope = bundle.envelopes["y_kn"]
    assert set(envelope.bounds) == {"x1", "x2"}
    train = np.asarray(bundle.train_index)
    assert envelope.bounds["x1"] == pytest.approx(
        (df["x1"].to_numpy()[train].min(), df["x1"].to_numpy()[train].max())
    )
    outside = pd.DataFrame({"x1": [-5.0, 5.0], "x2": [1.0, 100.0]})
    assert envelope.contains(outside).tolist() == [False, False]


# ---------------------------------------------------------------------------------------------
# reproducibility and serialization
# ---------------------------------------------------------------------------------------------


def test_the_same_seed_repeats_the_split_the_scores_and_the_predictions():
    df = _power_law_table()
    first = fit(df, ["d_mm", "v_ms"], ["dp_kpa"], seed=43)
    again = fit(df, ["d_mm", "v_ms"], ["dp_kpa"], seed=43)

    assert first.train_index == again.train_index
    assert first.holdout_index == again.holdout_index
    assert first.selections["dp_kpa"].candidate == again.selections["dp_kpa"].candidate
    assert [row.combined for row in first.metrics["dp_kpa"]] == [
        row.combined for row in again.metrics["dp_kpa"]
    ]
    np.testing.assert_array_equal(
        first.predict(df)["dp_kpa"], again.predict(df)["dp_kpa"]
    )
    assert first.conformal["dp_kpa"].radius == again.conformal["dp_kpa"].radius


def test_a_different_seed_moves_the_split_and_records_its_own_numbers():
    df = _power_law_table()
    first = fit(df, ["d_mm", "v_ms"], ["dp_kpa"], seed=43)
    other = fit(df, ["d_mm", "v_ms"], ["dp_kpa"], seed=44)

    assert first.holdout_index != other.holdout_index
    assert other.selections["dp_kpa"].reason != first.selections["dp_kpa"].reason
    assert "floor 0.900" in other.selections["dp_kpa"].reason


def test_the_bundle_round_trips_through_json_with_identical_predictions():
    df = _power_law_table(n=240)
    bundle = fit(df, ["d_mm", "v_ms"], ["dp_kpa"], seed=47)

    payload = json.dumps(bundle.to_dict(), allow_nan=False)
    reloaded = FabricBundle.from_dict(json.loads(payload))

    assert reloaded.selections["dp_kpa"] == bundle.selections["dp_kpa"]
    assert reloaded.metrics["dp_kpa"] == bundle.metrics["dp_kpa"]
    assert reloaded.conformal["dp_kpa"] == bundle.conformal["dp_kpa"]
    assert reloaded.envelopes["dp_kpa"] == bundle.envelopes["dp_kpa"]
    assert reloaded.train_index == bundle.train_index and reloaded.seed == bundle.seed
    np.testing.assert_array_equal(
        reloaded.predict(df)["dp_kpa"], bundle.predict(df)["dp_kpa"]
    )
    lower_a, upper_a = bundle.predict_interval(df)["dp_kpa"]
    lower_b, upper_b = reloaded.predict_interval(df)["dp_kpa"]
    np.testing.assert_array_equal(lower_a, lower_b)
    np.testing.assert_array_equal(upper_a, upper_b)


def test_saving_and_loading_the_bundle_keeps_the_decision(tmp_path):
    df = _power_law_table(n=200)
    bundle = fit(df, ["d_mm", "v_ms"], ["dp_kpa"], seed=53)
    path = bundle.save(tmp_path / "fabric.json")

    reloaded = FabricBundle.load(path)
    assert reloaded.selections["dp_kpa"] == bundle.selections["dp_kpa"]
    np.testing.assert_array_equal(
        reloaded.predict(df)["dp_kpa"], bundle.predict(df)["dp_kpa"]
    )


# ---------------------------------------------------------------------------------------------
# use constraints and input validation
# ---------------------------------------------------------------------------------------------


def test_candidates_are_skipped_with_a_reason_when_the_target_breaks_their_constraint():
    rng = np.random.default_rng(59)
    x = rng.uniform(0.0, 10.0, 160)
    df = pd.DataFrame({"x1": x, "y": 2.0 + x + rng.normal(0.0, 0.05, 160)})
    df.loc[df.index[:8], "y"] = 0.0  # a target that reaches zero: a log target cannot take it

    bundle = fit(df, ["x1"], ["y"], seed=61)
    scores = {row.candidate: row for row in bundle.metrics["y"]}
    assert scores["log_polynomial"].status == "skipped"
    assert "strictly positive target" in scores["log_polynomial"].reason
    assert scores["log_polynomial"].r2 is None
    assert bundle.selections["y"].candidate != "log_polynomial"


def test_a_family_that_reads_log_inputs_is_skipped_when_an_input_reaches_zero():
    rng = np.random.default_rng(67)
    x = rng.uniform(-1.0, 10.0, 160)
    df = pd.DataFrame({"x1": x, "y": 2.0 + np.abs(x) + rng.normal(0.0, 0.05, 160)})

    bundle = fit(df, ["x1"], ["y"], seed=71)
    scores = {row.candidate: row for row in bundle.metrics["y"]}
    assert scores["log_polynomial"].status == "skipped"
    assert "strictly positive inputs" in scores["log_polynomial"].reason


def test_a_column_that_is_not_in_the_table_is_refused_by_name():
    df = _additive_table(n=60)
    with pytest.raises(KeyError, match="nope"):
        fit(df, ["x1", "nope"], ["y_kn"], seed=73)


def test_a_table_too_small_for_the_split_is_refused_with_the_count():
    df = _additive_table(n=12)
    with pytest.raises(ValueError, match="too small"):
        fit(df, ["x1", "x2"], ["y_kn"], seed=79)
