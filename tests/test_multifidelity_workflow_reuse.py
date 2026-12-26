"""Regression coverage for the measured nested data and holdout reuse (#4029)."""

import numpy as np
import pytest

from pinneapple_analysis.multifidelity_workflow import FidelityPlan, MultiFidelityWorkflow


class RecordingLow:
    def __init__(self, *, drift=0.0):
        self.drift = drift
        self.designs = []
        self.values = []

    def __call__(self, designs):
        values = 1 + designs[:, 0] ** 2 + self.drift * len(self.designs)
        self.designs.append(designs.copy())
        self.values.append(values.copy())
        return values


def high(designs):
    return 2 + 1.5 * designs[:, 0] ** 2 + 0.3 * designs[:, 0]


@pytest.mark.parametrize("n_low", [3, 6])
def test_training_reuses_measured_prefix(n_low):
    low = RecordingLow(drift=0.1)
    plan = FidelityPlan(n_high=3, n_low=n_low, cost_ratio=0.1, seed=7)
    run = MultiFidelityWorkflow(low, high, [(0, 1)], plan=plan).run()

    assert [len(batch) for batch in low.designs] == [n_low]
    np.testing.assert_array_equal(run.design_high, low.designs[0][:3])
    np.testing.assert_array_equal(run.low_at_high, low.values[0][:3])
    np.testing.assert_array_equal(run.values_low, low.values[0])
    assert 3 + 0.1 * sum(map(len, low.designs)) == pytest.approx(plan.total_cost)
    assert run.verdict() == "undecided"


def test_holdout_reuses_one_measurement_for_both_scores():
    low = RecordingLow(drift=0.1)
    workflow = MultiFidelityWorkflow(
        low, high, [(0, 1)], plan=FidelityPlan(n_high=3, n_low=6, seed=7),
        oracle=high, n_test=4,
    )
    run = workflow.run()

    assert [len(batch) for batch in low.designs] == [6, 4]
    test = workflow.test_designs()
    np.testing.assert_array_equal(low.designs[1], test)
    truth = high(test)
    scale = np.linalg.norm(truth)
    expected = run.co_kriging.predict(test, low_values=low.values[1], return_std=False)
    assert run.error_co_kriging == pytest.approx(np.linalg.norm(expected - truth) / scale)
    assert run.error_low == pytest.approx(np.linalg.norm(low.values[1] - truth) / scale)
    assert run.error_high_only == pytest.approx(
        np.linalg.norm(run.high_only.predict(test) - truth) / scale
    )
    assert run.n_test == 4


def test_holdout_refuses_wrong_number_of_low_values():
    def low(designs):
        if len(designs) == 4:
            return np.array([1.0])
        return 1 + designs[:, 0] ** 2

    workflow = MultiFidelityWorkflow(
        low, high, [(0, 1)], plan=FidelityPlan(n_high=3, n_low=6),
        oracle=high, n_test=4,
    )
    with pytest.raises(ValueError, match="holdout"):
        workflow.run()


def test_zero_truth_preserves_unscored_holdout():
    low = RecordingLow()
    run = MultiFidelityWorkflow(
        low, high, [(0, 1)], plan=FidelityPlan(n_high=3, n_low=6),
        oracle=lambda designs: np.zeros(len(designs)), n_test=4,
    ).run()
    assert [len(batch) for batch in low.designs] == [6]
    assert run.n_test == 4
    assert run.error_low is None
    assert run.error_co_kriging is None
    assert run.error_high_only is None



def test_nonprefix_plan_refused_before_evaluation():
    class NonprefixPlan(FidelityPlan):
        def designs(self, bounds):
            low, high_designs = super().designs(bounds)
            return low, high_designs[::-1]

    low = RecordingLow()
    workflow = MultiFidelityWorkflow(
        low, high, [(0, 1)], plan=NonprefixPlan(n_high=3, n_low=6),
    )
    with pytest.raises(ValueError, match="prefix"):
        workflow.run()
    assert low.designs == []
