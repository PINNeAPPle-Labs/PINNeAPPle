"""The loss factory: the terms are the library's, the balancers are the library's, the record is new.

The tracker tests are the ones with teeth. A combined loss is a single number, so the only way to know
that the per-term record is real is to check that its weighted total reconciles with the sum of the
terms, that the gradient norm is measured rather than assumed, and that a term which cannot be
differentiated reports ``None`` instead of a zero — a zero there reads as "this term trains nothing",
which is a much stronger claim than "we could not measure it".
"""
from __future__ import annotations

import pytest

import pinneapple as pp
from pinneapple_core.loss_tracking import LossTracker, TermRecord


def _torch():
    return pytest.importorskip("torch")


# --------------------------------------------------------------------------- the terms


def test_the_terms_are_the_core_ones():
    import pinneapple_core.loss as core

    for name in ("pde", "boundary", "conservation", "energy", "symmetry", "supervised", "inverse",
                 "combine", "Balancer", "list_strategies"):
        assert getattr(pp.losses, name) is getattr(core, name), name


def test_a_residual_term_computes_a_scalar():
    torch = _torch()
    residual = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    value = pp.losses.pde(residual)
    assert float(value) == pytest.approx(30.0 / 4.0)


# --------------------------------------------------------------------------- the balancers


def test_every_balancer_that_exists_is_discoverable():
    found = pp.losses.balancers()
    assert set(found) == {"gradnorm", "softadapt", "relobralo", "ntk", "loss_ratio",
                          "self_adaptive", "automatic"}


def test_a_balancer_can_be_built_by_name():
    """The constructor's own arguments are passed through: a balancer is built as it names itself."""
    instance = pp.losses.balancer("softadapt", loss_names=("pde", "bc"))
    assert instance is not None


def test_a_balancer_that_needs_its_terms_is_not_built_without_them():
    """SoftAdapt weights terms against each other, so it cannot exist without knowing which."""
    with pytest.raises(TypeError):
        pp.losses.balancer("softadapt")


def test_an_unknown_balancer_lists_the_ones_there_are():
    with pytest.raises(KeyError) as raised:
        pp.losses.balancer("gradnorm2")
    assert "gradnorm" in str(raised.value)


def test_the_balancers_are_the_trainer_ones():
    import pinneapple_neural.trainer as trainer

    assert pp.losses.balancers()["gradnorm"] is trainer.GradNormBalancer


# --------------------------------------------------------------------------- the record


def test_the_tracker_records_value_weight_and_weighted_contribution():
    tracker = LossTracker()
    captured = tracker.record({"pde": 2.0, "bc": 3.0}, weights={"pde": 1.0, "bc": 10.0})
    assert captured["pde"].value == pytest.approx(2.0)
    assert captured["bc"].weighted == pytest.approx(30.0)


def test_the_summary_total_is_the_sum_of_the_weighted_terms():
    tracker = LossTracker()
    tracker.record({"pde": 2.0, "bc": 3.0}, weights={"pde": 1.0, "bc": 10.0})
    summary = tracker.summary()
    assert summary["total"] == pytest.approx(2.0 + 30.0)


def test_the_tracker_counts_its_steps():
    tracker = LossTracker()
    tracker.record({"pde": 1.0})
    tracker.record({"pde": 0.5})
    assert tracker.summary()["steps"] == 2
    assert len(tracker.history()) == 2


def test_the_summary_reports_the_weight_drift_from_first_to_last_step():
    """A weight that moved during the run is the thing a reader needs to see."""
    tracker = LossTracker()
    tracker.record({"pde": 1.0}, weights={"pde": 1.0})
    tracker.record({"pde": 1.0}, weights={"pde": 4.0})
    assert tracker.summary()["terms"]["pde"]["weight_drift"] == pytest.approx(3.0)


def test_the_dominant_term_is_the_largest_weighted_contribution():
    tracker = LossTracker()
    tracker.record({"pde": 2.0, "bc": 3.0}, weights={"pde": 1.0, "bc": 10.0})
    assert tracker.dominant() == "bc"


def test_dominant_is_none_before_anything_is_recorded():
    assert LossTracker().dominant() is None


def test_a_term_that_is_not_differentiable_reports_no_gradient_instead_of_zero():
    """A zero would say 'this term trains nothing'; ``None`` says 'this was not measured'."""
    tracker = LossTracker()  # no parameters given
    captured = tracker.record({"pde": 1.0})
    assert captured["pde"].gradient_norm is None


def test_the_gradient_norm_is_measured_against_the_parameters():
    torch = _torch()
    weight = torch.tensor(2.0, requires_grad=True)
    term = (weight ** 2)  # d/dw = 2w = 4
    tracker = LossTracker(parameters=[weight])
    captured = tracker.record({"term": term})
    assert captured["term"].gradient_norm == pytest.approx(4.0)


def test_a_negligible_term_is_flagged_in_the_summary():
    torch = _torch()
    strong = torch.tensor(1.0, requires_grad=True)
    weak = torch.tensor(1.0, requires_grad=True)
    tracker = LossTracker(parameters=[strong, weak])
    tracker.record({"strong": strong * 1.0, "weak": weak * 1e-18})
    summary = tracker.summary()
    assert summary["terms"]["weak"]["negligible"] is True
    assert summary["terms"]["strong"]["negligible"] is False


def test_a_record_prints_as_data():
    record = TermRecord(step=0, name="pde", value=1.0, weight=2.0, weighted=2.0, gradient_norm=None)
    assert record.to_dict() == {"step": 0, "name": "pde", "value": 1.0, "weight": 2.0,
                                "weighted": 2.0, "gradient_norm": None}


# --------------------------------------------------------------------------- the namespace


def test_an_unknown_attribute_raises_rather_than_resolving():
    with pytest.raises(AttributeError):
        _ = pp.losses.this_does_not_exist


def test_the_namespace_advertises_everything_it_exports():
    for name in pp.losses.__all__:
        assert getattr(pp.losses, name) is not None, name


# -- the initial condition and the interface, as terms of their own ----------
def test_the_initial_condition_is_a_term_of_its_own():
    import torch

    from pinneapple_core.loss import initial

    pred = torch.tensor([1.0, 2.0])
    assert float(initial(pred, 0.0)) == pytest.approx(2.5)


def test_a_first_order_initial_condition_is_on_the_rate():
    import torch

    from pinneapple_core.loss import initial

    dt = torch.tensor([0.5, 0.0])
    assert float(initial(torch.zeros(2), 0.0, order=1, dt=dt)) == pytest.approx(0.125)


def test_a_first_order_initial_condition_without_the_rate_is_refused():
    import torch

    from pinneapple_core.loss import initial

    with pytest.raises(ValueError, match="needs dt"):
        initial(torch.zeros(2), order=1)


def test_an_unknown_initial_condition_order_is_refused():
    import torch

    from pinneapple_core.loss import initial

    with pytest.raises(ValueError, match="order must be 0"):
        initial(torch.zeros(2), order=2)


def test_the_interface_continuity_term_is_the_jump():
    import torch

    from pinneapple_core.loss import interface

    left, right = torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.5])
    assert float(interface(left, right)) == pytest.approx(0.125)


def test_the_interface_flux_term_conserves_the_normal_flux():
    import torch

    from pinneapple_core.loss import interface

    left, right = torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.5])
    # k_left / k_right = 2, so the flux condition is left_normal - 2 * right_normal
    assert float(interface(left, right, kind="flux", flux_ratio=2.0, left_normal=left, right_normal=right)) == pytest.approx(5.0)


def test_a_flux_interface_without_the_normal_derivatives_is_refused():
    import torch

    from pinneapple_core.loss import interface

    with pytest.raises(ValueError, match="normal derivatives"):
        interface(torch.zeros(2), torch.zeros(2), kind="flux")


def test_a_non_positive_flux_ratio_is_refused():
    import torch

    from pinneapple_core.loss import interface

    with pytest.raises(ValueError, match="must be positive"):
        interface(torch.zeros(2), torch.zeros(2), kind="flux", flux_ratio=0.0,
                  left_normal=torch.zeros(2), right_normal=torch.zeros(2))


def test_an_unknown_interface_kind_is_refused():
    import torch

    from pinneapple_core.loss import interface

    with pytest.raises(ValueError, match="kind must be"):
        interface(torch.zeros(2), torch.zeros(2), kind="magic")


def test_the_two_new_terms_are_reachable_from_the_namespace():
    import pinneapple as pp

    assert pp.losses.initial is not None
    assert pp.losses.interface is not None
    assert "initial" in pp.losses.__all__ and "interface" in pp.losses.__all__


def test_a_balancer_can_weight_the_initial_condition_apart_from_the_boundary():
    """The reason they are separate terms: a balancer that cannot tell them apart cannot weight them apart."""
    import torch

    from pinneapple_core.loss import Balancer, boundary, initial

    pred = torch.tensor([1.0, 2.0])
    terms = {"bc": boundary(pred, 0.0), "ic": initial(pred, 0.0)}
    balanced = Balancer(strategy="fixed", names=["bc", "ic"], weights={"bc": 1.0, "ic": 10.0})
    total = balanced(terms)
    assert float(total) == pytest.approx(2.5 + 10.0 * 2.5)


@pytest.mark.parametrize("strategy", ["fixed", "lr_annealing", "gradnorm", "softadapt", "relobralo"])
def test_the_weights_in_force_can_be_read_back_for_every_strategy(strategy):
    """``current_weights`` is a property on every scheduler, and reading it as a method raised for all of them."""
    import torch

    from pinneapple_core.loss import Balancer

    net = torch.nn.Linear(2, 1)
    names = ["pde", "bc"]
    balancer = Balancer(strategy=strategy, names=names, model=net)
    terms = {"pde": torch.tensor(1.0, requires_grad=True), "bc": torch.tensor(2.0, requires_grad=True)}
    balancer(terms, step=0)

    weights = balancer.weights
    assert set(weights) == set(names)
    assert all(isinstance(w, float) for w in weights.values())
