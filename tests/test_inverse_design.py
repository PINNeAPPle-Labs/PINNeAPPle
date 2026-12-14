"""The answer of an inverse study: a design the reference measured, that the shop floor can build.

Two things are checked here and nothing else. The design a study reports carries the **reference's** numbers and not
the surrogate's, and it is feasible only if it is makeable — a manufacturing rule is a constraint on the design vector
that enters ``feasible`` exactly like an output limit, not a penalty the optimiser may trade away.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_design.design_optimizer.manufacturing import KINDS, Manufacturing, Rule
from pinneapple_design.design_optimizer.study import (
    DesignProblem,
    DesignSpace,
    FunctionEvaluator,
    Objective,
    Variable,
)
from pinneapple_design.design_optimizer.verify import (
    SelectionRefused,
    require_verified,
    select_verified,
)

NAMES = ["wall", "length"]


def shop(**overrides) -> Manufacturing:
    rule = Rule("minimum", ("wall",), value=0.002, unit="m", label="minimum wall")
    return Manufacturing((rule,)) if not overrides else Manufacturing((overrides["rule"],))


def problem(manufacturing=None, *, surrogate_scale: float = 1.0) -> DesignProblem:
    """A bracket whose surrogate is wrong by a known factor, so the gap to the reference is visible on the answer."""
    space = DesignSpace([Variable("wall", 0.0005, 0.006, unit="m"), Variable("length", 0.05, 0.4, unit="m")])
    surrogate = FunctionEvaluator(
        lambda X: {"mass": X[:, 0] * X[:, 1] * 7800.0 * surrogate_scale,
                   "stress": 1e5 / np.maximum(X[:, 0], 1e-12)}, ["mass", "stress"], name="surrogate",
        fidelity="surrogate")
    return DesignProblem("bracket", space, [Objective("mass")], [], surrogate, manufacturing=manufacturing)


def reference() -> FunctionEvaluator:
    return FunctionEvaluator(lambda X: {"mass": X[:, 0] * X[:, 1] * 7800.0,
                                        "stress": 1e5 / np.maximum(X[:, 0], 1e-12)},
                             ["mass", "stress"], name="reference", fidelity="reference")


def failing() -> FunctionEvaluator:
    def boom(X):
        raise RuntimeError("the solver did not start")
    return FunctionEvaluator(boom, ["mass", "stress"], name="broken reference", fidelity="reference")


# ---------------------------------------------------------------------------------------------- the rules
@pytest.mark.parametrize("rule, design, ok", [
    (Rule("minimum", ("wall",), value=0.002), {"wall": 0.003, "length": 0.1}, True),
    (Rule("minimum", ("wall",), value=0.002), {"wall": 0.0015, "length": 0.1}, False),
    (Rule("maximum", ("wall",), value=0.004), {"wall": 0.003, "length": 0.1}, True),
    (Rule("maximum", ("wall",), value=0.004), {"wall": 0.005, "length": 0.1}, False),
    (Rule("step", ("wall",), value=0.001), {"wall": 0.003, "length": 0.1}, True),
    (Rule("step", ("wall",), value=0.001), {"wall": 0.0015, "length": 0.1}, False),
    (Rule("ratio", ("wall", "length"), low=0.01, high=0.03), {"wall": 0.002, "length": 0.1}, True),
    (Rule("ratio", ("wall", "length"), low=0.01, high=0.03), {"wall": 0.005, "length": 0.1}, False),
    (Rule("smoothness", ("wall", "length"), value=0.05), {"wall": 0.002, "length": 0.052}, True),
    (Rule("smoothness", ("wall", "length"), value=0.05), {"wall": 0.002, "length": 0.4}, False),
])
def test_every_rule_kind_decides_and_says_why(rule, design, ok):
    assert (rule.reason(design) is None) is ok
    matrix = np.array([[design[name] for name in NAMES]])
    violation = rule.violation({"wall": matrix[:, 0], "length": matrix[:, 1]})[0]
    assert bool(violation <= 0) is ok
    if not ok:
        assert rule.describe().split(":")[0] in rule.reason(design)


def test_the_vocabulary_is_the_one_the_module_publishes():
    assert KINDS == ("minimum", "maximum", "step", "ratio", "smoothness")


def test_a_rule_that_cannot_be_evaluated_is_refused_when_it_is_built():
    """A rule that returns zero because it has nothing to compare is a rule that silently passes everything."""
    with pytest.raises(ValueError, match="needs value"):
        Rule("minimum", ("wall",))
    with pytest.raises(ValueError, match="unknown manufacturing rule"):
        Rule("vibes", ("wall",), value=1.0)
    with pytest.raises(ValueError, match="has to name the variable"):
        Rule("minimum", (), value=1.0)


def test_a_ratio_needs_exactly_two_variables_and_a_non_empty_band():
    with pytest.raises(ValueError, match="exactly two variables"):
        Rule("ratio", ("wall",), low=0.1, high=0.2)
    with pytest.raises(ValueError, match="band"):
        Rule("ratio", ("wall", "length"), low=0.3, high=0.2)


def test_two_rules_that_share_a_name_are_refused():
    """The violations are a matrix: two columns with the same name cannot be told apart downstream."""
    a = Rule("minimum", ("wall",), value=0.002, label="wall")
    b = Rule("maximum", ("wall",), value=0.004, label="wall")
    with pytest.raises(ValueError, match="share a name"):
        Manufacturing((a, b))


def test_a_rule_on_a_variable_the_design_space_does_not_vary_is_refused():
    with pytest.raises(ValueError, match="design space does not vary"):
        problem(manufacturing=Manufacturing((Rule("minimum", ("thickness",), value=0.002),)))


# ---------------------------------------------------------------------------------------------- it gates feasibility
def test_a_design_that_cannot_be_built_is_not_feasible_whatever_its_numbers():
    """The point of the phase: a penalty can be bought back by a better number, a constraint cannot."""
    design = problem(manufacturing=shop())
    ev = design.evaluate(np.array([[0.0015, 0.05], [0.003, 0.05]]))
    assert bool(ev.feasible[0]) is False
    assert bool(ev.feasible[1]) is True
    assert ev.G.shape[1] == 1, "the manufacturing rule did not reach the violation matrix"


def test_without_the_manufacturing_block_the_same_design_is_feasible():
    """Which is what makes the previous test about the rule and not about the objectives."""
    ev = problem().evaluate(np.array([[0.0015, 0.05]]))
    assert bool(ev.feasible[0]) is True
    assert ev.G.shape[1] == 0


def test_the_violation_is_normalised_and_signed_like_every_other_one():
    ev = problem(manufacturing=shop()).evaluate(np.array([[0.0015, 0.05], [0.0005, 0.05]]))
    assert 0 < ev.G[0, 0] < ev.G[1, 0], "a thinner wall has to be a worse violation, not just a different one"
    assert ev.violation[0] == pytest.approx(ev.G[0].sum())


def test_manufacturing_and_an_output_limit_both_have_to_hold():
    from pinneapple_design.design_optimizer.study import Constraint
    design = problem(manufacturing=shop())
    design.constraints = [Constraint("mass", upper=2.0)]
    # mass = wall x length x 7800: 1.17 / 9.36 / 4.68 against a limit of 2.0
    ev = design.evaluate(np.array([[0.003, 0.05], [0.003, 0.4], [0.0015, 0.4]]))
    assert ev.G.shape[1] == 2
    assert list(ev.feasible) == [True, False, False]          # wall ok/mass ok; wall ok/mass bad; both bad


def test_the_manufacturing_block_travels_into_the_problem_record_and_back():
    design = problem(manufacturing=shop())
    record = design.to_dict()
    assert record["manufacturing"]["names"] == ["minimum wall"]
    assert Manufacturing.from_dict(record["manufacturing"]).to_dict() == record["manufacturing"]


def test_every_design_gets_a_manufacturing_verdict():
    report = shop().report(np.array([[0.0015, 0.05], [0.003, 0.05]]), NAMES)
    assert [row["makeable"] for row in report] == [False, True]
    assert "minimum wall" in report[0]["violated"][0]


# ---------------------------------------------------------------------------------------------- the selected design
def test_a_selected_design_carries_the_references_numbers_and_not_the_surrogates():
    """A 10 % error on the surrogate is visible on the answer itself, because the answer is the reference's."""
    design = problem(surrogate_scale=0.9)
    ev = design.evaluate(design.space.sample(40, seed=0))
    selection = select_verified(design, ev, reference(), n=3)
    assert selection.confirmed
    for entry in selection.designs:
        assert entry["reference"]["mass"] == pytest.approx(entry["params"]["wall"] * entry["params"]["length"] * 7800.0)
        assert entry["surrogate"]["mass"] != pytest.approx(entry["reference"]["mass"])
        assert entry["rel_error"]["mass"] == pytest.approx(0.1, rel=1e-6)


def test_every_selected_design_was_measured_by_the_reference():
    design = problem()
    ev = design.evaluate(design.space.sample(30, seed=1))
    selection = select_verified(design, ev, reference(), n=2)
    assert all(entry["status"] == "verified" for entry in selection.designs)
    assert all(entry["reference"] for entry in selection.designs)


def test_a_design_the_reference_rejects_is_reported_with_what_it_said():
    design = problem()
    design.constraints = []
    ev = design.evaluate(design.space.sample(20, seed=2))
    referenced = problem()
    referenced.constraints = []
    strict = referenced.with_evaluator(reference())
    from pinneapple_design.design_optimizer.study import Constraint
    strict.constraints = [Constraint("mass", upper=0.0)]        # nothing can satisfy this
    selection = select_verified(design, ev, reference(), n=2, reference_problem=strict)
    assert selection.designs == []
    assert selection.rejected and all(row["why"] for row in selection.rejected)


def test_a_reference_that_fails_selects_nothing_and_never_falls_back_to_the_surrogate():
    """The failure this phase exists to stop: reporting the surrogate's answer because the reference did not run."""
    design = problem()
    ev = design.evaluate(design.space.sample(20, seed=3))
    selection = select_verified(design, ev, failing(), n=2)
    assert selection.designs == []
    with pytest.raises(SelectionRefused, match="solver did not start"):
        require_verified(design, ev, failing(), n=2)


def test_an_empty_front_selects_nothing():
    design = problem()
    selection = select_verified(design, design.evaluate(design.space.sample(4, seed=4)), reference(), n=2, front=[])
    assert selection.designs == [] and not selection.confirmed


def test_the_selection_carries_the_held_out_error_of_the_surrogate():
    design = problem(surrogate_scale=1.1)
    ev = design.evaluate(design.space.sample(30, seed=5))
    selection = select_verified(design, ev, reference(), n=3)
    assert selection.report is not None
    assert selection.report.errors["mass"]["mean_rel"] == pytest.approx(0.1, rel=1e-6)
    assert selection.to_dict()["n_selected"] == len(selection.designs)


def test_a_selected_design_says_whether_it_can_be_built():
    design = problem(manufacturing=shop())
    ev = design.evaluate(design.space.sample(40, seed=6))
    selection = select_verified(design, ev, reference(), n=3)
    assert selection.designs
    for entry in selection.designs:
        assert entry["makeable"] is True, "a design on the front that cannot be built should have been infeasible"
