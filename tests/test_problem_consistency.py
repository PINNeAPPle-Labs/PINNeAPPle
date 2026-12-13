"""The pre-flight check on a problem specification: what it refuses, and what it only flags.

Two tests carry the weight here:

``test_every_shipped_preset_passes``
    the rules cannot be right if they reject a case the library publishes. All 76 presets are run
    through the check and must produce zero errors. This is what caught three rules that were
    wrong when first written — ``dim`` counts spatial dimensions only (time is a coordinate, and
    Black-Scholes runs in ``tau``), a coupled system does not need one condition per solved variable
    (compressible Euler closes ``p`` through the other four and the outlet), and a condition may
    name a flux or coefficient rather than a model output (``q_heat``, ``h``, ``T_ref``).

``test_each_rule_fires_on_its_own_example``
    a rule that never fires is not a check, so every error code is built with a spec that breaks
    exactly that thing.
"""
from __future__ import annotations

import pytest

import pinneapple as pp
from pinneapple_physics.pde_environment.conditions import ConditionSpec
from pinneapple_physics.pde_environment.consistency import (
    CONDITION_KINDS,
    ERROR,
    WARNING,
    Finding,
    InconsistentProblem,
    check,
    require_consistent,
)
from pinneapple_physics.pde_environment.spec import PDETermSpec, ProblemSpec


def _spec(**overrides) -> ProblemSpec:
    """A consistent 2-D Poisson case: laplace(u) = 0 with u fixed on both x faces."""
    base = dict(
        name="poisson-2d",
        dim=2,
        coords=("x", "y"),
        fields=("u",),
        pde=PDETermSpec(kind="poisson", fields=("u",), coords=("x", "y")),
        conditions=(
            ConditionSpec(name="left", kind="dirichlet", fields=("u",), selector_type="tag",
                          selector={"tag": "left"}),
            ConditionSpec(name="right", kind="dirichlet", fields=("u",), selector_type="tag",
                          selector={"tag": "right"}),
        ),
        domain_bounds={"x": (0.0, 1.0), "y": (0.0, 1.0)},
    )
    base.update(overrides)
    return ProblemSpec(**base)


def _codes(spec) -> set[str]:
    return {f.code for f in check(spec) if f.is_error}


# --------------------------------------------------------------------------- the preset catalogue


def test_every_shipped_preset_passes():
    """The rules must not reject a case the library itself publishes."""
    failures = {}
    for name in pp.list_presets():
        spec = pp.get_preset(name)
        errors = [f for f in check(spec) if f.is_error]
        if errors:
            failures[name] = [str(f) for f in errors]
    assert not failures, failures


def test_the_preset_catalogue_is_not_empty():
    """A check that passes because it ran on nothing is not evidence."""
    assert len(pp.list_presets()) >= 40


# --------------------------------------------------------------------------- the clean case


def test_a_consistent_spec_has_no_error():
    assert _codes(_spec()) == set()


def test_check_returns_findings_in_a_stable_order():
    codes = [f.code for f in check(_spec())]
    assert codes == sorted(codes)


# --------------------------------------------------------------------------- errors, one each


def test_dimension_mismatch_is_an_error():
    assert "dim-vs-coords" in _codes(_spec(dim=3))


def test_time_is_not_counted_as_a_spatial_dimension():
    """``burgers_1d`` is 1-D plus time; a rule that counted coordinates would call it 2-D."""
    spec = _spec(dim=1, coords=("x", "t"), domain_bounds={"x": (0.0, 1.0)},
                 pde=PDETermSpec(kind="burgers", fields=("u",), coords=("x", "t")),
                 conditions=(ConditionSpec(name="ic", kind="initial", fields=("u",)),))
    assert _codes(spec) == set()


def test_a_bound_on_an_axis_that_does_not_exist_is_an_error():
    assert "bound-on-unknown-axis" in _codes(_spec(domain_bounds={"z": (0.0, 1.0)}))


def test_an_axis_with_no_extent_is_an_error():
    assert "empty-domain-bound" in _codes(_spec(domain_bounds={"x": (1.0, 1.0)}))


def test_a_pde_over_an_undeclared_field_is_an_error():
    code = _codes(_spec(pde=PDETermSpec(kind="poisson", fields=("v",), coords=("x", "y"))))
    assert "pde-unknown-field" in code


def test_a_pde_over_an_undeclared_coordinate_is_an_error():
    code = _codes(_spec(pde=PDETermSpec(kind="poisson", fields=("u",), coords=("x", "z"))))
    assert "pde-unknown-coord" in code


def test_an_unknown_condition_kind_is_an_error():
    spec = _spec(conditions=(ConditionSpec(name="wall", kind="dirichletish", fields=("u",)),))
    assert "unknown-condition-kind" in _codes(spec)


def test_an_interface_must_name_exactly_two_fields():
    spec = _spec(
        fields=("u", "v"),
        pde=PDETermSpec(kind="poisson", fields=("u", "v"), coords=("x", "y")),
        conditions=(ConditionSpec(name="iface", kind="interface", fields=("u",)),),
    )
    assert "interface-needs-two-fields" in _codes(spec)


def test_a_tag_selector_without_a_tag_is_an_error():
    spec = _spec(conditions=(
        ConditionSpec(name="left", kind="dirichlet", fields=("u",), selector_type="tag"),
    ))
    assert "tag-without-selector" in _codes(spec)


def test_a_high_order_neumann_without_a_coordinate_is_an_error():
    spec = _spec(conditions=(
        ConditionSpec(name="moment", kind="neumann", fields=("u",), order=2),
    ))
    assert "high-order-derivative-without-coordinate" in _codes(spec)


def test_two_conditions_with_the_same_name_are_an_error():
    spec = _spec(conditions=(
        ConditionSpec(name="wall", kind="dirichlet", fields=("u",)),
        ConditionSpec(name="wall", kind="neumann", fields=("u",)),
    ))
    assert "duplicate-condition-name" in _codes(spec)


def test_a_negative_sample_count_is_an_error():
    assert "negative-sample-count" in _codes(_spec(sample_defaults={"n_collocation": -1}))


# --------------------------------------------------------------------------- warnings, one each


def _warnings(spec) -> set[str]:
    return {f.code for f in check(spec) if f.severity == WARNING}


def test_a_solved_field_with_no_condition_is_only_a_warning():
    """Compressible Euler closes ``p`` through the other variables: this is legal, so it warns."""
    spec = _spec(
        fields=("u", "p"),
        pde=PDETermSpec(kind="compressible_euler_2d", fields=("u", "p"), coords=("x", "y")),
        conditions=(ConditionSpec(name="left", kind="dirichlet", fields=("u",)),),
    )
    assert "solved-but-unconstrained" in _warnings(spec)
    assert _codes(spec) == set()


def test_a_field_that_appears_nowhere_is_only_a_warning():
    """``von_mises_2d`` carries ``vm``, derived from the displacements after the solve."""
    spec = _spec(fields=("u", "vm"))
    assert "unused-field" in _warnings(spec)
    assert _codes(spec) == set()


def test_a_condition_naming_a_flux_is_only_a_warning():
    """``cpu_heatsink_thermal`` has Neumann conditions on ``q_heat``, ``h`` and ``T_ref``."""
    spec = _spec(conditions=(
        ConditionSpec(name="base", kind="neumann", fields=("q_heat",)),
    ))
    assert "condition-field-not-declared" in _warnings(spec)
    assert _codes(spec) == set()


def test_a_non_positive_weight_is_only_a_warning():
    spec = _spec(conditions=(
        ConditionSpec(name="left", kind="dirichlet", fields=("u",), weight=0.0),
    ))
    assert "non-positive-weight" in _warnings(spec)


def test_no_conditions_at_all_is_only_a_warning():
    assert "no-conditions" in _warnings(_spec(conditions=()))


def test_a_time_axis_named_tau_is_recognised():
    """Black-Scholes runs in ``tau``, so a rule keyed on the literal name ``t`` would misread it."""
    spec = _spec(dim=1, coords=("S", "tau"), domain_bounds={"S": (0.0, 1.0)},
                 pde=PDETermSpec(kind="black_scholes", fields=("u",), coords=("S", "tau")),
                 conditions=(ConditionSpec(name="payoff", kind="initial", fields=("u",)),))
    assert _codes(spec) == set()
    assert "initial-without-recognised-time" not in _warnings(spec)


def test_a_time_axis_with_no_recognisable_name_is_caught_by_the_dimension_rule():
    """The documented limit of this check: it knows three spellings of time, and not a fourth.

    ``zeta`` is spatial as far as the check can tell, so the case is refused for having two spatial
    coordinates and ``dim=1`` -- the right outcome for the wrong reason. A spec that also declared
    ``dim=2`` would pass this check and only fail when the compiler looked for the time axis. That
    is why the check is a pre-flight and not a proof, and why ``status.json`` keeps a proper
    under-determination (rank) check open.
    """
    spec = _spec(dim=1, coords=("S", "zeta"), domain_bounds={"S": (0.0, 1.0)},
                 pde=PDETermSpec(kind="black_scholes", fields=("u",), coords=("S", "zeta")),
                 conditions=(ConditionSpec(name="payoff", kind="initial", fields=("u",)),))
    assert "dim-vs-coords" in _codes(spec)


def test_a_time_coordinate_with_no_initial_condition_is_a_warning():
    spec = _spec(coords=("x", "t"),
                 pde=PDETermSpec(kind="heat_equation", fields=("u",), coords=("x", "t")))
    assert "no-initial-condition" in _warnings(spec)


# --------------------------------------------------------------------------- the refusal


def test_require_consistent_raises_and_carries_every_finding():
    spec = _spec(dim=3, sample_defaults={"n": -2})
    with pytest.raises(InconsistentProblem) as raised:
        require_consistent(spec)
    assert {"dim-vs-coords", "negative-sample-count"} <= {f.code for f in raised.value.errors}
    assert "poisson-2d" in str(raised.value)


def test_require_consistent_returns_the_warnings_when_it_passes():
    warnings = require_consistent(_spec(conditions=()))
    assert {f.code for f in warnings} == {"no-conditions", "solved-but-unconstrained"}


def test_allow_warnings_false_refuses_a_warning_too():
    with pytest.raises(InconsistentProblem):
        require_consistent(_spec(conditions=()), allow_warnings=False)


def test_a_finding_prints_its_location():
    finding = Finding("code", "message", ERROR, "condition 'wall'")
    assert str(finding) == "error: message [condition 'wall']"


def test_the_condition_kinds_are_the_ones_the_compiler_dispatches():
    assert CONDITION_KINDS == {"dirichlet", "neumann", "robin", "interface", "initial", "data"}
