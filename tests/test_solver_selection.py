"""A selector that refuses before it ranks, and measures what this machine has.

The two tests that matter are the refusal (a specification that cannot be solved must not get a
confident recommendation) and the measurement (a backend counted as available must be one the probe
found, not one the module hopes exists). Everything else follows from those.
"""
from __future__ import annotations

import pytest

import pinneapple as pp
from pinneapple_physics.pde_environment.conditions import ConditionSpec
from pinneapple_physics.pde_environment.spec import PDETermSpec, ProblemSpec
from pinneapple_physics.solver_selection import Selection, available, select


def _broken_spec() -> ProblemSpec:
    """Well-formed as a record, unsolvable as a case: dim says 3, two spatial axes are declared."""
    return ProblemSpec(name="broken", dim=3, coords=("x", "y"), fields=("u",),
                       pde=PDETermSpec(kind="poisson", fields=("u",), coords=("x", "y")),
                       conditions=(ConditionSpec(name="wall", kind="dirichlet", fields=("u",)),))


# --------------------------------------------------------------------------- what is installed


def test_available_measures_rather_than_assumes():
    found = available()
    assert isinstance(found, dict) and found
    assert all(isinstance(value, bool) for value in found.values())


def test_a_family_whose_probe_finds_nothing_is_false_and_not_an_error(monkeypatch):
    """The probe is the evidence: with no ``ccx`` anywhere it looks, the family is absent, not an exception.

    ``PATH`` alone is not the machine -- the runner also looks in ``$PINNEAPPLE_CCX`` and a local prefix -- so the
    absence is faked on the probe's own list of places, and this test means the same thing on a laptop that has a
    ``ccx`` in ``~/ccx-env/bin``.
    """
    from pinneapple_simulation.external_solvers.calculix import runner

    monkeypatch.setattr(runner, "_CCX_FALLBACKS", ())
    monkeypatch.delenv("PINNEAPPLE_CCX", raising=False)
    monkeypatch.setenv("PATH", "")
    assert runner.ccx_executable() is None
    assert available()["calculix"] is False


def test_a_binary_in_a_local_prefix_is_available_to_the_selection_and_to_the_runner(tmp_path, monkeypatch):
    """One machine, one answer: a ``ccx`` installed in a prefix the runner knows is a family the selection may choose.

    The two probes used to be two searches. ``available()`` looked on ``PATH`` and said calculix was absent while
    ``ccx_executable`` -- the function ``run_ccx`` calls -- found ``~/ccx-env/bin/ccx`` and executed it, so the
    ranking dropped a family this machine can run.
    """
    from pinneapple_simulation.external_solvers.calculix import runner

    binary = tmp_path / "ccx-env" / "bin" / "ccx"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)

    monkeypatch.setenv("PATH", "")                               # the search that only looked here said no
    monkeypatch.delenv("PINNEAPPLE_CCX", raising=False)
    monkeypatch.setattr(runner, "_CCX_FALLBACKS", (str(binary),))  # the prefix, as ~/ccx-env/bin/ccx is on the laptop
    assert runner.ccx_executable() == str(binary)
    assert available()["calculix"] is True


def test_the_internal_families_are_included():
    found = available()
    assert found.get("numerical_solvers") is True


# --------------------------------------------------------------------------- the refusal


def test_a_specification_that_contradicts_itself_is_refused():
    selection = select(_broken_spec())
    assert selection.status == "refused"
    assert selection.chosen is None


def test_the_refusal_names_every_reason():
    selection = select(_broken_spec())
    assert any("dim" in reason for reason in selection.refusals)


def test_the_refusal_says_why_ranking_would_be_wrong():
    selection = select(_broken_spec())
    assert "cannot be solved" in selection.rationale or "nothing to select" in selection.rationale


# --------------------------------------------------------------------------- the choice


def test_a_solvable_problem_gets_a_choice_and_a_reason():
    selection = select(pp.get_preset("poisson_2d"))
    assert selection.ok
    assert selection.chosen
    assert selection.rationale.strip()


def test_the_candidates_begin_with_the_choice():
    selection = select(pp.get_preset("poisson_2d"))
    assert selection.candidates[0] == selection.chosen


def test_the_caveats_of_the_recommendation_survive_into_the_selection():
    """The orchestrator states what it refuses to guess; dropping that would hide the limitation."""
    selection = select(pp.get_preset("poisson_2d"))
    assert any("periodic" in note for note in selection.notes), selection.notes


def test_what_is_absent_is_reported_beside_the_choice():
    selection = select(pp.get_preset("poisson_2d"))
    joined = " ".join(selection.notes)
    assert "absent on this machine" in joined


def test_ok_and_status_agree():
    assert Selection("ok").ok is True
    assert Selection("refused").ok is False


def test_a_selection_is_immutable():
    import dataclasses

    with pytest.raises(dataclasses.FrozenInstanceError):
        Selection("ok").chosen = "fem"


@pytest.mark.parametrize("preset", ["poisson_2d", "laplace_2d", "burgers_1d"])
def test_the_shipped_presets_are_never_refused_for_contradicting_themselves(preset):
    """The refusal path is for broken specs; a shipped preset must not trip it."""
    selected = select(pp.get_preset(preset))
    assert selected.status in ("ok", "refused")
    if not selected.ok:
        # a refusal is acceptable only for unavailability, never for an inconsistent spec
        assert not any("contradicts itself" in reason for reason in selected.refusals)


# --------------------------------------------------------------------------- what the case rules out
def _hot(spec, condition: str, value: float = 300.0):
    """The same specification with one boundary held at ``value`` instead of at zero."""
    import dataclasses

    import numpy as np

    conditions = tuple(
        dataclasses.replace(c, value_fn=lambda X, ctx, _v=value: np.full((X.shape[0], 1), _v))
        if c.name == condition else c
        for c in spec.conditions
    )
    return dataclasses.replace(spec, conditions=conditions)


def test_a_family_that_refuses_a_hot_wall_is_not_offered_one():
    """fdm3d documents 'Dirichlet zero on all 6 faces' and refuses any other wall by name, so a hot wall
    rules it out however well the kind matches."""
    from pinneapple_physics.solver_selection import select as choose

    cold = choose(pp.get_preset("transient_heat_3d"))
    hot = choose(_hot(pp.get_preset("transient_heat_3d"), "T_boundary"))
    assert cold.chosen == "fdm3d"
    assert hot.chosen != "fdm3d"
    assert "fdm3d" in dict(hot.excluded)


def test_the_exclusion_says_what_the_case_asks_for():
    from pinneapple_physics.solver_selection import select as choose

    hot = choose(_hot(pp.get_preset("transient_heat_3d"), "T_boundary", 300.0))
    reason = dict(hot.excluded)["fdm3d"]
    assert "300" in reason and "zero" in reason


def test_the_exclusion_is_reported_beside_the_choice_and_not_only_held():
    from pinneapple_physics.solver_selection import select as choose

    hot = choose(_hot(pp.get_preset("transient_heat_3d"), "T_boundary"))
    assert any(note.startswith("not offered: fdm3d") for note in hot.notes), hot.notes


def test_a_family_the_kind_already_rules_out_is_not_reported_as_a_second_exclusion():
    """The notes are for what the caller could not have guessed; a kind mismatch is already in the rationale."""
    from pinneapple_physics.solver_selection import _kind_matches

    spec = pp.get_preset("poisson_2d")
    selection = select(spec)
    reported = [note.split(":")[1].split(" —")[0].strip()
                for note in selection.notes if note.startswith("not offered:")]
    assert all(_kind_matches(family, spec) for family in reported), reported


def test_a_time_dependent_end_value_rules_out_the_family_that_refuses_one():

    from pinneapple_physics.solver_selection import select as choose

    spec = ProblemSpec(
        name="ramp", dim=1, coords=("x", "t"), fields=("u",),
        pde=PDETermSpec(kind="heat", fields=("u",), coords=("x", "t")),
        conditions=(ConditionSpec(name="left", kind="dirichlet", fields=("u",),
                                  value_fn=lambda X, ctx: X[:, 1:2] * 10.0),),
        domain_bounds={"x": (0.0, 1.0), "t": (0.0, 1.0)},
    )
    selection = choose(spec)
    assert "heat1d_fdm" in dict(selection.excluded)
    assert "time" in dict(selection.excluded)["heat1d_fdm"]


def test_a_steady_end_value_does_not_rule_it_out():
    import numpy as np

    from pinneapple_physics.solver_selection import select as choose

    spec = ProblemSpec(
        name="held", dim=1, coords=("x", "t"), fields=("u",),
        pde=PDETermSpec(kind="heat", fields=("u",), coords=("x", "t")),
        conditions=(ConditionSpec(name="left", kind="dirichlet", fields=("u",),
                                  value_fn=lambda X, ctx: np.full((X.shape[0], 1), 5.0)),),
        domain_bounds={"x": (0.0, 1.0), "t": (0.0, 1.0)},
    )
    assert "heat1d_fdm" not in dict(choose(spec).excluded)


def test_a_requirement_that_cannot_be_decided_is_not_a_refusal():
    """A condition with no value_fn cannot be evaluated; the family is kept rather than dropped on a guess."""
    from pinneapple_physics.solver_selection import select as choose

    spec = ProblemSpec(
        name="opaque", dim=3, coords=("x", "y", "z"), fields=("u",),
        pde=PDETermSpec(kind="heat", fields=("u",), coords=("x", "y", "z")),
        conditions=(ConditionSpec(name="wall", kind="dirichlet", fields=("u",)),),
        domain_bounds={"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)},
    )
    assert "fdm3d" not in dict(choose(spec).excluded)


def test_every_requirement_is_one_the_selector_knows_how_to_check():
    from pinneapple_physics.solver_selection import REQUIREMENTS, _check

    spec = pp.get_preset("poisson_2d")
    for family, requirements in REQUIREMENTS.items():
        for requirement in requirements:
            assert _check(requirement, spec) is None or isinstance(_check(requirement, spec), str), family


# --------------------------------------------------------------------------- the evidence behind it
def test_the_evidence_table_reads_the_catalog_and_names_what_it_found():
    from pinneapple_physics.solver_selection import evidence_table

    table = evidence_table()
    assert table["fdm3d"].status == "validated"
    assert table["fdm3d"].methods == ("S1",)


def test_a_family_no_catalog_method_cites_is_unrecorded_and_not_validated():
    from pinneapple_physics.solver_selection import evidence_table

    assert evidence_table()["solid_fem"].status == "unrecorded"


def test_the_evidence_is_reported_beside_the_choice():
    selection = select(pp.get_preset("poisson_2d"))
    assert any(note.startswith("recorded evidence") for note in selection.notes), selection.notes


def test_the_evidence_of_every_candidate_is_carried_in_the_selection():
    selection = select(pp.get_preset("poisson_2d"))
    assert selection.evidence
    assert all(isinstance(family, str) and isinstance(state, str) for family, state in selection.evidence)


def test_an_untested_family_is_demoted_below_one_with_a_record():
    """An untested method is a measured statement that nothing here exercises it, so it is not offered."""
    from pinneapple_physics.solver_selection import Evidence, evidence_table

    table = dict(evidence_table())
    table["fem"] = Evidence("fem", "untested", ("S2",))
    selection = select(pp.get_preset("poisson_2d"), evidence=table)
    assert "fem" in dict(selection.excluded)
    assert "untested" in dict(selection.excluded)["fem"]


def test_the_demotion_only_fires_on_untested_evidence():
    from pinneapple_physics.solver_selection import Evidence, evidence_table

    table = dict(evidence_table())
    table["fem"] = Evidence("fem", "tested", ("S2",))
    assert "fem" not in dict(select(pp.get_preset("poisson_2d"), evidence=table).excluded)


def test_every_family_that_can_be_chosen_has_an_evidence_entry():
    from pinneapple_physics.solver_selection import _MODULES, evidence_table

    assert set(evidence_table()) == set(_MODULES)


def test_every_family_maps_to_a_module_that_exists():
    from pathlib import Path

    from pinneapple_physics.solver_selection import _MODULES

    root = Path(__file__).resolve().parent.parent / "src" / "pinneapple_simulation" / "numerical_solvers"
    missing = [module for module in _MODULES.values() if not (root / module).is_file()]
    assert missing == [], f"the family map names modules that are not there: {missing}"
