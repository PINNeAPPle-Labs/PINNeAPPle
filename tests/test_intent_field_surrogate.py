"""The field rung of a physics_ai study: a model of the solution field, at equal budget and held to the physics.

These tests are written against what the rung promises rather than how it is coded: the cheap response surface is
still what a study gets unless it asks for the field one; the field rung exports the solver's own solution and trains
the library's candidates on it at one budget and one split; every candidate's prediction goes through the residual,
boundary and conservation gates; and the decision follows those gates, not the relative L2 -- a model that is close
and breaks the equation is not reported as the answer.
"""
from __future__ import annotations

import numpy as np
import pytest

import pinneapple_intent as I
from pinneapple_data.schema import run_gates
from pinneapple_intent import field as F
from pinneapple_intent.families.heat_wall import WALL
from pinneapple_veriphysics.surrogate_gates import (
    RESIDUALS,
    conduction_residual,
    run_surrogate_gates,
)

WALL_TEXT = "a 12 mm homogeneous wall with k = 200 W/mK, 300 degC inside and air at 25 degC outside with h = 12 W/m2K, emissivity = 0.01"

# The rung's budget, shrunk so the suite stays fast. The same code path, the same protocol: fewer walls, fewer points
# and a smaller optimiser budget. The decisions below are the ones this budget produces, measured, not asserted from
# a tolerance that was widened until they held.
SMALL = {"designs": 20, "points": 12, "cells": 10, "steps": 40, "seeds": 1, "methods": ("ridge", "mlp")}


def linear_sweep(n: int = 12, p: int = 16, slope: float = 20.0) -> F.FieldSweep:
    """A sweep whose field is exactly linear in the coordinate: the equation holds to rounding, by construction."""
    xi = np.linspace(0.0, 1.0, p)
    designs = np.linspace(0.006, 0.018, n).reshape(-1, 1)
    values = slope * designs * xi[None, :]
    return F.FieldSweep(
        designs=designs, design_names=["thickness"], values=values, value_name="drop", value_unit="K",
        coords=xi, coord_name="x", qoi_name="cold", qoi_of=lambda field: np.asarray(field)[:, -1],
        pde={"type": "poisson_1d", "coords": {"x": "x"}, "coefficients": {"k": 1.0, "f": 0.0}},
        equation="conduction", boundary={"region": "x_low", "value": 0.0},
        governing="d2(drop)/dx2 = 0", source="a linear profile", citation="a test fixture")


def small_budget(**overrides) -> dict:
    return {**WALL.FIELD_BUDGET, **SMALL, **overrides}


# ============================================================================================ the kind on the rung
def test_the_surrogate_rung_says_which_kind_it_trains_and_the_cheap_one_is_the_default():
    cheap = I.compile_study(WALL_TEXT, mode=I.MODE_PHYSICS_AI)
    rung = next(r for r in cheap.ladder if r.name == I.SURROGATE)
    assert cheap.surrogate_kind == I.SURROGATE_RESPONSE_SURFACE and rung.surrogate_kind == I.SURROGATE_RESPONSE_SURFACE
    assert "a regression fitted to it" in rung.method

    field = I.compile_study(WALL_TEXT, mode=I.MODE_PHYSICS_AI, surrogate_kind=I.SURROGATE_FIELD)
    field_rung = next(r for r in field.ladder if r.name == I.SURROGATE)
    assert field.surrogate_kind == I.SURROGATE_FIELD and field_rung.surrogate_kind == I.SURROGATE_FIELD
    assert "PhysicsDataBundle" in field_rung.method and "equal budget" in field_rung.method
    assert "pinneapple_arena.regimes" in field_rung.modules and field_rung.availability() == (True, "")

    # the document carries the kind, and reading it back keeps it: a replay of a field run trains a field model
    reloaded = I.StudyContract.from_dict(field.to_dict())
    assert reloaded.surrogate_kind == I.SURROGATE_FIELD
    assert next(r for r in reloaded.ladder if r.name == I.SURROGATE).surrogate_kind == I.SURROGATE_FIELD
    assert I.StudyContract.from_dict(cheap.to_dict()).surrogate_kind == I.SURROGATE_RESPONSE_SURFACE

    with pytest.raises(ValueError):
        I.compile_study(WALL_TEXT, mode=I.MODE_PHYSICS_AI, surrogate_kind="magic")
    # asking a simulation-mode contract which field surrogate it would train does not give it one
    simulation = I.compile_study(WALL_TEXT)
    assert I.SURROGATE not in simulation.rung_names
    assert I.SURROGATE not in simulation.with_surrogate_kind(I.SURROGATE_FIELD).rung_names


# ============================================================================================ the export
def test_the_sweep_exports_a_bundle_the_data_gates_accept():
    sweep = linear_sweep()
    bundle = sweep.bundle()
    report = run_gates(bundle)
    assert report.ok, report.summary()
    assert sorted(bundle.axes) == ["case", "x"]
    assert bundle.field_array("drop").shape == sweep.values.shape
    assert bundle.manifest.fields.get("drop").unit == "K"
    # a steady field has no time axis, so conservation along time is "not run" -- never "passed"
    assert report.get("conservation").status == "not run"
    assert report.get("reference").status == "not run"
    # the Dirichlet condition the boundary gate reads is part of the export
    declared = bundle.manifest.physics.boundary_conditions
    assert [bc.region for bc in declared] == ["x_low"] and declared[0].value == 0.0


def test_the_bundle_refuses_a_field_that_does_not_match_its_coordinates():
    sweep = linear_sweep()
    with pytest.raises(ValueError):
        sweep.bundle(np.zeros((3, 7)))
    with pytest.raises(ValueError):
        F.FieldSweep(designs=np.zeros((4, 1)), design_names=["thickness"], values=np.zeros((5, 4)), value_name="drop",
                     coords=np.linspace(0, 1, 4))


# ============================================================================================ the physics gates
def test_the_conduction_residual_reads_the_curvature_a_steady_field_must_not_have():
    sweep = linear_sweep()
    assert "conduction" in RESIDUALS and RESIDUALS["conduction"] is conduction_residual
    linear = run_surrogate_gates(sweep.bundle(), field="drop", gates=("residual", "boundary"),
                                 equation="conduction", axes=("case", "x"))
    assert linear.get("residual").passed is True and linear.get("residual").value < 1e-6
    assert linear.get("boundary").passed is True

    curved = sweep.values + 0.2 * sweep.values.max() * sweep.coords[None, :] ** 2
    bent = run_surrogate_gates(sweep.bundle(curved), field="drop", gates=("residual",),
                               equation="conduction", axes=("case", "x"))
    assert bent.get("residual").passed is False and bent.get("residual").value > 0.1
    # the same field read with the transient convention the module defaults to cannot be asked the question
    wrong_axes = run_surrogate_gates(sweep.bundle(), field="drop", gates=("residual",), equation="conduction")
    assert wrong_axes.get("residual").status == "not run"


def test_a_candidate_with_the_smallest_error_but_a_failed_gate_is_not_selected():
    passed = {"residual": {"value": 0.01, "limit": 0.1, "passed": True},
              "accuracy": {"value": 0.01, "limit": 0.05, "passed": True}}
    failed = {"residual": {"value": 2.0, "limit": 0.1, "passed": False},
              "accuracy": {"value": 1e-4, "limit": 0.05, "passed": True}}
    honest = F.FieldCandidate("honest", rel_l2=0.01, gates=dict(passed))
    closer = F.FieldCandidate("closer but wrong", rel_l2=1e-4, gates=dict(failed))
    assert closer.failed_gates == ["residual"] and closer.passes_gates is False
    assert F.select([honest, closer]) == "honest"
    assert F.select([closer]) == ""          # nothing eligible: the rung says so, it does not pick the best of them
    assert F.select([honest, F.FieldCandidate("no gates", rel_l2=1e-9)]) == "honest"


# ============================================================================================ the comparison
def test_the_field_rung_compares_at_equal_budget_and_gates_every_prediction():
    contract = I.compile_study(WALL_TEXT, mode=I.MODE_PHYSICS_AI, surrogate_kind=I.SURROGATE_FIELD)
    measurement = WALL.evaluate(I.SURROGATE, contract,
                                options={f"field_{key}": value for key, value in SMALL.items()})
    assert measurement.ran, measurement.reason

    # the numbers the rung reports, and the table it reports them in
    assert 0.0 < measurement.outputs["held_out_relative_l2"] < 0.05
    assert measurement.outputs["held_out_qoi_error"] < 0.05
    assert measurement.outputs["n_held_out"] >= 2
    assert measurement.outputs["optimiser_steps"] == SMALL["steps"]
    assert measurement.outputs["seeds"] == SMALL["seeds"]
    assert "equal-budget" in measurement.table_caption
    rows = {row["method"]: row for row in measurement.table}
    assert {"the solver's own fields", "ridge", "mlp", "response_surface"} <= set(rows)

    # the solver's own fields pass the gates they are the floor of: a gate its reference cannot pass decides nothing
    assert "FAIL" not in rows["the solver's own fields"]["physics gates"]

    # the winner kept the physics, and is the one the rule selects
    selected = [method for method, row in rows.items() if row["selected"] == "yes"]
    assert selected == ["ridge"]
    assert rows["ridge"]["physics gates"].count("pass") == 4

    # and a candidate that is close in the field's own L2 but breaks the equation is not selected, however small the
    # error is: this is the case the rung exists for
    mlp_l2 = float(rows["mlp"]["held-out relative L2"].split()[0])
    assert mlp_l2 < 0.05 and "accuracy=pass" in rows["mlp"]["physics gates"]
    assert "residual=FAIL" in rows["mlp"]["physics gates"] and rows["mlp"]["selected"] == ""

    # the cheap rung is scored on the same held-out designs, so the table answers "was it worth it"
    assert measurement.outputs["response_surface_qoi_error"] > 0.0
    assert any("quantity of interest" in note for note in measurement.notes)
    # every checkline the study will decide on is here, and they passed for this budget
    assert [c["name"] for c in measurement.checks if not c["passed"]] == []


def test_the_residual_limit_is_the_solver_s_own_floor_and_not_a_fixed_number():
    # A coarse grid puts a large discretisation error into the solver's own fields. The gate is then judged against
    # that floor, not against the module's 0.1: a limit the reference itself could not meet decides nothing.
    contract = I.compile_study(WALL_TEXT, mode=I.MODE_PHYSICS_AI, surrogate_kind=I.SURROGATE_FIELD)
    measurement = WALL.evaluate(I.SURROGATE, contract,
                                options={**{f"field_{k}": v for k, v in SMALL.items()}, "field_cells": 2})
    residual = next(c for c in measurement.checks if "conduction residual" in c["name"])
    floor = measurement.outputs["residual_floor"]
    assert residual["limit"] == pytest.approx(2.0 * floor)
    assert residual["limit"] > 0.1                      # above the default: this grid sets the limit
    assert floor <= residual["limit"]
    assert "2 times the residual of the solver's own fields" in " ".join(measurement.notes)
    reference_row = next(row for row in measurement.table if row["method"] == "the solver's own fields")
    assert reference_row["physics gates"].count("pass") == 4


# ============================================================================================ the run and its decision
def test_a_study_in_physics_ai_field_mode_reports_the_table_and_decides_on_it(monkeypatch, tmp_path):
    monkeypatch.setattr(WALL, "FIELD_BUDGET", small_budget())
    run = I.study(WALL_TEXT, mode=I.MODE_PHYSICS_AI, surrogate_kind=I.SURROGATE_FIELD, rungs=(I.SURROGATE,),
                  out_dir=str(tmp_path))
    assert isinstance(run, I.StudyRun), run
    assert run.decision == "APPROVED", [c for c in run.checks if not c["passed"]]
    assert run.measurements[I.SURROGATE].table
    names = [c["name"] for c in run.checks]
    assert any("held out of its fit" in name for name in names)
    assert any("conduction residual" in name for name in names)

    report = open(run.files["report"], encoding="utf-8").read()
    assert "surrogate `field`" in report                 # the mode line names the kind
    assert "## The equal-budget table" in report and "| ridge |" in report and "| mlp |" in report
    assert "same split, the same optimiser budget" in report


def test_the_decision_is_review_when_no_field_model_keeps_the_physics(monkeypatch):
    # A tolerance no candidate can meet: the accuracy gate is exact. What is being tested is not the tolerance but
    # where the decision comes from -- the reported field error stays small and the study is still not approved.
    monkeypatch.setattr(WALL, "FIELD_BUDGET", small_budget(tolerance=0.0))
    run = I.study(WALL_TEXT, mode=I.MODE_PHYSICS_AI, surrogate_kind=I.SURROGATE_FIELD, rungs=(I.SURROGATE,))
    assert run.decision == "REVIEW"
    failed = [c for c in run.checks if not c["passed"]]
    accuracy = next(c for c in failed if "held out of its fit" in c["name"])
    assert 0.0 < accuracy["value"] < 5e-3                 # a small relative L2 ...
    assert accuracy["limit"] == 0.0
    selection = next(c for c in run.checks if "selected by the stated rule" in c["name"])
    assert selection["passed"] is False
    assert selection["value"] == "ridge" or selection["value"] is None
    assert selection["limit"] == "none eligible"


def test_the_field_rung_replays_exactly(monkeypatch, tmp_path):
    """The rung gets the same optimiser steps and the same seeds, so it is a run someone else can rebuild."""
    monkeypatch.setattr(WALL, "FIELD_BUDGET", small_budget())
    run = I.study(WALL_TEXT, mode=I.MODE_PHYSICS_AI, surrogate_kind=I.SURROGATE_FIELD, rungs=(I.SURROGATE,),
                  out_dir=str(tmp_path))
    result = I.replay(str(tmp_path), out_dir=str(tmp_path / "again"))
    assert result.differences == [], result.to_dict()
    assert result.run.contract.id == run.contract.id
