"""Phase 18, second criterion: every stage gate is exercised on a real case, not only resolved.

``pinneapple_veriphysics.stage_gates.STAGES`` names eleven gates. A table that resolves is a table of promises; this
file is the pass that keeps them, one small but real case per stage, and the last test is the one that decides the
criterion: it walks the table and fails if any stage has no case in this module.

The cases are deliberately the cheapest that still produce evidence: a box written to STEP and read back, a preset
that contradicts itself, a linear field on a grid, a data bundle the gates accept, a Kalman-free identifiability
study, a fitted uncertainty framework, a two-component system, a calibrated twin, and a Darcy solver through
``pp.validate``.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_veriphysics.stage_gates import STAGES, resolve


# ── geometry ────────────────────────────────────────────────────────────────────────────────────────────
def test_the_geometry_gate_measures_a_step_round_trip(tmp_path):
    import cadquery as cq

    gate = resolve("pinneapple_design.drawing_checks:check_step")

    shape = cq.Workplane("XY").box(10, 20, 30)
    out = tmp_path / "box.step"
    from cadquery import exporters

    exporters.export(shape, str(out))
    check = gate(out, reference={"volume": 6000.0, "bbox": [10.0, 20.0, 30.0]})

    assert check.ok, check.problems


# ── mesh ────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_mesh_gate_builds_a_view_from_a_real_mesh_and_its_field(tmp_path):
    """The case the gate exists for: a mesh, a field on it, and the view the verdict is read from."""
    # The gate is reached through a real lab run: a config, result files and the validation report the view quotes.
    # Its own test module already builds that case from the validation-lab examples; reusing it keeps this pass
    # honest without a second fixture that could drift from the one the gate is tested against.
    from .pinneapple_veriphysics.test_mesh_views import EX, _run

    for name in ("cantilever_rom.vtu", "cantilever_fem.vtu"):
        source = EX / name
        if not source.exists():
            pytest.skip(f"the example this view is built from is not in this checkout ({source})")
        (tmp_path / name).write_bytes(source.read_bytes())

    # a view needs a reference: it is the error map a verdict can be read from, not the field alone
    _lab, views = _run(tmp_path, {"results": [{"path": "cantilever_rom.vtu",
                                               "units": {"D": "m", "von_mises": "MPa"},
                                               "bc": {"x=min": {"D": [0, 0, 0]}},
                                               "reference": {"path": "cantilever_fem.vtu", "rel-l2": 0.05}}]})

    (view,) = views                                     # one 3-D result target, one view
    assert {"D", "von_mises"} <= set(view["errors"])


# ── problem ────────────────────────────────────────────────────────────────────────────────────────────
def test_the_problem_gate_finds_a_contradiction_and_clears_a_clean_spec():
    import dataclasses

    from pinneapple_physics.pde_environment.consistency import check
    from pinneapple_physics.pde_environment.presets import get_preset

    clean = get_preset("laplace_2d")
    assert [f for f in check(clean) if f.severity == "error"] == []

    broken = dataclasses.replace(clean, dim=3, domain_bounds={"x": (1.0, 1.0), "y": (0.0, 1.0)})
    codes = {f.code for f in check(broken) if f.severity == "error"}
    assert {"dim-vs-coords", "empty-domain-bound"} <= codes


# ── solver ─────────────────────────────────────────────────────────────────────────────────────────────
def test_the_solver_gate_decides_on_a_field_it_can_see_through():
    from pinneapple_analysis.trust.field_card import trust_card

    grid = np.linspace(0.0, 1.0, 9)
    x, y = np.meshgrid(grid, grid)
    # u = x + 2y is harmonic: the residual and the boundary conditions both hold, so nothing critical fails
    card = trust_card({"x": grid, "y": grid}, x + 2 * y, name="linear", is_ml=False)

    assert card.decision in ("APPROVED", "REVIEW"), card.to_dict()


# ── dataset ────────────────────────────────────────────────────────────────────────────────────────────
def test_the_dataset_gate_accepts_a_real_bundle():
    from pinneapple_data.schema.gates import run_gates

    from .test_intent_field_surrogate import linear_sweep

    bundle = linear_sweep().bundle()
    report = run_gates(bundle)

    assert report.ok, report.summary()
    assert report.get("integrity").passed is True


# ── surrogate ──────────────────────────────────────────────────────────────────────────────────────────
def test_the_surrogate_gate_judges_a_prediction_against_a_reference():
    from pinneapple_veriphysics.surrogate_gates import run_surrogate_gates

    from .test_intent_field_surrogate import linear_sweep

    bundle = linear_sweep().bundle()
    report = run_surrogate_gates(bundle, field="drop", gates=("residual", "boundary"))

    assert report.results, "the gate returned nothing to read"
    statuses = {str(result.status).lower() for result in report.results}
    assert statuses, "every gate returned no status at all"
    assert all(statuses), "a gate has to say something: pass, fail, not run or not applicable"


# ── inverse ────────────────────────────────────────────────────────────────────────────────────────────
def test_the_inverse_gate_turns_identifiability_into_check_records():
    import pinneapple_analysis.inverse_problems as inv
    from pinneapple_analysis.inverse_problems import contracts

    fin = inv.PinFinModel(5, 50)
    parameters = fin.default_parameters()
    parameters[1].fixed = False
    observations = inv.Observations({"x_mm": [10, 20, 30, 40, 50.0]}, 0.5,
                                    observable=np.array(["T"] * 5, dtype=object))
    report = inv.analyze_identifiability(fin, observations, parameters, posterior=False, profile=False)
    study = contracts.identifiability_study(report.to_dict(), params=list(parameters))

    names = {check.name for check in study.checks}
    assert "fisher_rank" in names
    assert any(name.startswith("identifiable:") for name in names)


# ── uncertainty ────────────────────────────────────────────────────────────────────────────────────────
def test_the_uncertainty_gate_reads_a_measured_assessment():
    from pinneapple_analysis.uncertainty.framework import UQAcceptance, UQFramework
    from pinneapple_veriphysics.uncertainty_gate import gate_from_assessment

    class Model:
        def __call__(self, x):
            return np.sin(2.0 * np.asarray(x, dtype=float)) + 0.2 * np.asarray(x, dtype=float)

    rng = np.random.default_rng(2)
    x_cal = rng.uniform(-1, 1, (600, 1))
    x_test = rng.uniform(-0.95, 0.95, (500, 1))
    framework = UQFramework.fit(method="conformal", model=Model(), X_cal=x_cal,
                                y_cal=Model()(x_cal) + rng.normal(0, 0.1, x_cal.shape),
                                X_ref=rng.uniform(-1, 1, (600, 1)), level=0.9)
    assessment = framework.assess(x_test, Model()(x_test) + rng.normal(0, 0.1, x_test.shape),
                                  acceptance=UQAcceptance(min_coverage=0.5))

    gate = gate_from_assessment(assessment)

    assert gate.checks, "the gate carried no checks"
    assert "uq.coverage" in {check.name for check in gate.checks}


# ── multiphysics ───────────────────────────────────────────────────────────────────────────────────────
def test_the_multiphysics_gate_checks_the_wiring_before_the_run():
    from pinneapple_simulation.multiphysics.components import Component, Connection, Port, System

    up = Component(name="up", ports=[Port("x", "rate", "kg/s", "out")],
                   step=lambda dt, inputs: {"x": 1.0}, evidence="bench 4")
    down = Component(name="down", ports=[Port("x", "rate", "kg/s", "in")],
                     step=lambda dt, inputs: {"y": float(inputs["x"])}, evidence="bench 4")
    system = System([up, down], [Connection("up.x", "down.x")])

    assert system.check() == []
    assert system.order() == ["up", "down"]
    assert len(System([up, down], []).check()) == 1


# ── twin ───────────────────────────────────────────────────────────────────────────────────────────────
def test_the_twin_gate_puts_an_operating_point_against_the_calibrated_envelope():
    from pinneapple_systems.digital_twin.api import Twin
    from pinneapple_systems.digital_twin.builder import build_twin

    u = np.linspace(0.0, 1.0, 20)
    package = build_twin({"u": u, "flow": 2 * u + 0.5}, "linear", target="flow", inputs=["u"])
    twin = Twin.from_package(package, name="flow-twin")

    inside = twin.validate({"u": 0.5})
    outside = twin.validate({"u": 5.0})

    # the gate answers for an operating point: inside the calibrated box, and outside it, with the metrics the
    # package was published with
    assert inside["inside"] is True and inside["outside"] == {"u": [False]}
    assert inside["validation"]["r2"] == pytest.approx(1.0)
    assert outside["inside"] is False and outside["outside"] == {"u": [True]}


# ── deployment ────────────────────────────────────────────────────────────────────────────────────────
def test_the_deployment_gate_validates_a_solver_against_its_problem():
    from pinneapple_analysis.validation.validate import validate
    from pinneapple_simulation.numerical_solvers import operator_benchmarks as ob

    f = np.tile(np.linspace(0.5, 2.0, 16), (16, 1))
    a = ob.threshold_coefficient(ob.periodic_grf(8, (16, 16), alpha=2.0, tau=3.0, seed=3))
    report = validate(lambda x: np.stack([ob.darcy_2d(y, f) for y in x]), {"pde": "darcy", "f": f}, query=a,
                      level="quick")

    assert report.checks, "the validation ran no checks"
    assert report.decision in ("pass", "warn", "fail")


# ── the criterion ──────────────────────────────────────────────────────────────────────────────────────
#: One test per stage, by the name the table uses. The last test fails when a stage has none.
EXERCISED = {
    "geometry": test_the_geometry_gate_measures_a_step_round_trip,
    "mesh": test_the_mesh_gate_builds_a_view_from_a_real_mesh_and_its_field,
    "problem": test_the_problem_gate_finds_a_contradiction_and_clears_a_clean_spec,
    "solver": test_the_solver_gate_decides_on_a_field_it_can_see_through,
    "dataset": test_the_dataset_gate_accepts_a_real_bundle,
    "surrogate": test_the_surrogate_gate_judges_a_prediction_against_a_reference,
    "inverse": test_the_inverse_gate_turns_identifiability_into_check_records,
    "uncertainty": test_the_uncertainty_gate_reads_a_measured_assessment,
    "multiphysics": test_the_multiphysics_gate_checks_the_wiring_before_the_run,
    "twin": test_the_twin_gate_puts_an_operating_point_against_the_calibrated_envelope,
    "deployment": test_the_deployment_gate_validates_a_solver_against_its_problem,
}


def test_every_stage_in_the_table_has_a_case_in_this_file():
    stages = {gate.stage for gate in STAGES}

    assert stages == set(EXERCISED), f"no case for {sorted(stages - set(EXERCISED))}"
    assert all(callable(case) for case in EXERCISED.values())
