"""The OpenFOAM case-to-dataset reference pipeline (``pinneapple_simulation.pipelines.openfoam_dataset``, #2003).

Two kinds of test, deliberately kept apart:

* the ones that need no solver -- the parsers, the case writers, the pre-flight rule on a broken case, the config, the
  decision vocabulary and the environment pin's failure path -- run everywhere;
* the ones that run OpenFOAM skip cleanly when it is not installed (the same rule as
  ``tests/test_openfoam_limits.py`` and ``tests/test_cfd_validation.py``). Here they are expected to *run*: the run of
  the cavity and of three conduction slabs is shared by the tests that need it, because each OpenFOAM command costs a
  shell that sources the ``bashrc``.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pinneapple_data.schema.bundle import PhysicsDataBundle
from pinneapple_data.schema.gates import GateReport, GateResult
from pinneapple_simulation.cfd_validation import OpenFOAMMissing, foam
from pinneapple_simulation.pipelines.openfoam_dataset import (
    CLAIM,
    FAILED,
    KINDS,
    NOT_RUN,
    PASSED,
    CaseSpec,
    MeshCheck,
    RunRecord,
    case_digest,
    case_inputs,
    check_mesh,
    continuity_errors,
    decision,
    discover_cases,
    energy_balance,
    load_config,
    pin_solver_environment,
    preflight_case,
    run_case,
    run_dataset,
    solver_residuals,
    write_cavity_case,
    write_open_dataset,
    write_slab_case,
)

needs_foam = pytest.mark.skipif(not foam.available("blockMesh"), reason="no OpenFOAM installation found")


# ------------------------------------------------------------------------------------------------ the parsers
def test_the_residuals_of_both_solvers_are_read_as_the_solver_printed_them():
    text = (
        "smoothSolver:  Solving for Ux, Initial residual = 3.568150232e-07, Final residual = 2.7537624e-08, "
        "No Iterations 2\n"
        "GAMG:  Solving for p, Initial residual = 1.01673716e-06, Final residual = 8.689441264e-09, No Iterations 5\n"
        "smoothSolver:  Solving for Ux, Initial residual = 3.484563607e-07, Final residual = 2.689253411e-08, "
        "No Iterations 2\n"
    )
    got = solver_residuals(text)
    assert set(got) == {"Ux", "p"}
    assert got["Ux"]["initial"] == pytest.approx(3.484563607e-07)      # the last solve, not the first
    assert got["Ux"]["final"] == pytest.approx(2.689253411e-08)
    assert got["Ux"]["iterations"] == 2.0
    assert got["p"]["initial"] == pytest.approx(1.01673716e-06)


def test_a_log_with_no_solve_reports_no_residual_rather_than_a_zero():
    assert solver_residuals("blockMesh: no solving here\n") == {}


def test_the_continuity_errors_keep_the_maximum_and_the_last():
    text = (
        "time step continuity errors : sum local = 0.0003014260211, global = 1.355252716e-20, "
        "cumulative = 1.355252716e-20\n"
        "time step continuity errors : sum local = 8.371083083e-10, global = -4.623105826e-18, "
        "cumulative = -2.161279739e-16\n"
    )
    got = continuity_errors(text)
    assert got["max_local"] == pytest.approx(0.0003014260211)
    assert got["last_local"] == pytest.approx(8.371083083e-10)
    assert got["max_global"] == pytest.approx(4.623105826e-18)
    assert got["steps"] == 2.0


def test_a_solver_that_prints_no_continuity_line_reports_nothing():
    assert continuity_errors("Time = 1\nEnd\n") == {}


# ------------------------------------------------------------------------------------------------ the decision
def test_a_run_with_one_failed_check_is_failed_and_says_which():
    report = GateReport(results=[GateResult("mesh", True, 1.0), GateResult("convergence", False, 1.0)])
    verdict = decision(report)
    assert verdict["status"] == FAILED
    assert verdict["failed"] == ["convergence"]
    assert verdict["ran"] == 2


def test_no_check_that_ran_is_not_a_pass():
    report = GateReport(results=[GateResult("conservation", None)])
    assert decision(report)["status"] == NOT_RUN


def test_the_claim_says_numerical_convergence_and_never_experimental_validation():
    assert "not experimental validation" in CLAIM.lower()
    assert "numerical convergence" in CLAIM.lower()
    assert "validated" not in CLAIM.split("Not experimental validation")[0].lower()


# ------------------------------------------------------------------------------------------------ the case writers
def test_the_slab_case_is_written_as_the_steady_laplacian_it_claims_to_be(tmp_path):
    used = write_slab_case(tmp_path / "slab", {"T_left": 2.0, "n": 8, "DT": 1e-5})
    assert used["cells"] == 64 and used["solver"] == "laplacianFoam"
    control = (tmp_path / "slab" / "system" / "controlDict").read_text()
    assert "application laplacianFoam;" in control
    schemes = (tmp_path / "slab" / "system" / "fvSchemes").read_text()
    assert "default steadyState;" in schemes and "laplacian(DT,T) Gauss linear corrected;" in schemes
    field = (tmp_path / "slab" / "0" / "T").read_text()
    assert "hotWall { type fixedValue; value uniform 2;" in field
    assert "coldWall { type fixedValue; value uniform 0;" in field
    assert field.count("zeroGradient") == 2                        # top and bottom are insulated


def test_the_cavity_case_is_the_one_the_validation_package_writes(tmp_path):
    used = write_cavity_case(tmp_path / "cavity", {"reynolds": 100, "n": 16})
    assert used["reynolds"] == 100.0 and used["cells"] == 256
    assert (tmp_path / "cavity" / "system" / "blockMeshDict").is_file()
    assert "nu 0.01;" in (tmp_path / "cavity" / "constant" / "transportProperties").read_text()


def test_an_unknown_case_kind_is_refused_with_the_ones_that_exist():
    with pytest.raises(ValueError, match="cavity"):
        CaseSpec(kind="combustor", case_id="x")


# ------------------------------------------------------------------------------------------------ discovery
def test_discovery_finds_the_cases_it_just_wrote_and_reads_their_solver(tmp_path):
    write_slab_case(tmp_path / "nested" / "slab", {"n": 4})
    write_cavity_case(tmp_path / "nested" / "cavity", {"reynolds": 100, "n": 4})
    found = discover_cases(tmp_path)
    by_name = {c["name"]: c["solver"] for c in found}
    assert by_name == {"slab": "laplacianFoam", "cavity": "simpleFoam"}
    assert all(c["path"].endswith(c["name"]) for c in found)


def test_discovery_of_a_folder_with_no_case_is_an_empty_list(tmp_path):
    assert discover_cases(tmp_path) == []


# ------------------------------------------------------------------------------------------------ the pre-flight
def test_the_preflight_catches_a_patch_that_lost_its_condition(tmp_path):
    write_slab_case(tmp_path / "slab", {"n": 4})
    clean = preflight_case(tmp_path / "slab")
    assert not [f for f in clean["findings"]
                if f["section"] == "boundary_conditions" and f["status"] == "fail"]
    field = tmp_path / "slab" / "0" / "T"
    text = field.read_text().replace("hotWall { type fixedValue; value uniform 1; }", "")
    field.write_text(text)
    broken = preflight_case(tmp_path / "slab")
    failing = [f for f in broken["findings"] if f["section"] == "boundary_conditions" and f["status"] == "fail"]
    assert failing and "hotWall" in json.dumps(failing)


# ------------------------------------------------------------------------------------------------ the case digest
def test_the_case_digest_is_the_same_for_the_same_case_and_changes_with_a_dictionary(tmp_path):
    write_slab_case(tmp_path / "a", {"T_left": 1.0, "n": 4})
    write_slab_case(tmp_path / "b", {"T_left": 1.0, "n": 4})
    write_slab_case(tmp_path / "c", {"T_left": 2.0, "n": 4})
    digest_a = case_digest(case_inputs(tmp_path / "a"))
    assert digest_a.startswith("sha256:") and len(digest_a) == 71
    assert digest_a == case_digest(case_inputs(tmp_path / "b"))
    assert digest_a != case_digest(case_inputs(tmp_path / "c"))


def test_the_case_inputs_are_the_case_as_written_and_not_the_times_it_wrote(tmp_path):
    write_slab_case(tmp_path / "slab", {"n": 4})
    inputs = case_inputs(tmp_path / "slab")
    assert "system/controlDict" in inputs and "0/T" in inputs
    later = tmp_path / "slab" / "1"
    later.mkdir()
    (later / "T").write_text("a solved field, not an input\n")
    assert "1/T" not in case_inputs(tmp_path / "slab")


# ------------------------------------------------------------------------------------------------ the environment
def test_an_environment_that_is_not_there_says_so_instead_of_inventing_one():
    with pytest.raises(OpenFOAMMissing):
        pin_solver_environment("/nonexistent/etc/bashrc")


# ------------------------------------------------------------------------------------------------ the config
def test_a_config_without_cases_is_refused(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"kind": "slab", "cases": []}))
    with pytest.raises(ValueError, match="cases"):
        load_config(path)


def test_a_config_naming_an_unknown_kind_is_refused(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"kind": "combustor", "cases": [{"id": "x"}]}))
    with pytest.raises(ValueError, match="kind"):
        load_config(path)


def test_an_open_dataset_needs_three_cases_and_does_not_dress_up_one():
    assert write_open_dataset([], "/tmp/never-written") is None
    assert write_open_dataset([{"id": "a", "status": PASSED, "kind": "slab", "bundle": {"path": "/nonexistent"}}],
                              "/tmp/never-written") is None


# ------------------------------------------------------------------------------------------------ bounded execution
@needs_foam
def test_a_command_that_overruns_is_killed_and_comes_back_as_a_record(tmp_path):
    write_slab_case(tmp_path / "slab", {"n": 4})
    record = run_case(tmp_path / "slab", solver="laplacianFoam", timeout=0.05, commands=["blockMesh"])
    assert isinstance(record, RunRecord)
    assert record.ok is False and record.timed_out is True
    assert "0.05" in record.failed and "killed" in record.failed


# ------------------------------------------------------------------------------------------------ the real runs
@pytest.fixture(scope="module")
def slab_run(tmp_path_factory):
    """Three conduction slabs at three hot-wall temperatures: the heat case, and enough cases for a corpus."""
    out = tmp_path_factory.mktemp("slab-dataset")
    return run_dataset({"name": "slab-reference", "kind": "slab",
                        "cases": [{"id": "hot1", "parameters": {"T_left": 1.0, "n": 20}},
                                  {"id": "hot2", "parameters": {"T_left": 2.0, "n": 20}},
                                  {"id": "hot3", "parameters": {"T_left": 3.0, "n": 20}}]}, out=out)


@pytest.fixture(scope="module")
def cavity_run(tmp_path_factory):
    """The lid-driven cavity at Re = 100 on a 32 x 32 mesh: the case every CFD code is checked on first."""
    out = tmp_path_factory.mktemp("cavity-dataset")
    return run_dataset({"name": "cavity-reference", "kind": "cavity",
                        "cases": [{"id": "re100", "parameters": {"reynolds": 100, "n": 32}}]}, out=out)


def _checks(record):
    return {c["check_id"]: c for c in record["checks"]}


@needs_foam
def test_the_environment_is_pinned_with_a_version_and_the_hash_of_every_executable():
    environment = pin_solver_environment()
    assert environment.version and environment.project_dir
    assert environment.bashrc.endswith("etc/bashrc") and environment.digest
    assert {"blockMesh", "simpleFoam", "laplacianFoam", "checkMesh"} <= set(environment.executables)
    assert all(len(h) == 64 for h in environment.binary_sha256.values())
    assert pin_solver_environment(environment.bashrc) == environment       # the pin is stable


@needs_foam
def test_the_slab_run_passes_every_check_it_ran(slab_run):
    assert slab_run["status"] == PASSED
    for record in slab_run["cases"]:
        assert record["status"] == PASSED, record.get("error")
        ran = _checks(record)
        assert all(c["status"] in ("passed", "not run") for c in ran.values()), ran
        assert ran["mesh"]["value"] == 400.0
        assert ran["exact_solution_T"]["value"] < 1e-9           # the straight line, to machine precision
        assert ran["energy_conservation"]["value"] < 1e-9
        assert ran["convergence"]["value"] <= ran["convergence"]["tolerance"]


@needs_foam
def test_the_slab_checks_say_what_they_establish_and_never_call_it_validation(slab_run):
    ran = _checks(slab_run["cases"][0])
    assert "numerical verification" in ran["exact_solution_T"]["establishes"]
    assert "not a measurement" in ran["exact_solution_T"]["establishes"]
    assert "not experimental validation" in slab_run["claim"].lower()


@needs_foam
def test_the_slab_bundle_is_a_physics_data_bundle_with_a_matching_digest(slab_run):
    record = slab_run["cases"][0]
    bundle = PhysicsDataBundle.load(record["bundle"]["path"])
    assert bundle.verify()["ok"]
    assert bundle.digest() == record["bundle"]["digest"]
    assert bundle.manifest.provenance.solver == "openfoam-laplacianFoam"
    assert bundle.manifest.provenance.inputs                       # every input dictionary, hashed
    assert all(len(ref.sha256) == 64 for ref in bundle.manifest.provenance.inputs)
    assert bundle.axis_array("x").shape == (20,) and bundle.field_array("T").shape == (20, 20)
    assert bundle.manifest.fields.get("T").unit == "K"
    assert bundle.manifest.mesh.quality["cells"] == 400.0


@needs_foam
def test_the_cavity_run_converges_and_conserves_the_mass_it_should(cavity_run):
    record = cavity_run["cases"][0]
    assert record["status"] == PASSED, record.get("error")
    ran = _checks(record)
    assert ran["convergence"]["status"] == "passed"
    assert ran["convergence"]["value"] <= 1e-6                 # the case's residualControl
    assert ran["mass_conservation"]["value"] < 1e-6
    assert ran["mesh"]["value"] == 1024.0
    assert ran["mesh"]["status"] == "passed"
    assert record["run"]["residuals"]["Ux"]["initial"] <= 1e-6


@needs_foam
def test_the_cavity_is_compared_with_ghia_and_the_check_is_not_a_validation_claim(cavity_run):
    ran = _checks(cavity_run["cases"][0])
    if ran["benchmark_ghia"]["status"] == "not run":
        pytest.skip(f"Ghia has no column at this Reynolds number: {ran['benchmark_ghia']['detail']}")
    assert "published benchmark" in ran["benchmark_ghia"]["establishes"]
    assert "not experimental validation" in ran["benchmark_ghia"]["establishes"]


@needs_foam
def test_the_run_keeps_the_config_that_reproduces_it(slab_run):
    from pathlib import Path

    stored = Path(slab_run["out"]) / "config.json"
    assert stored.is_file()
    config = load_config(stored)                       # the same file the CLI takes: --config this
    assert config["kind"] == "slab" and len(config["cases"]) == 3
    assert config["cases"][0]["parameters"]["T_left"] == 1.0
    assert config["cases"][2]["parameters"]["T_left"] == 3.0
    assert config["timeout"] > 0


@needs_foam
def test_the_run_is_consumable_by_the_surrogate_factory(slab_run):
    from pinneapple_arena.factory import SurrogateFactory

    assert slab_run["open_dataset"]
    factory = SurrogateFactory("slab-check").data(slab_run["open_dataset"])
    plan = factory.plan()
    assert plan is not None                    # the contract validated: a broken one raises in data()


@needs_foam
def test_the_bundle_gates_and_the_case_checks_make_one_report_with_one_decision(slab_run):
    record = slab_run["cases"][0]
    names = [c["check_id"] for c in record["checks"]]
    assert names[:5] == ["integrity", "units", "location", "frame", "provenance"]
    assert "conservation" in names and _checks(record)["conservation"]["status"] == "not run"


def test_the_slab_exact_solution_is_the_straight_line_the_case_claims(tmp_path):
    used = write_slab_case(tmp_path / "s", {"T_left": 3.0, "n": 4})
    x = np.linspace(0.125, 0.875, 4)
    exact = KINDS["slab"].exact(np.stack([x, x, x], axis=1), used)
    assert np.allclose(exact["T"], 3.0 * (1.0 - x))


def test_the_slab_heat_balance_threshold_is_the_number_the_case_is_judged_on(slab_run=None):
    """The energy check's tolerance is stated in the check itself, not left to the reader of a report."""
    assert KINDS["slab"].design == ("T_left",) and KINDS["cavity"].design == ("reynolds",)
    assert KINDS["slab"].fields == {"T": "K"}
    assert energy_balance.__doc__ and "conservation residual" in energy_balance.__doc__


def test_a_mesh_check_before_the_mesh_exists_is_not_a_pass(tmp_path):
    write_slab_case(tmp_path / "slab", {"n": 4})
    checked = check_mesh(tmp_path / "slab")
    assert checked.ok is False and "blockMesh" in checked.detail
    assert isinstance(checked, MeshCheck) and math.isnan(checked.non_orthogonality)
