"""Tier A needs a calibrated interval: a learned model without a passing coverage check cannot be flagship, a solver
without one still can (a discretisation band is another kind of evidence), and a failing coverage check is the same
as any other failing check -- the run drops to E."""
import pytest

from pinneapple_lab import Experiment, LabStore, register, run, sweep
from pinneapple_lab.curation import curate

CASES = {"calibrated": 0.89, "not_measured": None, "failed": 0.55}


def _evidence(ctx, coverage):
    ctx.check("deflection_vs_beam_theory", value=1.001, reference=1.0, rtol=0.01, kind="reference")
    ctx.check("energy_balance", True, kind="physics")
    ctx.check("error_on_unseen_designs", value=0.004, max=0.01, kind="generalization")
    if coverage is not None:                       # the interval measured on data the model was not fitted on
        ctx.check("displacement_uncertainty_calibrated", value=coverage, min=0.83, max=0.97,
                  detail="fraction of unseen values inside the predicted 90 % interval", kind="uncertainty")
    for k in range(3):
        import numpy as np
        ctx.image(f"field_{k}", np.full((8, 8, 3), 40 * k, np.uint8))


@register
class _LearnedGate(Experiment):
    name = "_test_uq_gate_learned"
    version = "1"
    description = ("Fixture of tests/test_lab_uq_gate.py: a learned surrogate with the same evidence as a flagship "
                   "run, with its coverage check passing, absent, or failing.")
    tags = ["surrogate", "physics-ai"]
    references = ["Fixture: a reference value that is not a real source"]
    case_param = "case"
    params = {"case": "calibrated"}

    def run(self, ctx):
        _evidence(ctx, CASES[ctx.params["case"]])


@register
class _SolverGate(Experiment):
    name = "_test_uq_gate_solver"
    version = "1"
    description = ("Fixture of tests/test_lab_uq_gate.py: the same evidence from a solver run (not a learned model), "
                   "with no coverage check at all.")
    tags = ["fem", "structures"]
    references = ["Fixture: a reference value that is not a real source"]
    params = {}

    def run(self, ctx):
        _evidence(ctx, None)


@pytest.fixture(scope="module")
def curated(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("uq_gate"))
    sweep("_test_uq_gate_learned", grid={"case": list(CASES)}, root=root)
    run("_test_uq_gate_solver", root=root)
    return root, curate(LabStore(root))


def test_a_learned_model_with_a_passing_coverage_check_is_flagship(curated):
    _, out = curated
    item = out["items"]["_test_uq_gate_learned/calibrated"]
    assert item["tier"] == "A", item["gaps"]
    assert item["stages"]["uncertainty"]["status"] != "failed"


def test_a_learned_model_without_a_coverage_check_cannot_be_flagship(curated):
    _, out = curated
    item = out["items"]["_test_uq_gate_learned/not_measured"]
    assert item["tier"] == "B"
    assert any("kind=\"uncertainty\"" in g for g in item["gaps"])


def test_a_learned_model_with_a_failing_coverage_check_is_not_usable(curated):
    _, out = curated
    item = out["items"]["_test_uq_gate_learned/failed"]
    assert item["tier"] == "E"
    assert item["headline"]["check"] == "displacement_uncertainty_calibrated"


def test_a_solver_run_without_a_coverage_check_still_reaches_tier_a(curated):
    """The gate is about learned models: a discretisation band (GCI) is evidence of another kind, so a solver run is
    not obliged to report a predictive interval."""
    assert curated[1]["items"]["_test_uq_gate_solver"]["tier"] == "A"


def test_the_uncertainty_dimension_is_verified_by_a_passing_check(curated):
    """A `kind="uncertainty"` check makes the dimension VERIFIED; a metric name alone only INFERRED."""
    from pinneapple_lab.curation import VERIFIED, assess_run
    root, out = curated
    store = LabStore(root)
    meta = {"tags": ["surrogate"], "description": "fixture", "references": ["fixture"]}
    rows = [r for r in store.runs() if r["experiment"] == "_test_uq_gate_learned"]
    row = next(r for r in rows if r["params"]["case"] == "calibrated")
    a = assess_run(store, row, meta=meta)
    assert a.dimensions["uncertainty"].tier == VERIFIED and a.dimensions["uncertainty"].score == 1.0
    assert any("coverage check" in e for e in a.dimensions["uncertainty"].evidence)
    assert out["items"]["_test_uq_gate_learned/calibrated"]["stages"]["uncertainty"]["title"]
