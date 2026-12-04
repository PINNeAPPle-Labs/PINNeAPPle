"""The templates: documents that parse, that agree with the examples they mirror, and that run.

The point of a template is that it is a *file a user can copy*, so the tests read the files from disk, parse them with
the strict schema and -- for the ones whose evaluator this repository can bind -- run them and check the study comes
back ``done``. A template whose evaluator is a solver has to say so in the document instead of failing silently.
"""
from __future__ import annotations

import json

import pytest

from pinneapple_analysis.design_study import SCHEMA, DesignStudy, examples, templates

#: The templates that mirror a study the library already builds in code, and the builder each one mirrors.
MIRRORED = {
    "wing_vlm": examples.wing_study,
    "heatsink": examples.heatsink_study,
    "polar_surrogate": examples.polar_study,
    "beam_fdm": examples.beam_study,
    "slab_pinn": examples.slab_study,
}

#: The templates whose evaluator is a real case this library only describes.
SOLVER_BACKED = ("race_car_openfoam", "stl_ffd_morph")


def test_the_documents_are_the_ones_the_issue_asks_for() -> None:
    assert templates.names() == sorted([*MIRRORED, *SOLVER_BACKED])


@pytest.mark.parametrize("name", templates.names())
def test_every_template_is_a_valid_study_of_this_schema(name) -> None:
    document = json.loads(templates.template_path(name).read_text(encoding="utf-8"))
    assert document["schema"] == SCHEMA
    study = DesignStudy.from_dict(document)
    assert study.kind in ("optimize", "surrogate", "pinn")
    assert study.objectives, f"{name} has no objective, so it answers nothing"
    for quantity in study.evaluator.outputs:
        assert quantity.unit and quantity.unit.lower() not in ("?", "unknown", "n/a")
    assert study.metadata["template"] == name


def test_the_document_round_trips_through_its_own_json() -> None:
    """A user saves the study back over the file: it has to come out the same."""
    for name in templates.names():
        study = templates.load_template(name)
        assert DesignStudy.from_json(study.to_json()).to_dict() == study.to_dict()


@pytest.mark.parametrize("name", sorted(MIRRORED))
def test_the_mirrored_templates_say_what_the_example_says(name) -> None:
    """The document is the same study as the code that builds it, so editing one without the other shows up here."""
    document = templates.load_template(name).to_dict()
    built = MIRRORED[name]().to_dict()
    for key in ("kind", "title", "statement", "base", "evaluator", "objectives", "constraints", "budget",
                "verifier", "model"):
        assert document[key] == built[key], f"{name}: {key} drifted from examples.{MIRRORED[name].__name__}"


@pytest.mark.parametrize("name", sorted(MIRRORED))
def test_a_runnable_template_binds_a_callable_that_takes_the_tool_inputs(name) -> None:
    evaluator = templates.template_evaluator(name)
    assert callable(evaluator)
    study = templates.load_template(name)
    study.base.baseline_design()
    assert study.metadata["evaluator_ref"].split(":")[0] == evaluator.__module__


@pytest.mark.parametrize("name", SOLVER_BACKED)
def test_a_solver_backed_template_declares_what_it_needs_instead_of_guessing(name) -> None:
    study = templates.load_template(name)
    assert study.metadata["requires"], f"{name} has no evaluator_ref, so it must say what it requires"
    with pytest.raises(ValueError, match="declares no evaluator_ref"):
        templates.template_evaluator(name)


def test_a_solver_backed_template_names_a_real_geometry_and_a_parametrization() -> None:
    """The STL template is the mesh case: the base carries a path and a morphing, or there is nothing to vary."""
    stl = templates.load_template("stl_ffd_morph").base
    assert stl.kind == "stl" and stl.ref.endswith(".stl") and stl.parametrization == "ffd"
    car = templates.load_template("race_car_openfoam").base
    assert car.kind == "geometry" and car.ref.startswith("pp.geometries:")


def test_every_runnable_template_runs_and_comes_back_done() -> None:
    """The whole point: a template is a study somebody can open and run today, not a description of one."""
    for name in sorted(MIRRORED):
        run = templates.run_template(name)
        assert run.status == "done", f"{name}: {run.status}"
        assert run.pareto, f"{name} produced no design"
        verified = sum(1 for member in run.pareto if member["verified"])
        assert verified <= run.spec.budget.n_verify, f"{name} verified more designs than its budget allows"
        if run.spec.kind == "optimize" and run.spec.budget.n_verify >= 1:
            assert verified >= 1, f"{name} budgets a verification and verified nothing"


def test_the_catalogue_is_what_a_wizard_lists_before_opening_anything() -> None:
    rows = templates.catalogue()
    assert [row["name"] for row in rows] == templates.names()
    for row in rows:
        assert row["title"] and row["kind"] in ("optimize", "surrogate", "pinn")
        assert row["variables"] >= 1 and row["outputs"] >= 1
        assert row["runnable"] is (row["name"] not in SOLVER_BACKED)
        assert row["digest"] == templates.load_template(row["name"]).digest()


def test_an_unknown_template_lists_the_ones_that_exist() -> None:
    with pytest.raises(ValueError, match="no template named 'nope'; available"):
        templates.load_template("nope")


def test_a_name_that_climbs_out_of_the_directory_is_refused() -> None:
    """The name comes from a URL in the wizard, so it is a name and not a path."""
    for name in ("../examples", "templates/../../spec", ""):
        with pytest.raises(ValueError, match="no template named"):
            templates.template_path(name)
