"""Solver setup from a text brief (``pinneapple_llm.solver_setup``): the model proposes the intent -- step type,
material, which named set or patch carries what -- and every name is checked against the case, so a name the case
does not have is dropped and reported instead of applied to nothing. The model is stubbed (``LLMAssist(call=...)``),
so no server is needed; the cases are the real ones of the pre-flight app (an OpenFOAM pitzDaily case, broken and
whole) and a small CalculiX deck built here with the same writer a user has.
"""
from __future__ import annotations

import json
import os

import pytest

from pinneapple_data.cae.upload import expand
from pinneapple_llm import (
    LLMAssist,
    SolverSetup,
    known_materials,
    setup_calculix,
    setup_from_brief,
    setup_openfoam,
)
from pinneapple_simulation.external_solvers.calculix.study import FEModel, Heat, Static

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "apps", "simulation_preflight", "examples")


def _answer(**values) -> LLMAssist:
    """An assist whose model says exactly ``values`` (JSON), whatever it is asked."""
    return LLMAssist(call=lambda prompt, system: json.dumps(values))


# ------------------------------------------------------------------------------------------------ CalculiX case
def _deck(*, material: bool = True, nx: int = 4) -> str:
    """A deck with the sets a brief can name: CLAMP at x = 0, TIP at x = L, and PRESS on the tip face.

    ``material=False`` leaves the deck without a ``*MATERIAL``, as a pre-processor sometimes writes a mesh-only
    deck: the setup then has to take the material from the known list.
    """
    m = FEModel.from_box(1.0, 0.1, 0.1, nx, 1, 1)
    clamp = m.nodes_where(lambda X: X[:, 0] < 1e-9)
    tip = m.nodes_where(lambda X: X[:, 0] > 1.0 - 1e-9)
    elements, faces = m.faces_where(lambda C: C[:, 0] > 1.0 - 1e-9)
    lines = m.deck(Static()).splitlines()
    if material:
        stop = lines.index("*BOUNDARY")
    else:
        stop = next(i for i, line in enumerate(lines) if line.startswith("*MATERIAL"))
    tail = ["*NSET, NSET=CLAMP", ", ".join(str(int(i) + 1) for i in clamp),
            "*NSET, NSET=TIP", ", ".join(str(int(i) + 1) for i in tip),
            "*SURFACE, NAME=PRESS, TYPE=ELEMENT"]
    tail += [f"{int(e) + 1}, S{int(f)}" for e, f in zip(elements, faces, strict=True)]
    return "\n".join(lines[:stop] + tail) + "\n"


def test_calculix_static_brief_becomes_a_step_that_passes_its_preflight(tmp_path):
    deck = _deck()
    setup = setup_calculix("clamp CLAMP, pull TIP down with 1000 N, and press PRESS with 1 bar",
                           {"part.inp": deck}, workdir=tmp_path,
                           llm=_answer(step="static", material="STEEL", fix_set="CLAMP", fix_dofs="xyz",
                                       load_set="TIP", load_axis="z", load_value=-1000.0,
                                       pressure_surface="PRESS", pressure_value=1e5))

    assert isinstance(setup, SolverSetup) and setup.accepted, setup.problems
    assert setup.dropped == []
    assert isinstance(setup.step, Static)
    assert list(setup.step.fix.values()) == [(1, 2, 3)]                    # the dofs, from fix_dofs
    assert setup.step.loads[0][1] == (0.0, 0.0, -1000.0)                    # the axis puts the force on z
    assert setup.step.pressure[0][1] == 1e5
    assert setup.obj.material.E == pytest.approx(2.1e11)                    # the deck's own material, not a table's
    assert setup.report["status"] == "PASS"
    assert os.path.basename(setup.path) == "job.inp"
    assert "*CLOAD" in setup.text and "CLAMP" not in setup.text.split("*BOUNDARY")[1].split("*STEP")[0]


def test_calculix_name_the_case_does_not_have_is_dropped_and_reported(tmp_path):
    setup = setup_calculix("clamp CLAMP and press the SIDEWALL", {"part.inp": _deck()}, workdir=tmp_path,
                           llm=_answer(step="static", material="STEEL", fix_set="CLAMP",
                                       pressure_surface="SIDEWALL", pressure_value=1e5))

    assert setup.accepted, setup.problems                                     # the rest of the brief still stands
    assert setup.step.pressure is None                                        # not applied to nothing
    dropped = {d["key"]: d["reason"] for d in setup.dropped}
    assert dropped["pressure_surface"] == "not one of PRESS"
    assert dropped["pressure_value"] == "no surface of this case carries the pressure"
    assert not setup.complete


def test_calculix_deck_without_supports_comes_back_as_a_refusal(tmp_path):
    setup = setup_calculix("pull TIP down with 1000 N", {"part.inp": _deck()}, workdir=tmp_path,
                           llm=_answer(step="static", material="STEEL", load_set="TIP", load_axis="z",
                                       load_value=-1000.0))

    assert not setup.accepted and not setup
    assert setup.report["status"] == "FAIL"
    assert any("No supports on the model" in p for p in setup.problems)
    assert setup.obj is not None                                              # returned, so the caller can look


def test_calculix_heat_step_takes_the_known_material_when_the_deck_has_none(tmp_path):
    setup = setup_calculix("hold CLAMP at 20 and heat TIP to 120", {"mesh.inp": _deck(material=False)},
                           workdir=tmp_path,
                           llm=_answer(step="heat", material="steel_S355", temperature_set="CLAMP",
                                       temperature_value=20.0))

    assert setup.accepted, setup.problems
    assert isinstance(setup.step, Heat)
    assert setup.obj.material.conductivity == pytest.approx(known_materials()["steel_S355"]["conductivity"])
    assert "*CONDUCTIVITY" in setup.text
    assert setup.report["status"] == "PASS"


def test_calculix_path_case_is_the_deck_asked_for_and_not_its_dominant_neighbour(tmp_path):
    (tmp_path / "other.inp").write_text(_deck(nx=16))                      # bigger deck in the same folder
    deck = tmp_path / "part.inp"
    deck.write_text(_deck())
    setup = setup_calculix("clamp CLAMP", str(deck), workdir=tmp_path / "out",
                           llm=_answer(step="static", material="STEEL", fix_set="CLAMP"))

    assert len(setup.obj.nodes) == 20                                      # part.inp's box, not other.inp's
    assert setup.report["info"]["mesh"]["nodes"] == 20


# ------------------------------------------------------------------------------------------------ OpenFOAM case
def _case(zip_name: str) -> dict[str, bytes]:
    with open(os.path.join(EXAMPLES, zip_name), "rb") as f:
        return expand([(zip_name, f.read())])


def test_openfoam_brief_becomes_a_plan_that_passes_its_preflight(tmp_path):
    setup = setup_openfoam("8 m/s of air into the inlet, atmosphere at the outlet", _case("openfoam_pitzDaily_ok.zip"),
                           workdir=tmp_path,
                           llm=_answer(inlet_patch="inlet", inlet_speed=8.0, inlet_direction="x",
                                       outlet_patch="outlet", outlet_pressure=0.0))

    assert setup.accepted, setup.problems
    assert setup.report["status"] == "PASS"
    plan = json.loads(setup.text)
    assert plan["solver"] == "simpleFoam"                                     # read from the case's controlDict
    assert {"file": "0/U", "key": "boundaryField/inlet/value", "value": "uniform (8 0 0)"} in plan["edits"]
    assert {"file": "0/p", "key": "boundaryField/outlet/value", "value": "uniform 0"} in plan["edits"]
    assert setup.obj.runs[0].params == {}                                     # the Campaign of the written plan
    assert os.path.exists(setup.path) and setup.obj.base.endswith("base_case")


def test_openfoam_patch_the_case_does_not_have_is_dropped_and_reported(tmp_path):
    setup = setup_openfoam("8 m/s into the inflow", _case("openfoam_pitzDaily_ok.zip"), workdir=tmp_path,
                           llm=_answer(inlet_patch="inflow", inlet_speed=8.0, outlet_patch="outlet",
                                       outlet_pressure=0.0))

    assert setup.accepted, setup.problems
    dropped = {d["key"]: d["reason"] for d in setup.dropped}
    assert dropped["inlet_patch"] == "not one of inlet, outlet, upperWall, lowerWall, frontAndBack"
    assert dropped["inlet_speed"] == "no patch of this case is the inlet"
    keys = {e["key"] for e in json.loads(setup.text)["edits"]}
    assert not any("/inflow/" in k for k in keys)                             # nothing written for a missing patch
    assert not setup.complete


def test_openfoam_case_that_fails_preflight_comes_back_as_a_refusal(tmp_path):
    setup = setup_openfoam("8 m/s into the inlet", _case("openfoam_pitzDaily_missing_patch_bc.zip"),
                           workdir=tmp_path,
                           llm=_answer(inlet_patch="inlet", inlet_speed=8.0))

    assert not setup.accepted
    assert setup.report["status"] == "FAIL"
    assert any("no boundary condition for outlet" in p for p in setup.problems)


def test_openfoam_case_without_a_mesh_boundary_says_so(tmp_path):
    with pytest.raises(ValueError, match="polyMesh/boundary"):
        setup_openfoam("8 m/s into the inlet", {"system/controlDict": "application icoFoam;\n"}, workdir=tmp_path,
                       llm=_answer(inlet_patch="inlet", inlet_speed=8.0))


# ------------------------------------------------------------------------------------------------ entry point
def test_setup_from_brief_dispatches_on_the_solver(tmp_path):
    setup = setup_from_brief("clamp CLAMP", "calculix", case={"part.inp": _deck()}, workdir=tmp_path,
                             llm=_answer(step="static", material="STEEL", fix_set="CLAMP"))
    assert setup.solver == "calculix" and setup.obj is not None
    assert setup.accepted and setup.report["status"] == "WARNING"      # no loads: a warning, not a refusal
    assert "no_loads" in {f["rule"] for f in setup.report["findings"]}
    with pytest.raises(ValueError, match="unknown solver"):
        setup_from_brief("clamp it", "ansys", case={"part.inp": _deck()}, llm=_answer(step="static"))


def test_no_model_is_an_error_that_names_the_fix(tmp_path):
    with pytest.raises(ValueError, match=r"llm=LLMAssist"):
        setup_calculix("clamp CLAMP", {"part.inp": _deck()}, workdir=tmp_path)
