"""Cross-parameter constraints and reproducible variations in the geometry library (#2075).

Three promises are tested here, and they are the ones the guide (``docs/guides/geometry_constraints.md``) makes:

* a documented relation is checked **before** the builder runs, and its message names the constraint, the parameters
  and the values the caller passed -- so a combination that the single-parameter ranges accept but the geometry cannot
  take (pins that merge, a propeller that hits its neighbour, an eye wider than the outlet) never reaches the kernel;
* every constraint is about parameters that exist, is picklable (a study ships the specs to worker processes) and is
  violated by a combination **inside the documented ranges** -- otherwise it is a range in disguise;
* the same parameters and level of detail give the same ``params_hash`` and the same geometry (``Geometry.digest()``)
  twice in one process and in a second process, and a different parameter gives a different pair.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from pinneapple_design import geometry_library as gl
from pinneapple_design.geometry_library import store
from pinneapple_design.geometry_library.core import Constraint, GeometrySpec

ROOT = Path(__file__).resolve().parents[1]
NAMES = gl.list()

#: one combination per constraint, inside the documented ranges of every parameter it names: the entry promises a
#: relation where the ranges alone would have said yes. (name, overrides, constraint that has to refuse it)
VIOLATIONS = [
    ("pin_fin_heatsink", {"pin_diameter": 0.008, "pitch": 0.003}, "pins_clear_the_pitch"),
    ("pin_fin_heatsink", {"source_size": 0.10, "base_length": 0.02}, "source_pad_under_the_base"),
    ("centrifugal_impeller", {"eye_diameter": 0.5, "outlet_diameter": 0.15}, "eye_inside_the_outlet"),
    ("centrifugal_impeller", {"keyway_width": 0.030, "bore_diameter": 0.015}, "keyway_fits_the_bore"),
    ("quadrotor_drone", {"arm_diagonal": 0.35, "prop_diameter": 0.254}, "rotors_do_not_intersect"),
    ("f1_car", {"front_wing_aoa": 10.0, "front_flap_aoa": 10.0}, "front_flap_opens_the_slot"),
    ("caarc_building", {"ground_radius": 100.0, "width": 100.0, "depth": 100.0}, "ground_disc_covers_the_block"),
]


# --------------------------------------------------------------------------------------- what the entries promise
@pytest.mark.parametrize("name", NAMES)
def test_every_documented_relation_holds_at_the_defaults(name):
    spec = gl.get_spec(name)
    assert spec.violations(spec.defaults()) == []
    for c in spec.constraints:
        assert isinstance(c, Constraint)
        assert c.doc.strip() and c.params and callable(c.check)


def test_the_library_documents_the_relations_where_the_ranges_are_not_enough():
    with_relations = [n for n in NAMES if gl.get_spec(n).constraints]
    assert len(with_relations) >= 5, with_relations


@pytest.mark.parametrize("name", NAMES)
def test_constraints_are_picklable_so_a_study_can_ship_the_spec(name):
    for c in gl.get_spec(name).constraints:
        back = pickle.loads(pickle.dumps(c))
        assert (back.name, back.params, back.doc) == (c.name, c.params, c.doc)
        params = gl.get_spec(name).defaults()
        assert back.satisfied(params) == c.satisfied(params)


@pytest.mark.parametrize("name", NAMES)
def test_info_and_the_manifest_list_the_same_relations(name):
    listed = gl.info(name)["constraints"]
    assert [c["name"] for c in listed] == [c.name for c in gl.get_spec(name).constraints]
    for c in listed:
        assert c["params"] and c["doc"] and all(isinstance(k, str) for k in c["params"])
    manifest = store.read_manifest()["geometries"][name]
    assert manifest["constraints"] == listed, f"{name}: manifest.json is stale (python scripts/geometry_library.py manifest)"


# ------------------------------------------------------------------------- a violation is refused before the build
@pytest.mark.parametrize(("name", "overrides", "expected"), VIOLATIONS)
def test_a_violated_relation_raises_before_anything_is_generated(name, overrides, expected, monkeypatch):
    spec = gl.get_spec(name)
    called: list[dict] = []
    monkeypatch.setattr(spec, "builder", lambda p, res: called.append(p) or [])
    with pytest.raises(ValueError) as e:
        gl.build(name, **overrides)
    message = str(e.value)
    assert not called, "the builder ran before the constraint was checked"
    assert expected in message, message
    # the message names the parameters and the values the caller passed
    for k, v in overrides.items():
        assert f"{k}=" in message, message
        assert f"{v:.6g}" in message, f"value of {k}={v} is not in: {message}"


def test_the_violations_are_inside_the_documented_ranges():
    """A combination the ranges already refuse would prove nothing about the relation: these are accepted by
    ``Param.check`` and refused only by the constraint."""
    for name, overrides, _ in VIOLATIONS:
        known = {p.name: p for p in gl.get_spec(name).params}
        for k, v in overrides.items():
            known[k].check(v)                                      # does not raise: inside its own range


def test_a_relation_can_also_document_a_promise_the_ranges_already_keep():
    """The rear flap of the Formula car can never be less deflected than its main plane inside the documented ranges,
    so its relation is a promise instead of a filter -- and it still refuses a value the ranges have not covered."""
    spec = gl.get_spec("f1_car")
    params = {p.name: p for p in spec.params}
    corners = {"rear_wing_aoa": params["rear_wing_aoa"].range[1], "rear_flap_aoa": params["rear_flap_aoa"].range[0]}
    assert spec.violations({**spec.defaults(), **corners}) == []
    assert "rear_flap_opens_the_slot" in str(spec.violations({**spec.defaults(), "rear_flap_aoa": 5.0}))


def test_the_message_says_what_the_entry_promises_and_with_units():
    with pytest.raises(ValueError) as e:
        gl.build("centrifugal_impeller", eye_diameter=0.5, outlet_diameter=0.15)
    message = str(e.value)
    assert message.startswith("centrifugal_impeller: constraint 'eye_inside_the_outlet' violated: ")
    assert "eye_diameter=0.5 m" in message and "outlet_diameter=0.15 m" in message


def test_several_violations_are_reported_together():
    spec = gl.get_spec("centrifugal_impeller")
    params = {**spec.defaults(), "eye_diameter": 0.5, "outlet_diameter": 0.15, "keyway_width": 0.03,
              "bore_diameter": 0.015}
    bad = spec.violations(params)
    assert len(bad) == 2 and all(b.startswith("centrifugal_impeller: constraint '") for b in bad)


def test_the_ranges_are_checked_before_the_relations():
    """An out-of-range value is refused by its ``Param`` (the older message), not blamed on a relation."""
    with pytest.raises(ValueError) as e:
        gl.build("pin_fin_heatsink", pin_diameter=1.0, pitch=0.003)
    assert "outside the documented range" in str(e.value)


# ------------------------------------------------------------------ the constraint object refuses to be a rumour
def test_a_constraint_without_parameters_or_documentation_is_refused():
    with pytest.raises(ValueError, match="at least|name the parameters"):
        Constraint("unnamed_relation", (), lambda: True, "doc")
    with pytest.raises(ValueError, match="say what the relation is"):
        Constraint("undocumented", ("pin_diameter",), lambda v: True)
    with pytest.raises(ValueError, match="identifier"):
        Constraint("not a name", ("pin_diameter",), lambda v: True, "doc")
    with pytest.raises(TypeError, match="callable"):
        Constraint("not_callable", ("pin_diameter",), 3, "doc")


def test_a_constraint_must_read_parameters_that_exist():
    spec = gl.get_spec("pin_fin_heatsink")
    stray = dataclasses.replace(spec, name="pin_fin_heatsink_with_a_typo",
                                constraints=[Constraint("typo", ("pin_diamter", "pitch"), lambda a, b: a < b, "d")])
    with pytest.raises(ValueError, match="unknown parameter"):
        gl.register(stray)


def test_an_entry_whose_defaults_break_its_own_relation_is_refused_at_import():
    spec = gl.get_spec("quadrotor_drone")
    broken = dataclasses.replace(
        spec, name="quadrotor_with_a_relation_it_breaks",
        constraints=[Constraint("rotors_do_not_intersect", ("arm_diagonal", "prop_diameter"),
                                lambda d, p: p <= d / 4.0, "impossible at the defaults")])
    with pytest.raises(ValueError, match="default parameters break a documented constraint"):
        gl.register(broken)


# ------------------------------------------------------------------------------ reproducible variations (#2075)
def _pair(name: str, lod: str = "light", **params) -> dict[str, str]:
    g = gl.build(name, lod=lod, **params)
    return {"params_hash": gl.params_hash(name, g.params, lod), "digest": g.digest()}


def test_the_same_parameters_and_lod_give_the_same_hash_and_geometry():
    for name in ("pin_fin_heatsink", "caarc_building"):
        a, b = _pair(name), _pair(name)
        assert a == b
        assert a["params_hash"] != a["digest"]


def test_a_different_parameter_gives_a_different_hash_and_geometry():
    base = _pair("pin_fin_heatsink")
    other = _pair("pin_fin_heatsink", pin_height=0.024)
    assert other["params_hash"] != base["params_hash"]
    assert other["digest"] != base["digest"]
    # the level of detail is part of the recipe: same parameters, denser sampling, another digest
    fine = _pair("pin_fin_heatsink", lod="fine")
    assert fine["params_hash"] != base["params_hash"] and fine["digest"] != base["digest"]


def test_the_defaults_reproduce_the_stored_recipe():
    """``params_hash`` of the default build is the one recorded in the manifest (the recipe of the stored files)."""
    spec = gl.get_spec("pin_fin_heatsink")
    recorded = store.read_manifest()["geometries"]["pin_fin_heatsink"]["params_hash"]["light"]
    assert gl.params_hash("pin_fin_heatsink", spec.defaults(), "light") == recorded


def test_another_process_builds_the_same_geometry():
    """The digest survives the process, so a hash in a report is a claim someone else can reproduce."""
    here = _pair("pin_fin_heatsink")
    code = (
        "import json, pinneapple_design.geometry_library as gl\n"
        "g = gl.build('pin_fin_heatsink')\n"
        "print(json.dumps({'params_hash': gl.params_hash('pin_fin_heatsink', g.params, 'light'),"
        " 'digest': g.digest()}))\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT),
                         env={**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    assert json.loads(run.stdout.strip().splitlines()[-1]) == here


def test_a_variation_that_the_relations_allow_is_reproducible():
    """The point of the suite: vary a parameter inside the room the constraints leave, and rebuild it anywhere."""
    a = _pair("quadrotor_drone", prop_diameter=0.28)
    b = _pair("quadrotor_drone", prop_diameter=0.28)
    assert a == b and a["digest"] != _pair("quadrotor_drone")["digest"]
    with pytest.raises(ValueError, match="rotors_do_not_intersect"):     # 0.30 m props on a 0.35 m frame
        gl.build("quadrotor_drone", arm_diagonal=0.35, prop_diameter=0.30)


def test_a_geometry_spec_of_my_own_can_carry_a_relation():
    """The public interface: a caller registers an entry with the same object the library uses. ``build`` is not
    called here (the builder returns no body, which the kernel would refuse), only the checking the caller inherits."""
    template = gl.get_spec("pin_fin_heatsink")
    mine = GeometrySpec(
        name="a_plate_with_a_rib", title="A plate with a rib", category="civil",
        description="A test entry: one plate, one rib on top of it, the rib thinner than the plate.",
        builder=lambda p, res: [],
        params=[gl.Param("plate", 0.010, "m", (0.002, 0.050), "plate thickness"),
                gl.Param("rib", 0.004, "m", (0.001, 0.040), "rib thickness")],
        dimensions={"length_x": (0.1, 0.01)}, frame="metres", sources=template.sources,
        physics=template.physics,
        constraints=[Constraint("rib_thinner_than_the_plate", ("rib", "plate"), lambda rib, plate: rib < plate,
                                "the rib must be thinner than the plate it stands on")],
    )
    assert mine.violations(mine.defaults()) == []
    assert mine.resolve({"rib": 0.006})["rib"] == 0.006              # inside the range, and the relation holds
    with pytest.raises(ValueError, match="rib_thinner_than_the_plate"):
        mine.resolve({"rib": 0.020})                                 # inside the range, the relation does not hold
