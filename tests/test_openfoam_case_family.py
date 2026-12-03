"""Families of OpenFOAM cases: a design space, N cases, the plan that says which is which.

The cases come from ``generate_case`` (an empty ``conditions`` gives its inlet/outlet/walls fallback, so the
template has a real ``0/U`` and ``constant/transportProperties`` to write into), and from a template directory
built by hand for the path that does not generate one. The failure cases are the point of the first half: a
template that cannot be written must be refused, with the file, entry or parameter at fault named, before a
single case folder exists.
"""
import json

import pytest

from pinneapple_simulation.external_solvers.openfoam.campaign import get_entry
from pinneapple_simulation.external_solvers.openfoam.family import (
    CaseFamily,
    DesignParameter,
    TemplateError,
    generate_case_family,
)

NU = 1e-5                                     # m^2/s: what generate_case writes when the spec has no nu
NU_SPACE = {"nu": {"file": "constant/transportProperties", "key": "nu", "bounds": (1e-5, 2e-4)}}


def _spec():
    """``generate_case`` reads ``conditions`` and ``nu`` off its argument; a namespace is enough."""
    from types import SimpleNamespace

    return SimpleNamespace(nu=NU, conditions={})


def _template_case(root, *, nu=NU, u_inlet="(1 0 0)"):
    """A minimal case directory: only what a family needs to copy and edit."""
    (root / "system").mkdir(parents=True)
    (root / "system" / "controlDict").write_text(
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n"
        '    location "system";\n    object controlDict;\n}\n\napplication icoFoam;\n')
    (root / "constant").mkdir()
    (root / "constant" / "transportProperties").write_text(
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n"
        '    location "constant";\n    object transportProperties;\n}\n\n'
        f"transportModel Newtonian;\nnu  nu [ 0 2 -1 0 0 0 0 ] {nu};\n")
    (root / "0").mkdir()
    (root / "0" / "U").write_text(
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class volVectorField;\n"
        '    location "0";\n    object U;\n}\n\n'
        "dimensions [0 1 -1 0 0 0 0];\n\ninternalField uniform (0 0 0);\n\n"
        "boundaryField\n{\n    inlet\n    {\n        type fixedValue;\n"
        f"        value uniform {u_inlet};\n    }}\n}}\n")
    return root


def _written(root, case, file, key):
    return get_entry((root / case / file).read_text(), key)


# --------------------------------------------------------------------------- the family and its plan

def test_one_case_per_design_point_with_a_plan(tmp_path):
    family = generate_case_family(_spec(), NU_SPACE, 3, tmp_path / "family")

    assert isinstance(family, CaseFamily)
    assert len(family) == 3
    assert family.names() == ("case_0000", "case_0001", "case_0002")
    assert len(set(family.names())) == 3
    for case in family:
        assert (case.path / "system" / "controlDict").is_file()
        assert case.values.keys() == {"nu"}
        assert 1e-5 <= case.values["nu"] <= 2e-4

    plan = json.loads(family.plan_path.read_text())
    assert plan["schema"] == "pinneapple-case-family/1"
    assert plan["n"] == 3
    assert [c["name"] for c in plan["cases"]] == ["case_0000", "case_0001", "case_0002"]
    assert plan["cases"][0]["values"]["nu"] == pytest.approx(family[0].values["nu"])
    assert plan["parameters"][0] == {"name": "nu", "file": "constant/transportProperties", "key": "nu",
                                     "bounds": [1e-5, 2e-4]}
    assert family.as_dict() == plan


def test_the_value_reaches_the_case_keeping_its_dimensions(tmp_path):
    """``nu`` is a dimensional entry: the substitution replaces its number and keeps ``[ 0 2 -1 0 0 0 0 ]``."""
    family = generate_case_family(_spec(), NU_SPACE, 2, tmp_path / "family")

    for case in family:
        written = _written(tmp_path / "family", case.name, "constant/transportProperties", "nu")
        assert "[ 0 2 -1 0 0 0 0 ]" in written            # the dimension set is kept
        value = float(written.split("]")[-1])
        assert value == pytest.approx(case.values["nu"])
        assert 1e-5 <= value <= 2e-4


def test_a_vector_level_is_written_as_an_openfoam_vector(tmp_path):
    """``(0.5, 0, 0)`` in the design is ``uniform (0.5 0 0)`` in the case, keeping the ``uniform`` keyword."""
    space = {"Uin": {"file": "0/U", "key": "boundaryField/inlet/value",
                     "values": [[0.5, 0.0, 0.0], [2.0, 0.0, 0.0]]}}

    family = generate_case_family(_spec(), space, 2, tmp_path / "family")

    written = {case.name: _written(tmp_path / "family", case.name, "0/U", "boundaryField/inlet/value")
               for case in family}
    assert sorted(written.values()) == ["uniform (0.5 0 0)", "uniform (2 0 0)"]
    for case in family:
        assert written[case.name] == "uniform (" + " ".join(f"{v:g}" for v in case.values["Uin"]) + ")"


def test_an_explicit_value_template_is_used(tmp_path):
    space = {"nu": {"file": "constant/transportProperties", "key": "nu", "values": [1.5e-5],
                    "template": "[ 0 2 -1 0 0 0 0 ] {nu:.3g}"}}

    family = generate_case_family(_spec(), space, 1, tmp_path / "family")

    assert family[0].values["nu"] == 1.5e-5
    assert _written(tmp_path / "family", "case_0000", "constant/transportProperties", "nu") \
        == "[ 0 2 -1 0 0 0 0 ] 1.5e-05"


def test_every_level_of_a_discrete_parameter_is_used_once(tmp_path):
    """With as many cases as levels, the sampling is a permutation of the levels, not a subset."""
    space = {"nu": {"file": "constant/transportProperties", "key": "nu", "values": [1e-6, 2e-6, 3e-6]}}

    family = generate_case_family(_spec(), space, 3, tmp_path / "family")

    assert sorted(case.values["nu"] for case in family) == [1e-6, 2e-6, 3e-6]


def test_the_same_seed_gives_the_same_family(tmp_path):
    first = generate_case_family(_spec(), NU_SPACE, 4, tmp_path / "a", seed=7)
    again = generate_case_family(_spec(), NU_SPACE, 4, tmp_path / "b", seed=7)
    other = generate_case_family(_spec(), NU_SPACE, 4, tmp_path / "c", seed=8)

    assert [c.values for c in first] == [c.values for c in again]
    assert [c.values for c in first] != [c.values for c in other]
    assert first.seed == 7


def test_a_template_directory_is_copied_instead_of_generated(tmp_path):
    template = _template_case(tmp_path / "template")
    (template / "README.txt").write_text("a file the family must carry over\n")

    family = generate_case_family(None, NU_SPACE, 2, tmp_path / "family", template=template)

    assert family.template == str(template)
    for case in family:
        assert (case.path / "README.txt").read_text().startswith("a file the family must carry over")
        assert float(_written(tmp_path / "family", case.name, "constant/transportProperties", "nu").split()[-1]) \
            == pytest.approx(case.values["nu"])
    assert (template / "constant" / "transportProperties").read_text().count(str(NU)) == 1   # untouched


def test_a_case_folder_that_is_already_there_is_not_replaced_silently(tmp_path):
    generate_case_family(_spec(), NU_SPACE, 2, tmp_path / "family")

    with pytest.raises(FileExistsError, match="pass overwrite=True"):
        generate_case_family(_spec(), NU_SPACE, 2, tmp_path / "family")

    family = generate_case_family(_spec(), NU_SPACE, 2, tmp_path / "family", overwrite=True)
    assert len(family) == 2


# --------------------------------------------------------------------------- refusing a bad template

@pytest.mark.parametrize(
    "space, message",
    [
        # the template has no such dictionary file
        ({"nu": {"file": "constant/turbulenceProperties", "key": "nu", "values": [1e-5]}},
         r"parameter 'nu' writes 'constant/turbulenceProperties', which the template .* does not have"),
        # the file is there, the entry is not
        ({"nu": {"file": "constant/transportProperties", "key": "nuK", "values": [1e-5]}},
         r"parameter 'nu' writes 'constant/transportProperties/nuK', which the template does not define"),
        # the entry is a sub-dictionary, not a value
        ({"nu": {"file": "0/U", "key": "boundaryField/inlet", "values": [1e-5]}},
         r"parameter 'nu' writes '0/U/boundaryField/inlet': .* is a sub-dictionary"),
        # the value template names a parameter the family does not have
        ({"nu": {"file": "constant/transportProperties", "key": "nu", "values": [1e-5],
                 "template": "[ 0 2 -1 0 0 0 0 ] {mu}"}},
         r"parameter 'nu': level 1e-05 cannot be written with"),
    ],
)
def test_a_template_that_cannot_be_written_is_refused_before_any_case_exists(tmp_path, space, message):
    with pytest.raises(TemplateError, match=message):
        generate_case_family(_spec(), space, 2, tmp_path / "family")

    assert not (tmp_path / "family").exists()


def test_a_directory_that_is_not_a_case_is_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    space = {"nu": {"file": "constant/transportProperties", "key": "nu", "values": [1e-5]}}

    with pytest.raises(TemplateError, match=r"is not an OpenFOAM case: it has no system/controlDict"):
        generate_case_family(None, space, 2, tmp_path / "family", template=tmp_path / "empty")

    assert not (tmp_path / "family").exists()


def test_a_template_without_initial_fields_is_refused(tmp_path):
    template = _template_case(tmp_path / "template")
    (template / "0" / "U").unlink()
    (template / "0").rmdir()
    space = {"nu": {"file": "constant/transportProperties", "key": "nu", "values": [1e-5]}}

    with pytest.raises(TemplateError, match=r"has no 0/ time directory"):
        generate_case_family(None, space, 2, tmp_path / "family", template=template)

    assert not (tmp_path / "family").exists()


def test_a_binary_dictionary_cannot_be_a_target(tmp_path):
    template = _template_case(tmp_path / "template")
    (template / "constant" / "transportProperties").write_bytes(
        b"FoamFile\n{\n    format binary;\n}\n\x00\x01\x02")
    space = {"nu": {"file": "constant/transportProperties", "key": "nu", "values": [1e-5]}}

    with pytest.raises(TemplateError, match="is a binary file"):
        generate_case_family(None, space, 2, tmp_path / "family", template=template)


# --------------------------------------------------------------------------- refusing a bad space

@pytest.mark.parametrize(
    "space, message",
    [
        ({}, "the design space is empty"),
        ({"nu": [1e-5, 2e-5]}, "must say where the value goes"),
        ({"nu": {"file": "constant/transportProperties", "key": "nu"}},
         "give exactly one of 'values'"),
        ({"nu": {"file": "constant/transportProperties", "key": "nu", "values": [1e-5], "bounds": (1e-5, 2e-5)}},
         "give exactly one of 'values'"),
        ({"nu": {"file": "constant/transportProperties", "key": "nu", "bounds": (2e-5, 1e-5)}},
         r"bounds \(low, high\) need low < high"),
        ({"nu": {"file": "/etc/passwd", "key": "nu", "values": [1e-5]}},
         "'file' must be relative to the case root"),
        ({"nu": {"file": "constant/transportProperties", "key": "nu", "values": [1e-5], "colour": "red"}},
         r"has unknown keys \['colour'\]"),
    ],
)
def test_a_design_space_that_cannot_be_sampled_is_refused(tmp_path, space, message):
    with pytest.raises(ValueError, match=message):
        generate_case_family(_spec(), space, 2, tmp_path / "family")


def test_a_space_of_design_parameters_behaves_the_same(tmp_path):
    """A space can also be built from ``DesignParameter`` objects, which report what they are."""
    parameter = DesignParameter(name="nu", file="constant/transportProperties", key="nu",
                                values=(1e-5, 2e-5))

    assert parameter.as_dict() == {"name": "nu", "file": "constant/transportProperties", "key": "nu",
                                   "values": [1e-5, 2e-5]}
    family = generate_case_family(_spec(), {"nu": parameter}, 2, tmp_path / "family")
    assert sorted(c.values["nu"] for c in family) == [1e-5, 2e-5]
    with pytest.raises(ValueError, match="must be an identifier"):
        DesignParameter(name="nu [0 2 -1 0 0 0 0]", file="a", key="b", values=(1,))
    with pytest.raises(ValueError, match="does not match the parameter name"):
        generate_case_family(_spec(), {"temperature": parameter}, 2, tmp_path / "other")
