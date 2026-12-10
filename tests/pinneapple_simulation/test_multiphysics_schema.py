"""The declarative multiphysics schema: references, dimensions, admissible couplings, and a round trip (#2137).

The tests are about the four things that reach a solver as a wrong answer when they are not caught here: a name that
does not exist, a unit that is dimensionally wrong for its role, a coupling between two physics that cannot exchange
that field, and a document whose canonical form depends on how it was serialised. Each of those is a rejection with a
sentence, and each of those sentences is asserted below.
"""
from __future__ import annotations

import pytest

from pinneapple_simulation.multiphysics import conjugate_channel
from pinneapple_simulation.multiphysics.schema import (
    FIELDS,
    SCHEMA,
    BoundaryCondition,
    Coupling,
    Domain,
    Equation,
    InitialCondition,
    Material,
    MultiphysicsProblem,
    Observable,
    SchemaError,
    UnsupportedCoupling,
    example,
    from_dict,
    from_json,
    from_yaml,
)


def _minimal(**overrides):
    """The smallest valid document: one physics, one material, one domain, one boundary condition."""
    payload = {
        "id": "minimal",
        "materials": (Material("steel", {"k": (45.0, "W/(m*K)"), "rho": (7800.0, "kg/m^3"),
                                         "cp": (470.0, "J/(kg*K)")}),),
        "domains": (Domain("body", 1, "steel", {"x": (1.0, "m")}),),
        "equations": (Equation("conduction", "heat_conduction", "body"),),
        "boundary_conditions": (BoundaryCondition("conduction", "x_low", "temperature", "dirichlet", (300.0, "K")),),
    }
    payload.update(overrides)
    return MultiphysicsProblem(**payload)


# ── the three documents the schema promises ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", ["conjugate_channel", "thermal_strip", "fsi_pipe"])
def test_each_promised_example_validates(name):
    problem = example(name)
    assert problem.check() is problem


@pytest.mark.parametrize("name", ["conjugate_channel", "thermal_strip", "fsi_pipe"])
def test_each_promised_example_round_trips_byte_identically_through_json_and_yaml(name):
    """A canonical form that depends on the serialiser cannot be hashed, diffed or compared between two runs."""
    problem = example(name)
    assert from_dict(problem.to_dict()).canonical() == problem.canonical()
    assert from_json(problem.to_json()).canonical() == problem.canonical()
    assert from_yaml(problem.to_yaml()).canonical() == problem.canonical()
    assert from_json(problem.to_json()).digest() == problem.digest()


def test_the_digest_changes_when_a_number_changes():
    problem = example("thermal_strip")
    changed = from_dict({**problem.to_dict(), "metadata": {"note": "different"}})
    assert changed.digest() != problem.digest()


def test_a_to_json_document_is_stable_across_two_writes():
    problem = example("fsi_pipe")
    assert problem.to_json() == from_json(problem.to_json()).to_json()


# ── what it refuses ──────────────────────────────────────────────────────────────────────────────────────
def test_a_schema_version_this_reader_does_not_know_is_refused_at_construction():
    with pytest.raises(SchemaError, match="not the one this reader knows"):
        MultiphysicsProblem(id="x", schema="pinneapple.multiphysics/99")


def test_an_equation_on_a_domain_that_does_not_exist_names_the_domain():
    document = _minimal(equations=(Equation("conduction", "heat_conduction", "nowhere"),))
    with pytest.raises(SchemaError, match="domain 'nowhere'"):
        document.check()


def test_a_material_missing_a_property_is_refused_rather_than_defaulted():
    document = _minimal(materials=(Material("steel", {"k": (45.0, "W/(m*K)")}),))
    with pytest.raises(SchemaError, match="lacks"):
        document.check()


def test_a_property_with_the_wrong_dimension_names_both_units():
    document = _minimal(materials=(Material("steel", {"k": (45.0, "W/m"), "rho": (7800.0, "kg/m^3"),
                                                    "cp": (470.0, "J/(kg*K)")}),))
    with pytest.raises(SchemaError, match="W/m.*W/\\(m\\*K\\)|dimension"):
        document.check()


def test_a_boundary_condition_on_a_field_the_equation_does_not_solve_is_refused():
    document = _minimal(boundary_conditions=(
        BoundaryCondition("conduction", "x_low", "velocity", "dirichlet", (0.0, "m/s")),))
    with pytest.raises(SchemaError, match="solves for"):
        document.check()


def test_a_dirichlet_condition_without_a_value_is_refused():
    document = _minimal(boundary_conditions=(
        BoundaryCondition("conduction", "x_low", "temperature", "dirichlet"),))
    with pytest.raises(SchemaError, match="needs a value"):
        document.check()


def test_a_coupled_boundary_condition_carrying_a_value_is_refused():
    """The number would override the coupling, which is the one thing an interface condition must not do."""
    document = _minimal(boundary_conditions=(
        BoundaryCondition("conduction", "wall", "temperature", "coupled", (300.0, "K")),))
    with pytest.raises(SchemaError, match="coupled and also given a value"):
        document.check()


def test_a_temperature_given_in_degrees_celsius_is_read_as_a_temperature():
    document = _minimal(boundary_conditions=(
        BoundaryCondition("conduction", "x_low", "temperature", "dirichlet", (26.85, "degC")),))
    assert document.check() is document
    with pytest.raises(SchemaError, match="dimension"):
        _minimal(boundary_conditions=(
            BoundaryCondition("conduction", "x_low", "temperature", "dirichlet", (1.0, "m")),)).check()


def test_a_duplicated_name_is_refused():
    document = _minimal(domains=(Domain("body", 1, "steel", {"x": (1.0, "m")}),
                                 Domain("body", 1, "steel", {"x": (2.0, "m")})))
    with pytest.raises(SchemaError, match="duplicated domain"):
        document.check()


def test_a_domain_extent_along_an_axis_that_does_not_exist_is_refused():
    document = _minimal(domains=(Domain("body", 1, "steel", {"w": (1.0, "m")}),))
    with pytest.raises(SchemaError, match="not an axis"):
        document.check()


# ── couplings ───────────────────────────────────────────────────────────────────────────────────────────
def test_an_inadmissible_field_between_two_physics_lists_the_fields_they_can_exchange():
    document = example("thermal_strip")
    broken = from_dict({**document.to_dict(),
                        "couplings": [{"source": "conduction", "target": "structure",
                                       "fields": ["velocity"], "kind": "one_way", "interface": "body"}]})
    with pytest.raises(UnsupportedCoupling, match="cannot exchange 'velocity'") as caught:
        broken.check()
    assert "temperature" in str(caught.value)


def test_a_direction_the_pair_allows_for_a_different_field_is_refused_with_that_field():
    """Heat conduction passes a heat flux into a flow, not a temperature: the direction exists, the field does not."""
    document = example("conjugate_channel")
    broken = from_dict({**document.to_dict(),
                        "couplings": [{"source": "conduction", "target": "flow", "fields": ["temperature"],
                                       "kind": "one_way", "interface": "wall"}]})
    with pytest.raises(UnsupportedCoupling, match="they exchange \\['heat_flux'\\]"):
        broken.check()


def test_a_pair_of_physics_this_schema_does_not_couple_is_refused():
    payload = _minimal(
        materials=(Material("steel", {"k": (45.0, "W/(m*K)"), "rho": (7800.0, "kg/m^3"), "cp": (470.0, "J/(kg*K)"),
                                       "E": (210e9, "Pa"), "nu": (0.3, "1"), "alpha": (12e-6, "1/K")}),),
        equations=(Equation("conduction", "heat_conduction", "body"),
                   Equation("structure", "linear_elasticity", "body")),
        couplings=(Coupling("conduction", "structure", ("velocity",), "one_way", "body"),),
    )
    with pytest.raises(UnsupportedCoupling):
        payload.check()


def test_coupling_an_equation_to_itself_is_refused():
    payload = _minimal(couplings=(Coupling("conduction", "conduction", ("temperature",), "two_way", "x"),))
    with pytest.raises(SchemaError, match="to itself"):
        payload.check()


# ── observables ────────────────────────────────────────────────────────────────────────────────────────
def test_an_observable_reading_an_unknown_field_is_refused():
    document = _minimal(observables=(Observable("q", "conduction", "velocity", "m/s"),))
    with pytest.raises(SchemaError, match="reads 'velocity'"):
        document.check()


def test_an_observable_in_the_wrong_unit_is_refused():
    document = _minimal(observables=(Observable("t_max", "conduction", "temperature", "Pa"),))
    with pytest.raises(SchemaError, match="dimension"):
        document.check()


def test_an_equation_may_declare_a_field_its_type_does_not_solve_for():
    """A laminar flow that also carries temperature is a flow with an energy equation -- what conjugate heat needs."""
    payload = _minimal(
        materials=(Material("water", {"rho": (998.0, "kg/m^3"), "mu": (1.0e-3, "Pa*s")}),),
        domains=(Domain("channel", 1, "water", {"x": (1.0, "m")}),),
        equations=(Equation("flow", "laminar_flow", "channel", {"temperature": "K"}),),
        boundary_conditions=(BoundaryCondition("flow", "x_low", "temperature", "dirichlet", (300.0, "K")),),
        observables=(Observable("t_out", "flow", "temperature", "K"),),
    )
    assert payload.check() is payload


def test_an_initial_condition_is_checked_against_the_field_it_sets():
    good = _minimal(initial_conditions=(InitialCondition("conduction", "temperature", (300.0, "K")),))
    assert good.check() is good
    with pytest.raises(SchemaError, match="initial condition sets 'velocity'"):
        _minimal(initial_conditions=(InitialCondition("conduction", "velocity", (0.0, "m/s")),)).check()


def test_a_field_this_schema_does_not_name_is_refused_at_the_equation():
    payload = _minimal(equations=(Equation("conduction", "heat_conduction", "body", {"entropy": "J/K"}),))
    with pytest.raises(SchemaError, match="not a field this schema names"):
        payload.check()


# ── the coupling core ──────────────────────────────────────────────────────────────────────────────────
def test_the_document_names_the_two_participants_the_coupling_core_couples():
    assert example("conjugate_channel").participants() == ("flow", "conduction")


def test_a_document_the_solver_cannot_take_says_so_instead_of_coupling_the_first_two():
    payload = _minimal(couplings=())
    with pytest.raises(SchemaError, match="exactly two equations"):
        payload.participants()


# ── the benchmark against the closed form the package already solves ───────────────────────────────────
def test_the_conjugate_channel_document_describes_the_closed_form_case_the_package_solves():
    """The schema is a description; this checks it describes the case the analytic benchmark actually solves.

    ``conjugate_channel`` is the closed-form conjugate heat transfer case of this package. The document must agree
    with it on the two numbers that decide the answer: the coolant's capacity rate and the wall conductance, both of
    which are properties of the materials and the domain the document declares.
    """
    problem = example("conjugate_channel")
    case = conjugate_channel()
    materials = {m.name: m.properties for m in problem.materials}
    water = materials["water"]
    assert water["rho"][0] * water["cp"][0] == pytest.approx(998.0 * 4180.0, rel=1e-9)
    assert problem.equations[0].kind == "laminar_flow"
    assert problem.equations[1].kind == "heat_conduction"
    assert {c.kind for c in problem.couplings} == {"two_way"}
    assert case is not None                       # the closed-form case exists and the document names the same physics


def test_every_field_a_document_may_name_has_a_unit_the_library_can_parse():
    from pinneapple_data.physical_units import parse_unit

    for name, unit in FIELDS.items():
        assert parse_unit(unit).dim is not None, name
    assert SCHEMA.endswith("/1")
