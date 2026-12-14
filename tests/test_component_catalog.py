"""A component as one bundle, checked on its own before it is placed in anything."""
from __future__ import annotations

import pytest

from pinneapple_simulation.multiphysics.components import Port, System
from pinneapple_systems.process_components.catalog import (
    CATALOG,
    ComponentEvidence,
    EngineeringComponent,
    Geometry,
    get,
    list_components,
)


def test_every_component_bundles_its_geometry_parameters_equations_ports_and_solvers():
    for name in list_components():
        component = get(name)
        described = component.describe()
        assert described["geometry"]["dimensions"], name
        assert described["equations"], name
        assert described["solvers"], name
        assert {p["direction"] for p in described["ports"]} == {"in", "out"}
        assert all(p["unit"] and p["quantity"] for p in described["ports"]), name
        assert component.evidence().ok, component.evidence().describe()


def test_the_components_are_checked_independently_of_any_system():
    """Each evidence() call runs the component alone: no system is built to obtain it."""
    for name in list_components():
        component = get(name)
        assert component.check is not None
        first = component.evidence()
        second = component.evidence()
        assert first.ok and second.ok
        assert first.checks == second.checks          # deterministic: it is arithmetic, not a sampled run


def test_the_pipe_agrees_with_a_hand_darcy_weisbach_and_with_swamee_jain():
    evidence = get("pipe").evidence()
    assert evidence.checks["laminar_f"] == pytest.approx(0.064, abs=1e-12)
    assert evidence.checks["turbulent_vs_swamee_jain"] < 1e-2     # the approximation's own accuracy
    assert evidence.checks["darcy_weisbach_vs_hand"] < 1e-9
    out = get("pipe").run(m_dot=1.0)
    # continuity, by hand: A = pi r^2 with r = D/2 = 0.05 m
    area = 3.141592653589793 * 0.05 ** 2
    assert out["velocity"] == pytest.approx(1.0 / (998.2 * area), rel=1e-12)
    assert out["pressure_drop"] > 0


def test_the_exchanger_balances_energy_on_its_own_at_every_operating_point():
    evidence = get("heat_exchanger").evidence()
    assert evidence.checks["energy_balance_relative"] < 1e-12
    assert 0.0 <= evidence.checks["effectiveness"] <= 1.0
    out = get("heat_exchanger").run(m_hot=4.0, T_hot_in=363.15, T_cold_in=293.15)
    assert out["duty_hot"] == pytest.approx(out["duty_cold"], rel=1e-12)
    # the second law at each end of a counterflow exchanger; the outlets themselves may cross
    assert out["T_hot_out"] >= 293.15 and out["T_cold_out"] <= 363.15


def test_the_valve_agrees_with_the_iec_sizing_and_obeys_the_square_root_law():
    evidence = get("control_valve").evidence()
    assert evidence.checks["sie_dp"] < 1e-12
    assert evidence.checks["sqrt_law_ratio"] == pytest.approx(2 ** 0.5, rel=1e-12)
    assert evidence.checks["closed_valve_flow"] == 0.0
    assert evidence.checks["reversed_refused"] == 1.0


def test_a_component_without_a_check_says_it_was_not_validated():
    bare = EngineeringComponent(
        name="bare", kind="example", geometry=Geometry("cylinder", {"length": 1.0}),
        equations=("continuity",), ports=(Port("a", "mass flow", "kg/s", "in"),
                                          Port("b", "mass flow", "kg/s", "out")),
        solvers=("trivial",), solve=lambda a: {"b": a})
    evidence = bare.evidence()
    assert not evidence.ok
    assert "carries no independent check" in evidence.problems[0]


def test_a_component_missing_its_bundle_is_refused_at_construction():
    ports = (Port("a", "mass flow", "kg/s", "in"), Port("b", "mass flow", "kg/s", "out"))
    with pytest.raises(ValueError, match="solves no equation"):
        EngineeringComponent("x", "example", Geometry("cylinder", {"length": 1.0}), (), ports, ("s",), lambda a: a)
    with pytest.raises(ValueError, match="no compatible solver"):
        EngineeringComponent("x", "example", Geometry("cylinder", {"length": 1.0}), ("continuity",), ports, (),
                             lambda a: a)
    with pytest.raises(ValueError, match="input and one output"):
        EngineeringComponent("x", "example", Geometry("cylinder", {"length": 1.0}), ("continuity",),
                             (ports[0],), ("s",), lambda a: a)
    with pytest.raises(ValueError, match="dimension must be positive"):
        Geometry("cylinder", {"length": 0.0})


def test_running_a_component_without_its_input_is_refused_before_the_physics():
    with pytest.raises(KeyError, match="missing input"):
        get("pipe").run()


def test_a_component_plugs_into_a_coupled_system_through_its_own_ports():
    """The bundle is what makes composition possible: the ports are already typed."""
    pipe = get("pipe")
    consumer = EngineeringComponent(
        name="sink", kind="example", geometry=Geometry("cylinder", {"length": 1.0}),
        equations=("continuity",),
        ports=(Port("pressure_drop", "pressure drop", "Pa", "in"), Port("q", "heat flow", "W", "out")),
        solvers=("trivial",), solve=lambda pressure_drop: {"q": float(pressure_drop) * 2.0}, check=lambda: ComponentEvidence("sink"))
    system = System([pipe, consumer], [("pipe.pressure_drop", "sink.pressure_drop")],
                    boundaries=("pipe.m_dot",))
    assert system.problems == []
    out = system.run(until=1.0, state={"pipe.m_dot": 1.0})
    assert out["state"]["sink.q"] > 0


def test_an_unknown_component_lists_the_catalogue():
    with pytest.raises(KeyError, match="the catalogue has"):
        get("pump")
    assert set(CATALOG) == set(list_components())
