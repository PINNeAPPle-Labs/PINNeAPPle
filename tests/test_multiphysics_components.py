"""Components composed through typed ports, at their own rates, with the interface measured."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_simulation.multiphysics.components import (
    Component,
    Port,
    PortMismatch,
    System,
)


def _heat_source(rate: float = 0.5, flux: float = 100.0):
    return Component("pipe", [Port("q", "heat flux", "W/m2", "out")],
                     step=lambda dt, u: {"q": flux}, rate=rate, evidence={"bench": "ASTM C177", "error": 0.3})


def _wall(rate: float = 1.0, evidence=True):
    return Component("wall", [Port("q_in", "heat flux", "W/m2", "in"), Port("T", "temperature", "K", "out")],
                     step=lambda dt, u: {"T": 300.0 + 2.0 * u["q_in"]}, rate=rate,
                     evidence={"closed_form": "Tm = q L / k", "error_K": 0.1} if evidence else None)


# ---------------------------------------------------------------------------
# typed ports
# ---------------------------------------------------------------------------

def test_matching_ports_compose_and_a_quantity_mismatch_is_refused_by_name():
    ok = System([_heat_source(), _wall()], [("pipe.q", "wall.q_in")])
    assert ok.problems == []
    assert ok.order() == ["pipe", "wall"]

    wrong = System([_heat_source(), Component("wall", [Port("q_in", "temperature", "K", "in")])],
                   [("pipe.q", "wall.q_in")])
    assert len(wrong.problems) == 1
    assert "carries 'heat flux'" in wrong.problems[0] and "carries 'temperature'" in wrong.problems[0]


def test_a_unit_mismatch_is_refused_even_when_the_quantity_matches():
    imperial = Component("wall", [Port("q_in", "heat flux", "BTU/(h ft2)", "in")])
    system = System([_heat_source(), imperial], [("pipe.q", "wall.q_in")])
    assert any("W/m2" in why and "BTU/(h ft2)" in why for why in system.problems)


def test_a_connection_that_does_not_run_from_an_out_port_to_an_in_port_is_refused():
    two_outputs = System([_heat_source(),
                          Component("other", [Port("q2", "heat flux", "W/m2", "out")])],
                         [("pipe.q", "other.q2")])
    assert any("both 'out'" in why for why in two_outputs.problems)


def test_an_input_with_nothing_feeding_it_is_reported():
    system = System([_wall()], [])
    assert any("nothing feeding it" in why for why in system.problems)
    assert system.traces["unused_outputs"] == ["wall.T"]


def test_a_port_without_a_quantity_or_a_unit_is_not_a_port():
    with pytest.raises(ValueError, match="no quantity or no unit"):
        Port("q", "", "W/m2", "in")
    with pytest.raises(ValueError, match="direction must be one of"):
        Port("q", "heat flux", "W/m2", "sideways")


def test_a_cycle_has_no_stepping_order_and_says_so():
    import dataclasses

    a = _heat_source()
    b = Component("wall", [Port("q_in", "heat flux", "W/m2", "in"),
                           Port("q_back", "heat flux", "W/m2", "out")],
                  step=lambda dt, u: {"q_back": 1.0})
    system = System([a, b], [("pipe.q", "wall.q_in"), ("wall.q_back", "pipe.q")])
    # both ports are 'out' on the wrong side: the wiring problems are reported first
    assert system.problems
    with pytest.raises(PortMismatch, match="does not compose"):
        system.run(until=1.0)
    del dataclasses


# ---------------------------------------------------------------------------
# per-component evidence
# ---------------------------------------------------------------------------

def test_each_component_keeps_its_own_validation_record_through_composition():
    a, b = _heat_source(), _wall()
    system = System([a, b], [("pipe.q", "wall.q_in")])
    evidence = system.evidence()
    assert evidence["pipe"] == {"bench": "ASTM C177", "error": 0.3}
    assert evidence["wall"] == {"closed_form": "Tm = q L / k", "error_K": 0.1}
    assert evidence["pipe"] is a.evidence          # handed back, not copied into something else
    assert system.validated() == {"pipe": True, "wall": True}

    bare = System([_heat_source(), _wall(evidence=False)], [("pipe.q", "wall.q_in")])
    assert bare.validated() == {"pipe": True, "wall": False}   # composition does not validate anything


def test_composing_does_not_overwrite_a_components_evidence():
    a, b = _heat_source(), _wall()
    System([a, b], [("pipe.q", "wall.q_in")]).run(until=2.0)
    assert a.evidence == {"bench": "ASTM C177", "error": 0.3}
    assert b.evidence["error_K"] == 0.1


# ---------------------------------------------------------------------------
# multi-rate
# ---------------------------------------------------------------------------

def test_each_component_steps_at_its_own_rate():
    system = System([_heat_source(rate=0.5), _wall(rate=1.0)], [("pipe.q", "wall.q_in")])
    result = system.run(until=2.0)
    assert result["dt_base"] == 0.5
    assert result["calls"] == {"pipe": 4, "wall": 2}   # twice as fast, twice as many steps
    assert result["state"]["wall.T"] == pytest.approx(300.0 + 2.0 * 100.0)


def test_a_consumer_waits_for_a_producer_that_is_slower_than_it():
    """A component cannot advance on an input that has not arrived; the time it owed is kept."""
    slow_source = _heat_source(rate=2.0)
    fast_wall = _wall(rate=0.5)
    system = System([slow_source, fast_wall], [("pipe.q", "wall.q_in")])
    result = system.run(until=2.0)
    assert result["calls"]["pipe"] == 1
    assert system.traces["starved"]["wall"] > 0
    assert result["state"]["wall.T"] == pytest.approx(500.0)


def test_an_input_that_never_arrives_is_an_error_not_a_state_the_run_invented():
    source = _heat_source(rate=4.0)
    wall = _wall(rate=0.5)
    system = System([source, wall], [("pipe.q", "wall.q_in")])
    with pytest.raises(ValueError, match="cannot advance on an input that never arrives"):
        system.run(until=0.25)


def test_the_step_count_must_be_positive():
    system = System([_heat_source(), _wall()], [("pipe.q", "wall.q_in")])
    with pytest.raises(ValueError, match="until must be positive"):
        system.run(until=0.0)


# ---------------------------------------------------------------------------
# the interface, measured
# ---------------------------------------------------------------------------

def test_a_non_matching_interface_conserves_what_it_moves():
    source_edges = np.array([0.0, 1.0, 2.0, 3.0])          # 3 cells
    target_edges = np.linspace(0.0, 3.0, 7)               # 6 cells, no shared interior boundary
    values = np.array([2.0, 5.0, 1.0])
    measured = System.conservation(source_edges, target_edges, values)
    assert measured["conserved"] is True, measured.get("why")
    assert measured["conservation_error"] <= 1e-12
    assert measured["constant_error"] == 0.0
    assert measured["source_cells"] == 3 and measured["target_cells"] == 6
    # the integrals are the ones the numbers say they are, worked out by hand
    assert measured["integral_before"] == pytest.approx(2.0 * 1 + 5.0 * 1 + 1.0 * 1)
    assert measured["integral_after"] == pytest.approx(measured["integral_before"], rel=1e-12)
    assert measured["linear_l1"] >= 0.0                    # first order by construction, reported not asserted


def test_a_tolerance_the_transfer_cannot_meet_is_reported_not_rounded_away():
    source_edges = np.array([0.0, 1.0, 2.0])
    target_edges = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    measured = System.conservation(source_edges, target_edges, np.array([1.0, 3.0]), tol=-1.0)
    assert measured["conserved"] is False
    assert "the integral went from" in measured["why"]


def test_two_interfaces_that_do_not_overlap_have_nothing_to_transfer():
    with pytest.raises(ValueError, match="do not overlap"):
        System.conservation(np.array([0.0, 1.0]), np.array([5.0, 6.0]), np.array([1.0]))
