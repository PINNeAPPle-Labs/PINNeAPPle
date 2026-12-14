"""A field crossing an interface that the two sides do not discretise the same way.

The property that matters in a coupled run is conservation: what leaves one side arrives at the other. These tests
measure it rather than assert it — the integral before and after, a constant field, and the order of accuracy the
conservation costs — and they measure the coupling report the same way, from a real iteration's own history.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_simulation.multiphysics.coupling import (
    CouplingNotConverged,
    Participant,
    convergence,
    gauss_seidel,
    monolithic,
    one_way,
    require_converged,
)
from pinneapple_simulation.multiphysics.transfer import check, transfer_1d, transfer_2d

#: Two discretisations of the same interval that are not refinements of each other.
COARSE = np.linspace(0.0, 1.0, 5)
UNEVEN = np.array([0.0, 0.1, 0.25, 0.3, 0.5, 0.55, 0.8, 0.9, 1.0])


# ---------------------------------------------------------------------------------------------- the transfer
def test_the_integral_survives_a_non_matching_interface():
    """The one property a coupling cannot do without: nothing is created or destroyed at the seam."""
    values = np.array([1.0, 2.0, 3.0, 4.0])
    moved = transfer_1d(COARSE, UNEVEN, values)
    before = float(np.sum(np.diff(COARSE) * values))
    after = float(np.sum(np.diff(UNEVEN) * moved.values))
    assert after == pytest.approx(before, rel=1e-14)


def test_a_constant_field_arrives_as_the_same_constant():
    moved = transfer_1d(COARSE, UNEVEN, np.full(4, 3.25))
    assert np.allclose(moved.values, 3.25, rtol=0.0, atol=1e-14)


def test_the_transfer_is_first_order_and_the_check_says_so():
    """First order is the honest price of conservation; it is measured, not promised."""
    errors = []
    for n in (4, 8, 16, 32):
        source = np.linspace(0.0, 1.0, n + 1)
        target = np.linspace(0.0, 1.0, 3 * n + 1)          # a 3:1 refinement, so never a shared mesh
        errors.append(check(source, target, np.full(n, 1.0))["linear_l1"])
    orders = [float(np.log2(errors[i] / errors[i + 1])) for i in range(len(errors) - 1)]
    assert all(order == pytest.approx(1.0, abs=0.05) for order in orders), orders


def test_refining_only_the_target_does_not_improve_the_answer():
    """The error is the source's cell width: a caller who refines the wrong side should see that in the numbers."""
    source = np.linspace(0.0, 1.0, 5)
    fine = check(source, np.linspace(0.0, 1.0, 9), np.full(4, 1.0))["linear_l1"]
    finer = check(source, np.linspace(0.0, 1.0, 65), np.full(4, 1.0))["linear_l1"]
    assert finer == pytest.approx(fine, rel=1e-12)


def test_a_target_the_source_does_not_reach_is_zero_and_reported_as_uncovered():
    """Filling a gap with zero silently is the failure this reports instead."""
    moved = transfer_1d(np.array([0.0, 0.5]), np.array([0.0, 0.5, 1.0]), np.array([2.0]))
    assert moved.values[1] == 0.0
    assert moved.uncovered == pytest.approx(0.5)


def test_a_partial_overlap_conserves_over_the_part_that_overlaps():
    """The cell inside the source keeps its value, the cell outside is zero, and the integral of the covered part
    is the integral of the source over the same span -- which is the whole point."""
    moved = transfer_1d(np.array([0.0, 1.0]), np.array([0.5, 1.0, 1.5]), np.array([4.0]))
    assert moved.values[0] == pytest.approx(4.0)          # [0.5, 1.0] is inside the source
    assert moved.values[1] == pytest.approx(0.0)          # [1.0, 1.5] is not
    assert moved.covered == pytest.approx(0.5)
    assert float(np.sum(np.diff(np.array([0.5, 1.0, 1.5])) * moved.values)) == pytest.approx(0.5 * 4.0)


def test_edges_that_do_not_increase_are_refused():
    with pytest.raises(ValueError, match="strictly increasing"):
        transfer_1d(np.array([0.0, 1.0, 0.5]), np.array([0.0, 1.0]), np.array([1.0, 2.0]))


def test_a_field_whose_length_does_not_match_the_cells_is_refused():
    with pytest.raises(ValueError, match="values for"):
        transfer_1d(COARSE, UNEVEN, np.array([1.0, 2.0]))


def test_a_non_finite_value_is_refused_rather_than_spread():
    with pytest.raises(ValueError, match="non-finite"):
        transfer_1d(COARSE, UNEVEN, np.array([1.0, np.nan, 3.0, 4.0]))


def test_the_check_reports_the_four_measures_it_promises():
    report = check(COARSE, UNEVEN, np.array([1.0, 2.0, 3.0, 4.0]))
    assert report["conservation_error"] < 1e-14
    assert report["constant_error"] < 1e-14
    assert report["linear_l1"] > 0.0
    assert report["uncovered"] == 0.0
    assert report["integral_before"] == pytest.approx(report["integral_after"], rel=1e-14)


def test_two_interfaces_that_do_not_overlap_are_refused():
    with pytest.raises(ValueError, match="do not overlap"):
        check(np.array([0.0, 1.0]), np.array([2.0, 3.0]), np.array([1.0]))


# ---------------------------------------------------------------------------------------------- two dimensions
def test_the_area_integral_survives_a_two_dimensional_interface():
    sx, sy = np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 4)
    tx, ty = np.array([0.0, 0.3, 0.45, 0.7, 1.0]), np.array([0.0, 0.25, 0.6, 1.0])
    values = np.arange(1.0, 13.0).reshape(3, 4)
    moved = transfer_2d(sx, sy, tx, ty, values)
    before = float(np.sum(np.outer(np.diff(sy), np.diff(sx)) * values))
    after = float(np.sum(np.outer(np.diff(ty), np.diff(tx)) * moved.values))
    assert after == pytest.approx(before, rel=1e-13)
    assert moved.values.shape == (3, 4)


def test_a_two_dimensional_field_of_the_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="source grid"):
        transfer_2d(np.linspace(0, 1, 3), np.linspace(0, 1, 3), np.linspace(0, 1, 4), np.linspace(0, 1, 4),
                    np.zeros((5, 5)))


# ---------------------------------------------------------------------------------------------- the coupling report
def _participants():
    """Two participants whose coupling contracts: ``b`` returns half of what ``a`` hands it."""
    a = Participant("fluid", "y", "x", solve=lambda y: 1.0 + 0.5 * np.asarray(y, float),
                    residual=lambda sa, y: np.asarray(sa, float) - 1.0 - 0.5 * np.asarray(y, float),
                    output=lambda sa: np.asarray(sa, float))
    b = Participant("solid", "x", "y", solve=lambda x: 0.5 * np.asarray(x, float),
                    residual=lambda sb, x: np.asarray(sb, float) - 0.5 * np.asarray(x, float),
                    output=lambda sb: np.asarray(sb, float))
    return a, b


def test_the_report_reads_a_contracting_iteration():
    a, b = _participants()
    result = gauss_seidel(a, b, np.array([0.0]), aitken=False, omega=0.5, tol=1e-10)
    report = convergence(result)
    assert report["converged"] and report["iterations"] > 1
    assert report["rate"] < 1.0 and report["contraction"] == "contracting"
    assert report["interface_residual"] <= 1e-10
    assert report["initial_residual"] > report["interface_residual"]


def test_one_way_is_reported_as_not_iterated_with_the_defect_it_leaves():
    """One-way did not converge: it never iterated, and the seam it leaves has a residual."""
    a, b = _participants()
    report = convergence(one_way(a, b, np.array([2.0])))
    assert report["contraction"] == "not iterated"
    assert report["iterations"] == 1
    assert report["interface_residual"] > 0.0


def test_the_monolithic_answer_reports_its_assembled_residual():
    a, b = _participants()
    report = convergence(monolithic(a, b, np.array([0.0]), np.array([0.0])))
    assert report["strategy"] == "monolithic"
    assert report["iterations"] > 0
    assert np.isfinite(report["interface_residual"])


def test_a_run_that_stopped_with_the_interface_moving_is_refused():
    a, b = _participants()
    stalled = gauss_seidel(a, b, np.array([0.0]), aitken=False, omega=0.0, tol=1e-12, max_iter=3)
    with pytest.raises(CouplingNotConverged, match="interface residual"):
        require_converged(stalled)


def test_a_converged_run_passes_the_refusal_and_returns_its_report():
    a, b = _participants()
    report = require_converged(gauss_seidel(a, b, np.array([0.0]), aitken=False, omega=0.5, tol=1e-10))
    assert report["converged"] and report["interface_residual"] <= 1e-8
