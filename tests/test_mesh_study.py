"""Mesh-family studies (#437): the grid convergence index of a case's own quantities.

Two levels of test.

The driver is checked against synthetic solvers whose error is known analytically to scale as a power of h, so the
recovered observed order and the Richardson-extrapolated value can be compared with the truth rather than with
expectation. The recording side is checked with a stand-in context: what matters there is that the band lands as a
metric and as a ``kind="uncertainty"`` check, because that is what the trust card's uncertainty stage reads.

The one end-to-end case runs the finite-element solver on three real meshes of the cantilever, which is fast (a
fraction of a second per mesh at these sizes) and is the case the lab experiment itself studies.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_analysis.verification.mesh_family import MeshFamily, mesh_family
from pinneapple_lab.mesh_study import mesh_study

# ---------------------------------------------------------------------------
# The driver, against solvers whose order is known
# ---------------------------------------------------------------------------

def _second_order(n: float) -> dict:
    return {"q": 1.0 + 2.0 / n ** 2}


def _first_order(n: float) -> dict:
    return {"q": 1.0 + 2.0 / n}


def test_a_second_order_scheme_comes_back_as_second_order():
    family = mesh_family(_second_order, (6, 12, 24))
    assert family.quantities["q"]["order"] == pytest.approx(2.0, abs=1e-6)
    assert family.quantities["q"]["extrapolated"] == pytest.approx(1.0, abs=1e-9)
    # the band shrinks with the mesh: 2/24^2 relative to 1.0, scaled by the safety factor and the ratio
    assert family.band("q") < 0.01


def test_a_first_order_scheme_is_not_reported_as_second():
    family = mesh_family(_first_order, (6, 12, 24))
    assert family.quantities["q"]["order"] == pytest.approx(1.0, abs=1e-6)


def test_the_spacing_can_be_given_directly():
    # a cell size instead of a count: the order must not depend on which knob the solver exposes
    family = mesh_family(lambda h: {"q": 1.0 + 3.0 * h ** 2}, (1 / 6, 1 / 12, 1 / 24), h_of=lambda h: h)
    assert family.quantities["q"]["order"] == pytest.approx(2.0, abs=1e-6)


def test_several_quantities_are_followed_independently():
    family = mesh_family(lambda n: {"a": 1.0 + 1.0 / n ** 2, "b": 2.0 + 5.0 / n}, (6, 12, 24), ("a", "b"))
    assert family.quantities["a"]["order"] == pytest.approx(2.0, abs=1e-6)
    assert family.quantities["b"]["order"] == pytest.approx(1.0, abs=1e-6)
    rows = family.table()
    assert [r["quantity"] for r in rows] == ["a", "b"]


def test_a_mesh_family_is_a_report_not_a_bare_number():
    family = mesh_family(_second_order, (6, 12, 24))
    assert isinstance(family, MeshFamily)
    assert family.resolutions == (6.0, 12.0, 24.0)
    assert len(family.spacing) == 3


# ---------------------------------------------------------------------------
# What it refuses
# ---------------------------------------------------------------------------

def test_two_meshes_are_refused():
    with pytest.raises(ValueError, match="at least three"):
        mesh_family(_second_order, (6, 12))


def test_a_ladder_that_does_not_refine_is_refused():
    """Coarse first is the contract; a ladder whose spacing does not fall would run the study backwards."""
    with pytest.raises(ValueError, match="coarse to fine"):
        mesh_family(_second_order, (24, 12, 6))


def test_a_varying_ratio_is_refused():
    with pytest.raises(ValueError, match="constant ratio"):
        mesh_family(_second_order, (6, 12, 30))


def test_a_quantity_that_does_not_move_is_refused():
    """A mesh-insensitive result has no band to report; reporting one would be decoration."""
    with pytest.raises(ValueError, match="identical"):
        mesh_family(lambda n: {"q": 1.0}, (6, 12, 24))


def test_a_missing_quantity_is_refused():
    with pytest.raises(ValueError, match="missing"):
        mesh_family(lambda n: {"a": 1.0 + 1 / n} if n < 20 else {"b": 1.0}, (6, 12, 24), ("a",))


def test_a_non_finite_value_is_refused():
    with pytest.raises(ValueError, match="not finite"):
        mesh_family(lambda n: {"q": np.nan if n > 20 else 1.0 + 1 / n}, (6, 12, 24))


# ---------------------------------------------------------------------------
# The lab recording side
# ---------------------------------------------------------------------------

class _Ctx:
    """The slice of the experiment context this test needs: metrics, checks and inputs."""

    def __init__(self):
        self.metrics, self.checks, self.inputs = {}, {}, {}

    def metric(self, name, value, step=None):
        self.metrics[name] = value

    def check(self, name, passed=None, *, value=None, reference=None, rtol=None, atol=None, max=None, min=None,
              detail="", kind="reference", **kwargs):
        if passed is None and value is not None:
            passed = (max is None or float(value) <= float(max)) and (min is None or float(value) >= float(min))
        self.checks[name] = {"passed": True if passed is None else bool(passed), "value": value, "kind": kind,
                             "detail": detail}

    def input(self, name, value):
        self.inputs[name] = value
        return name


def test_the_band_is_recorded_as_an_uncertainty_check():
    ctx = _Ctx()
    out = mesh_study(ctx, "beam", _second_order, (6, 12, 24), ("q",), order=2.0, max_band=0.05)
    assert out["q"]["gci"] < 0.05
    assert "beam_q_gci" in ctx.metrics
    check = ctx.checks["beam_q_discretisation_uncertainty"]
    assert check["kind"] == "uncertainty", "the trust card's uncertainty stage reads this kind"
    assert check["passed"]
    assert "beam_q_meshes" in ctx.inputs and len(ctx.inputs["beam_q_meshes"]["values"]) == 3


def test_a_band_above_the_tolerance_is_recorded_as_a_failure():
    ctx = _Ctx()
    mesh_study(ctx, "beam", lambda n: {"q": 1.0 + 200.0 / n}, (6, 12, 24), ("q",), order=1.0, max_band=0.01)
    assert not ctx.checks["beam_q_discretisation_uncertainty"]["passed"]


# ---------------------------------------------------------------------------
# The real case the solid_fem experiment studies
# ---------------------------------------------------------------------------

def test_the_finite_element_cantilever_has_a_measured_band():
    """Three real meshes of the same beam, through the solver the lab uses: the band is measured, not assumed."""
    from pinneapple_lab.experiments.structures import build

    def _at(nx: float) -> dict:
        nx = int(nx)
        _mesh, fem, _ref, _model = build("cantilever", elements=(nx, max(1, nx // 3), max(1, 2 * nx // 3)))
        res = fem.solve()
        return {"max_von_mises_MPa": float(res.von_mises.max()) / 1e6,
                "max_displacement_mm": float(np.linalg.norm(res.u, axis=1).max()) * 1e3}

    family = mesh_family(_at, (6, 12, 24))
    # The stress at the clamp converges more slowly than the displacement: the band has to be a measured number in a
    # plausible range, not a round one.
    assert 0.0 < family.band("max_von_mises_MPa") < 0.10
    assert 0.0 < family.quantities["max_displacement_mm"]["order"] < 4.0
