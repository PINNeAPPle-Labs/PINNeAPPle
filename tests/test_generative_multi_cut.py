"""Civil CAD regression: every tool in a multi-tool boolean cut must be applied."""
from __future__ import annotations

import math

import pytest

pytest.importorskip("cadquery")

from pinneapple_design.generative.compile import compile_spec
from pinneapple_design.generative.ir import GeometrySpec


def translate(part, x, y, z):
    return {"op": "translate", "part": part, "x": x, "y": y, "z": z}


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_all_disjoint_through_holes_are_cut(count):
    plate = {"op": "box", "length": 30, "width": 20, "height": 10}
    centers = [(-8, -4), (-8, 4), (8, -4), (8, 4)]
    cutters = [
        translate({"op": "cylinder", "diameter": 4, "height": 12}, x, y, -6)
        for x, y in centers[:count]
    ]
    spec = GeometrySpec.from_dict({"part": {"op": "cut", "parts": [plate, *cutters]}})
    result = compile_spec(spec)
    assert result.components["part"].valid
    assert result.measurements["n_solids"] == 1
    expected = 30 * 20 * 10 - count * math.pi * 2**2 * 10
    assert result.measurements["volume"] == pytest.approx(expected, rel=1e-7)


def test_overlapping_tools_are_not_double_counted():
    plate = {"op": "box", "length": 30, "width": 20, "height": 10}
    tool = {"op": "box", "length": 6, "width": 4, "height": 12}
    cutters = [translate(tool, x, 0, 0) for x in (-3, 0, 9)]
    result = compile_spec(GeometrySpec.from_dict({"part": {"op": "cut", "parts": [plate, *cutters]}}))
    # First two slots overlap by 3 mm; the third slot is disjoint.
    removed_area = (6 + 6 - 3 + 6) * 4
    assert result.components["part"].valid
    assert result.measurements["n_solids"] == 1
    assert result.measurements["volume"] == pytest.approx(6000 - removed_area * 10, rel=1e-7)
