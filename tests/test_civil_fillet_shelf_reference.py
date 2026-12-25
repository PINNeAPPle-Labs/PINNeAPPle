"""Low-load civil original geometry and native solver smoke."""

import os
import shutil

import pytest
from pinneapple_simulation.external_solvers.calculix.study import geo_l_bracket

from benchmarks.industrial.civil_fillet_shelf.run import SIZES, native


def test_original_geometry_and_limits(tmp_path):
    text = geo_l_bracket()
    assert "Physical Volume" in text
    assert "BooleanDifference" in text
    assert len(SIZES) == 3 and SIZES[0] > SIZES[-1]
    with pytest.raises(ValueError):
        native(tmp_path / "bad", SIZES[0], 2000.0)


@pytest.mark.skipif(
    not shutil.which("gmsh")
    or not (os.getenv("PINNEAPPLE_CCX") or shutil.which("ccx")),
    reason="native CCX and Gmsh required",
)
def test_native_civil_coupon(tmp_path):
    r = native(tmp_path / "native", SIZES[0], 25.0)
    assert r["element"] == "C3D10"
    assert r["force_error"] < 1e-4
    assert r["moment_error"] < 1e-4
    assert r["fixed_error"] == 0
    assert r["section_relative_error"] < 0.06
