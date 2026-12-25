"""Native three-dimensional low-load elasticity coupon and split checks."""
import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks/industrial/civil_3d_elastic_plate/run.py"
SPEC = importlib.util.spec_from_file_location("civil_3d_elastic_plate", SOURCE)
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_disjoint_geometry_groups():
    ds = study.designs()
    assert ds == study.designs()
    assert len({(p["L"], p["W"], p["t"], p["d"]) for p in ds}) == 16
    assert sorted(i for ids in study.SPLIT.values() for i in ids) == list(range(16))


def test_scope_rejected(tmp_path):
    p = dict(study.designs()[0], sig=50e6)
    with pytest.raises(ValueError, match="low-load"):
        study.native(p, tmp_path/"outside", .004)
    assert not (tmp_path/"outside").exists()


def test_actual_native_plate(tmp_path):
    if not shutil.which("gmsh") or not shutil.which("ccx"):
        pytest.skip("native gmsh and CalculiX required")
    p = {"L": .2, "W": .05, "t": .004, "d": .01, "sig": 1e5}
    x, y, m = study.native(p, tmp_path/"native", .004)
    assert x.shape == (512, 8) and y.shape == (512, 2)
    assert m["element"] == "C3D10"
    assert m["force_error"] < 1e-4
    assert m["far_field_error"] < .05
    assert m["left_ux_error"] == 0.
    assert np.isfinite(y).all()
    assert np.max(abs(y[:48, 1])) == 0.
