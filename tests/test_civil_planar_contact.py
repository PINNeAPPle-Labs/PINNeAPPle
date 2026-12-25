"""Study protocol checks (native one-case test requires CalculiX)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks/industrial/civil_planar_contact/run.py"
SPEC = importlib.util.spec_from_file_location("civil_planar_contact", SOURCE)
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_frozen_disjoint_geometry_groups():
    ds = study.designs()
    assert ds == study.designs()
    assert len(ds) == 20
    groups = [i for group in study.SPLIT.values() for i in group]
    assert sorted(groups) == list(range(20))
    assert len({(p["lado"], p["altura_base"], p["altura_bloco"]) for p in ds}) == 20
    assert all(.08 <= p["pressao"] <= .25 and p["deslizamento"] <= .02 for p in ds)


def test_native_low_load_coupon(tmp_path):
    from pinneapple_simulation.external_solvers.calculix.contact.run import ccx_binary

    if ccx_binary() is None:
        pytest.skip("native CalculiX not installed")
    params = dict(study.designs()[0], malha=3)
    x, y, result = study.native(params, tmp_path / "native")
    assert x.shape == (16, 8) and y.shape == (16, 2)
    assert np.isfinite(y).all()
    assert np.all(y >= 0)
    assert np.max(y[:, 1] - params["friccao"] * y[:, 0]) < 1e-4
    reaction = result["measured"]["reactions"]["BFIX"]
    assert abs(reaction["fy"]) == pytest.approx(params["pressao"] * params["lado"]**2, rel=.02)
    assert abs(reaction["fx"]) == pytest.approx(
        params["friccao"] * params["pressao"] * params["lado"]**2, rel=.02)
    assert all(c["outcome"] == "pass" for c in result["checks"])


def test_high_load_rejected_before_solver(tmp_path):
    params = dict(study.designs()[0], pressao=5.)
    with pytest.raises(ValueError, match="low-load"):
        study.native(params, tmp_path / "outside")
    assert not (tmp_path / "outside").exists()
