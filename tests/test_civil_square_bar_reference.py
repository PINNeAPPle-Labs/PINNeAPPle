"""Reference/scope and actual static native cross-solver checks."""
import importlib.util
import shutil
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks/industrial/civil_square_bar_reference/run.py"
SPEC = importlib.util.spec_from_file_location("civil_square_bar_reference", SOURCE)
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_fixed_geometry_groups():
    ds = study.designs()
    assert ds == study.designs()
    assert len({(p["L"],p["a"]) for p in ds}) == 16


def test_scope_rejected(tmp_path):
    with pytest.raises(ValueError,match="low-load"):
        study.native({"L":.2,"a":.02,"T":10.},tmp_path/"outside",(24,6,6))
    assert not (tmp_path/"outside").exists()


def test_actual_native_and_builtin(tmp_path):
    if not shutil.which("ccx"):
        pytest.skip("native CalculiX required")
    p={"L":.2,"a":.02,"T":.001}
    r=study.native(p,tmp_path/"native",(24,6,6))
    assert r["force_error"]<1e-4 and r["moment_error"]<1e-4
    assert r["applied_torque_error"]<1e-10
    assert r["energy_error"]<1e-7
    assert r["same_mesh_displacement_error"]<.001
    assert r["twist_error"]<.03 and r["shear_error"]<.06
