"""Native eigenvalue and explicit FRD mode association regression."""
import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks/industrial/civil_column_eigen/run.py"
SPEC = importlib.util.spec_from_file_location("civil_column_eigen", SOURCE)
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_fixed_cases_and_analytic_reference():
    assert study.designs() == study.designs()
    assert len({(p["L_m"],p["a_m"]) for p in study.designs()}) == 16
    assert study.euler(.2,.004) == pytest.approx(2.763489232305)


def test_tampered_eigen_tags_fail_closed(tmp_path):
    dat=tmp_path/"job.dat"
    frd=tmp_path/"job.frd"
    dat.write_text("B U C K L I N G   F A C T O R   O U T P U T\n 1 2.0\n 2 2.0\n")
    frd.write_text("100CL 101 0.0\n100CL 102 2.0\n100CL 103 2.0\n")
    assert np.array_equal(study.read_eigen_values(dat,frd),[2,2])
    frd.write_text("100CL 101 0.0\n100CL 102 2.0\n100CL 103 3.0\n")
    with pytest.raises(ValueError,match="disagree"):
        study.read_eigen_values(dat,frd)


def test_actual_native_shape(tmp_path):
    if not shutil.which("ccx"):
        pytest.skip("native CalculiX unavailable")
    r=study.native({"L_m":.2,"a_m":.004},tmp_path/"native",(20,2,2))
    assert r["eigenvalue_relative_error"]<.02
    assert r["shape_error"]<.03
    assert r["base_mode_displacement"]==0.
    f=np.load(tmp_path/"native"/"fields.npz")
    assert f["modes"].shape[0]==2
    assert f["reference_state"].shape==f["modes"][0].shape
