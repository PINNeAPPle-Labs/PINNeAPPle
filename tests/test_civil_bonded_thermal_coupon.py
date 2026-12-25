"""Independent analytical and native 3D coupled coupon checks."""
import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks/industrial/civil_bonded_thermal_coupon/run.py"
SPEC = importlib.util.spec_from_file_location("civil_bonded_thermal_coupon", SOURCE)
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_uniform_analytical_reference():
    p={"L":.05,"W":.004,"t1":.0005,"t2":.0005,"bottom":10.,"top":10.}
    temp,flux,_,kap=study.analytical(p,[0.,.0005,.001])
    m,n=p["t1"]/p["t2"],study.E[0]/study.E[1]
    ref=6*(study.ALPHA[1]-study.ALPHA[0])*10*(1+m)**2/(
        (p["t1"]+p["t2"])*(3*(1+m)**2+(1+m*n)*(m*m+1/(m*n))))
    assert np.allclose(temp,303.15)
    assert flux==0.
    assert kap==pytest.approx(ref)


def test_split_and_actual_native(tmp_path):
    ds=study.designs()
    assert ds==study.designs()
    assert sorted(i for ids in study.SPLIT.values() for i in ids)==list(range(16))
    if not shutil.which("ccx"):
        pytest.skip("native CalculiX required")
    p={"L":.05,"W":.004,"t1":.0005,"t2":.0005,"bottom":10.,"top":20.}
    x,y,r=study.native(p,tmp_path/"native",(24,3,2))
    assert x.shape==(500,9) and y.shape==(500,2)
    assert r["heat_balance_error"]<1e-5
    assert r["heat_reference_error"]<1e-5
    assert r["force_balance_error"]<1e-4
    assert r["moment_balance_error"]<1e-4
    assert r["curvature_error"]<.1


def test_outside_low_temperature_scope(tmp_path):
    p=dict(study.designs()[0],top=300.)
    with pytest.raises(ValueError,match="low-temperature"):
        study.native(p,tmp_path/"outside",(12,2,1))
    assert not (tmp_path/"outside").exists()
