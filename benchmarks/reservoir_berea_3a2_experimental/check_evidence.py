"""Check that the frozen evidence preserves the measured negative result."""
from pathlib import Path
import hashlib
import json
import numpy as np
ROOT=Path(__file__).resolve().parent

def check():
    report=json.loads((ROOT/"results.json").read_text())
    for name,digest in report["inputs_sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    p=np.loadtxt(ROOT/"pressure_comparison.csv",delimiter=",",skiprows=1)
    r=np.loadtxt(ROOT/"recovery_comparison.csv",delimiter=",",skiprows=1)
    checks=report["checks"]
    np.testing.assert_allclose(np.mean(abs(p[:,1]-p[:,2])),checks["normalized_pressure_MAE"]["value"])
    np.testing.assert_allclose(np.max(abs(p[:,1]-p[:,2])),checks["normalized_pressure_max_abs_error"]["value"])
    np.testing.assert_allclose(np.sqrt(np.mean((r[:,1]-r[:,2])**2)),checks["normalized_recovery_RMSE"]["value"])
    np.testing.assert_allclose(np.max(abs(r[:,1]-r[:,2])),checks["normalized_recovery_max_abs_error"]["value"])
    np.testing.assert_allclose(np.mean(abs(p[:,2]-p[:,3])),checks["finest_two_pressure_MAE_difference"]["value"])
    np.testing.assert_allclose(np.mean(abs(r[:,2]-r[:,3])),checks["finest_two_recovery_MAE_difference"]["value"])
    assert len(p)==12 and len(r)==25
    assert [v["cells"] for v in report["runs"]]==[60,120,240,480]
    assert report["status"]=="REJECT_LIMITED"
    assert {k for k,v in checks.items() if not v["pass"]}=={
        "normalized_pressure_MAE","normalized_pressure_max_abs_error"}
    print("Frozen experimental evidence checks PASS; qualification REJECT_LIMITED")
if __name__=="__main__":check()
