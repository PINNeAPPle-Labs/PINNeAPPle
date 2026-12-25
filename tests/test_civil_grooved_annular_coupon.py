from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_grooved_annular_coupon import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_grooved_annular_coupon import (
    GroovedCouponConfig,
    audit,
    solve,
)


def test_limits():
    c = GroovedCouponConfig(relief_m=0)
    native_check(audit(c, solve(c)))
    assert np.all(solve(replace(c, pressure_pa=0))["displacement_m"] == 0)


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert all(v["native_screen"] == "PASS" for v in d["resolutions"].values())
    assert all(v["passed"] for v in d["sensitivity"].values())


def test_archive(tmp_path):
    c = GroovedCouponConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    assert (f.parent / "coupon.scad").is_file()
    assert (f.parent / "surface.obj").is_file()
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["gauss_stress_pa"][0, 0, 0] += 1000
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError, match="gauss_stress_pa"):
        audit_native(f, {}, {}, q, y, config=c)


def test_legacy():
    from pinneapple_physics.pde_environment.presets import get_preset

    s = get_preset("threaded_coupling_tc50_box")
    assert s.fields == ("u_r", "u_z")
    assert s.conditions[1].traction_map == {"tz": "u_z"}
    assert s.solver_spec["params"]["mesh_file"] == "mesh.msh"
