from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_static_elasticity_coupon import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_static_elasticity_coupon import (
    CouponConfig,
    audit,
    solve,
)


def test_affine_and_zero():
    c = CouponConfig(nu=0)
    d = audit(c, solve(c))
    native_check(d)
    assert d["affine_relative_l2"] < 1e-9
    assert abs(d["axial_compliance_ratio"] - 1) < 1e-9
    zero = replace(c, pressure=0)
    assert np.all(solve(zero)["displacement"] == 0)
    native_check(audit(zero, solve(zero)))


def test_convergence(tmp_path):
    r = run_convergence(tmp_path / "study")
    assert all(d["native_screen"] == "PASS" for d in r["resolutions"].values())
    assert all(d["passed"] for d in r["sensitivity"].values())


def test_archive_tamper(tmp_path):
    c = CouponConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["stress"][0, 0, 0] += 1e6
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError, match="stress"):
        audit_native(f, {}, {}, q, y, config=c)


def test_legacy_map():
    from pinneapple_physics.pde_environment.presets import get_preset

    s = get_preset("linear_elasticity_3d")
    assert s.fields == ("ux", "uy", "uz")
    assert s.conditions[1].traction_map == {"tx": "ux", "ty": "uy", "tz": "uz"}
    assert s.conditions[0].selector == {"tag": "fixed"}
