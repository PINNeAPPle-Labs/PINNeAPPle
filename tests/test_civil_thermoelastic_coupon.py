from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_thermoelastic_coupon import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_thermoelastic_coupon import (
    ThermoCouponConfig,
    audit,
    solve,
)


def test_limits():
    c = ThermoCouponConfig(gauge_ratio=1)
    native_check(audit(c, solve(c)))
    for support in ("free", "fixed"):
        z = replace(c, cold_rise=c.hot_rise, support=support)
        native_check(audit(z, solve(z)))
    assert np.all(solve(replace(c, alpha=0))["displacement"] == 0)


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert all(v["native_screen"] == "PASS" for v in d["resolutions"].values())
    assert all(v["passed"] for v in d["sensitivity"].values())


def test_archive(tmp_path):
    c = ThermoCouponConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    assert (f.parent / "coupon.scad").is_file()
    assert (f.parent / "native_midplane.obj").is_file()
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["heat_flux"][0, 0, 0] += 1
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError, match="heat_flux"):
        audit_native(f, {}, {}, q, y, config=c)


def test_legacy():
    from pinneapple_physics.pde_environment.presets import get_preset

    s = get_preset("thermoelasticity_2d")
    assert s.fields == ("ux", "uy", "T")
    assert s.pde.meta["formulation"] == "thermoelastic_plane_stress"
