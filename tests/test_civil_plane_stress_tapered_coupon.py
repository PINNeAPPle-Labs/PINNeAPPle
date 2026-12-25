from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_plane_stress_tapered_coupon import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_plane_stress_tapered_coupon import (
    ThinCouponConfig,
    affine_patch,
    audit,
    solve,
)


def test_constitutive_limits():
    c = ThinCouponConfig(gauge_ratio=1, nu=0)
    d = audit(c, solve(c))
    native_check(d)
    assert d["rectangular_exact_relative"] < 1e-10
    zero = replace(c, traction_pa=0)
    assert np.all(solve(zero)["displacement"] == 0)
    d = affine_patch(ThinCouponConfig())
    assert d["displacement_relative"] < 1e-10
    assert d["strain_absolute"] < 1e-12
    assert d["epsilon_zz_absolute"] < 1e-12
    assert d["sigma_zz_pa"] < 1e-6


def test_convergence_and_thickness(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert all(v["native_screen"] == "PASS" for v in d["resolutions"].values())
    assert all(v["passed"] for v in d["sensitivity"].values())
    a, b = d["resolutions"]["grid_8"], d["resolutions"]["double_thickness"]
    assert np.isclose(a["mean_top_displacement_m"], b["mean_top_displacement_m"], rtol=1e-10)
    assert np.isclose(2 * a["strain_energy_j"], b["strain_energy_j"], rtol=1e-10)


def test_archive_and_cad(tmp_path):
    c = ThinCouponConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    assert (f.parent / "coupon.scad").is_file()
    assert (f.parent / "native_midplane.obj").is_file()
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["epsilon_zz"][0, 0] += 0.01
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError, match="epsilon_zz"):
        audit_native(f, {}, {}, q, y, config=c)


def test_legacy():
    from pinneapple_physics.pde_environment.presets import get_preset

    s = get_preset("plane_stress_2d")
    assert s.fields == ("ux", "uy")
    assert s.pde.kind == "linear_elasticity_plane_stress"
    assert s.conditions[1].traction_map == {"ty": "uy"}
