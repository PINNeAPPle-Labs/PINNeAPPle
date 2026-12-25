from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_phasefield_tensile_coupon import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_phasefield_tensile_coupon import (
    PhaseCouponConfig,
    audit,
    solve,
)


def test_homogeneous_and_zero():
    c = PhaseCouponConfig(nu=0)
    d = audit(c, solve(c))
    native_check(d)
    assert d["homogeneous_damage_abs_error"] < 1e-9
    assert d["homogeneous_displacement_abs_error"] < 1e-11
    zero = replace(c, strain=0)
    assert np.all(solve(zero)["damage_history"] == 0)
    native_check(audit(zero, solve(zero)))


def test_mesh_load_sensitivity(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert all(v["native_screen"] == "PASS" for v in d["resolutions"].values())
    assert all(v["passed"] for v in d["sensitivity"].values())


def test_tamper_and_bounds(tmp_path):
    c = PhaseCouponConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["driving_history"][3, 1] += 10000
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError, match="history"):
        audit_native(f, {}, {}, q, y, config=c)
    with pytest.raises(ValueError):
        PhaseCouponConfig(strain=0.01)


def test_original_preset():
    from pinneapple_physics.pde_environment.presets import get_preset

    s = get_preset("material_fracture_2d")
    assert s.fields == ("ux", "uy", "phi")
    assert s.pde.kind == "phase_field_fracture_2d"
    assert s.conditions[0].selector == {"tag": "bottom"}
