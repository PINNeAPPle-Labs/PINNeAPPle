from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_biaxial_stress_invariant import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_biaxial_stress_invariant import (
    BiaxialConfig,
    audit,
    invariant_eigen,
    solve,
    vm,
)


def test_limits():
    c = BiaxialConfig(radius_m=0)
    native_check(audit(c, solve(c)))
    for s, expected in [
        (np.array([2.0, 2.0, 0.0]), 2.0),
        (np.array([0.0, 0.0, 2.0]), 2 * np.sqrt(3)),
        (np.array([2.0, 0.0, 0.0]), 2.0),
    ]:
        assert np.isclose(vm(s), expected)
        assert np.isclose(invariant_eigen(s), expected)
    assert np.all(solve(replace(c, sx=0, sy=0, tau=0))["displacement"] == 0)


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert all(v["native_screen"] == "PASS" for v in d["resolutions"].values())
    assert all(v["passed"] for v in d["sensitivity"].values())


def test_archive(tmp_path):
    c = BiaxialConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    assert (f.parent / "coupon.scad").is_file()
    assert (f.parent / "native_midplane.obj").is_file()
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["gauss_vm"][0, 0] += 1000
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError, match="gauss_vm"):
        audit_native(f, {}, {}, q, y, config=c)


def test_legacy():
    from pinneapple_physics.pde_environment.presets import get_preset

    s = get_preset("von_mises_2d")
    assert s.fields == ("ux", "uy", "vm")
    assert s.pde.fields == ("ux", "uy")
    assert s.pde.meta["derived_fields"] == {"vm": "von_mises_stress"}
