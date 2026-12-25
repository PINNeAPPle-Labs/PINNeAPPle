from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.academic_harmonic_rectangle import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.academic_harmonic_rectangle import (
    LaplaceConfig,
    audit,
    solve,
)


def test_zero_and_affine():
    zero = LaplaceConfig(length=1, height=1, amplitude=0, contrast=0, offset=0)
    assert np.array_equal(solve(zero)["scalar"], np.zeros((25, 25)))
    native_check(audit(zero, solve(zero)))
    c = LaplaceConfig(amplitude=0)
    d = audit(c, solve(c))
    assert d["analytic_max_error"] < 1e-13
    native_check(d)


def test_convergence(tmp_path):
    r = run_convergence(tmp_path / "study")
    assert r["resolutions"]["grid_4"]["native_screen"] == "REJECT"
    assert r["resolutions"]["grid_64"]["native_screen"] == "PASS"
    assert r["observed_orders"][-1] > 1.9
    assert r["resolutions"]["grid_64"]["analytic_relative_l2"] < 0.001


def test_archive_tamper(tmp_path):
    c = LaplaceConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["scalar"][3, 3] += 0.1
    d["target"][3 * (c.nx + 1) + 3, 0] += 0.1
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError):
        audit_native(f, {}, {}, q, d["target"], config=c)


def test_invalid_and_legacy():
    with pytest.raises(ValueError):
        LaplaceConfig(length=0)
    from pinneapple_physics.pde_environment.presets import get_preset

    spec = get_preset("laplace_2d")
    assert spec.domain_bounds == {"x": (0.0, 1.0), "y": (0.0, 1.0)}
    assert spec.pde.kind == "laplace"
    assert np.all(spec.conditions[0].value_fn(np.ones((2, 2)), {}) == 0)
    c = LaplaceConfig()
    assert (
        audit(replace(c, nx=32, ny=32), solve(replace(c, nx=32, ny=32)))["analytic_relative_l2"]
        < audit(c, solve(c))["analytic_relative_l2"]
    )
