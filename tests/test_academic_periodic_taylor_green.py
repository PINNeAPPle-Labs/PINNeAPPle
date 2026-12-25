import numpy as np
import pytest

from examples.industrial_lpm.academic_periodic_taylor_green import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.academic_periodic_taylor_green import (
    VortexConfig,
    audit,
    jacobian,
    poisson,
    solve,
)


def test_conservation_and_solver():
    c = VortexConfig()
    native_check(audit(c, solve(c)))
    # Separate nonparallel-mode conservative bracket exercise.
    rng = np.random.default_rng(4)
    w = rng.normal(size=(32, 32))
    w -= w.mean()
    psi = poisson(-w, 1.0)
    j = jacobian(psi, w, 1.0)
    assert abs(j.sum()) < 1e-10
    assert abs(np.sum(j * w)) < 1e-10
    assert abs(np.sum(j * psi)) < 1e-10


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert d["resolutions"]["grid_8"]["native_screen"] == "REJECT"
    assert d["resolutions"]["grid_64"]["native_screen"] == "PASS"
    assert d["velocity_mesh_order"][-1] > 1.8
    assert d["pressure_mesh_order"][-1] > 1.8
    assert d["time_order"][-1] > 3.8


def test_tamper(tmp_path):
    c = VortexConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["pressure"][0, 0] += 0.2
    d["target"][0, 2] += 0.2
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError, match="pressure"):
        audit_native(f, {}, {}, q, d["target"], config=c)


def test_legacy_and_invalid():
    from pinneapple_physics.pde_environment.presets import get_preset

    s = get_preset("ns_incompressible_2d")
    assert s.fields == ("u", "v", "p")
    assert {b.name for b in s.conditions} == {"walls", "inlet", "outlet_dp_dn"}
    with pytest.raises(ValueError):
        VortexConfig(n=128, steps=2)
