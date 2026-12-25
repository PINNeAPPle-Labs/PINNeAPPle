import numpy as np
import pytest

from examples.industrial_lpm.civil_water_pipe_elastic_ring import (
    audit_native,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_water_pipe_elastic_ring import (
    WaterRingConfig,
    audit,
    solve,
)


def test_scope():
    with pytest.raises(ValueError, match="civilian water-service"):
        WaterRingConfig(pressure_pa=400000)


def test_native():
    c = WaterRingConfig()
    d = audit(c, solve(c))
    assert d["displacement_relative_l2"] < 0.03
    assert d["stress_relative_l2"] < 0.08
    for k in (
        "weak_balance_relative",
        "reaction_relative",
        "net_force_relative",
        "energy_identity_relative",
        "assembly_energy_relative",
    ):
        assert d[k] < 1e-9


def test_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "one")
    p = tmp_path / "one" / "native_fields.npz"
    audit_native(p, {}, {}, q, y)
    with np.load(p) as a:
        r = dict(a)
    r["stress_pa"][0, 0, 0] += 1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="archive mismatch"):
        audit_native(p, {}, {}, q, y)


def test_convergence(tmp_path):
    r = run_convergence(tmp_path / "study")
    assert r["cases"]["mesh_16"]["native_screen"] == "PASS"
    assert r["observed_orders"]["stress_relative_l2"][-1] > 0
    assert (
        r["cases"]["lower_service_pressure"]["mean_inner_radial_displacement_m"]
        < r["cases"]["mesh_4"]["mean_inner_radial_displacement_m"]
    )
