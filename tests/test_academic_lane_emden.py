"""Independent Lane–Emden mathematical reference tests."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.academic_lane_emden import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_physics.pde_environment.presets.astrophysics import lane_emden_exact_theta
from pinneapple_simulation.numerical_solvers.academic_lane_emden import (
    LaneEmdenConfig,
    audit,
    exact,
    solve,
)


@pytest.mark.parametrize("n", [0.0, 1.0, 5.0])
def test_analytic_legacy_and_regular_center(n):
    c = LaneEmdenConfig(n=n)
    r = solve(c)
    assert np.array_equal(r["field"][0], [1, 0, 0])
    assert np.allclose(
        exact(n, r["query"])[:, 0], lane_emden_exact_theta(r["query"], n), rtol=1e-13
    )
    d = audit(c, r)
    assert d["closed_form_relative_l2"] < 1e-6
    assert d["independent_mass_relative"] < 1e-5
    assert d["max_theta_increase"] == 0


@pytest.mark.parametrize("n,root", [(0.0, np.sqrt(6)), (1.0, np.pi)])
def test_root_closed_form(n, root):
    c = LaneEmdenConfig(radius=4, n=n, panels=512)
    r = solve(c)
    assert r["first_zero"]
    assert abs(r["nodes"][-1] - root) < 1e-7
    assert r["field"][-1, 0] == 0
    assert np.all(r["query"] <= r["nodes"][-1])
    assert not solve(replace(c, radius=2))["first_zero"]


def test_convergence_and_no_root(tmp_path):
    r = run_convergence(tmp_path / "study")
    assert r["resolutions"]["event_5"]["first_zero_detected"] is False
    assert r["resolutions"]["event_3"]["first_zero_detected"] is True
    assert r["resolutions"]["event_n1_short"]["first_zero_detected"] is False
    assert (
        abs(r["resolutions"]["event_n1_long"]["end"] - r["resolutions"]["event_n1_longer"]["end"])
        < 1e-12
    )
    assert (
        r["resolutions"]["panels_128"]["adaptive_relative_l2"]
        < r["resolutions"]["panels_32"]["adaptive_relative_l2"]
    )


def test_tamper_and_learned_integral(tmp_path):
    c = LaneEmdenConfig(n=1.5)
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)["adaptive_relative_l2"]
        < 1e-6
    )
    assert max(predicted_ledger(c, q, y).values()) < 1e-5
    bad = y.copy()
    bad[:, 2] += 0.1
    assert predicted_ledger(c, q, bad)["mass_derivative_identity_relative"] > 0.01
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["node_derivative"][12, 0] += 0.1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="derivative mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
