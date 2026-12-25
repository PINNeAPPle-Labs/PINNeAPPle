"""Independent low-current static classroom scalar benchmarks."""

import numpy as np
import pytest

from examples.industrial_lpm.classroom_static_wire import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.classroom_static_wire import (
    MU0,
    StaticWireConfig,
    audit,
    exact,
    solve,
)


def test_static_analytic_ampere_and_gauge():
    c = StaticWireConfig()
    radii = np.array([0.0, c.ratio / 2, c.ratio, 1.0])
    u, g = exact(c, np.column_stack((radii, np.zeros(4))))
    assert u[-1] == 0
    assert np.isfinite(u[0]) and g[0, 0] == 0
    assert np.allclose(-2 * np.pi * radii * g[:, 0], np.minimum((radii / c.ratio) ** 2, 1))
    # Independent physical unit conversion at prescribed low current.
    assert np.isclose(
        -g[-1, 0] * MU0 * c.current_a / c.reference_radius_m,
        MU0 * c.current_a / (2 * np.pi * c.reference_radius_m),
    )


def test_native_discrete_balance():
    c = StaticWireConfig()
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "weak_relative",
                "gauge_max",
                "global_ampere_reaction_relative",
                "energy_relative",
            )
        )
        < 1e-9
    )
    assert (
        abs(
            d["mesh_current_a"] / c.current_a
            - c.angular * np.sin(2 * np.pi / c.angular) / (2 * np.pi)
        )
        < 1e-12
    )
    assert d["continuous_l2"] < 0.05
    assert d["continuous_h1"] < 0.15


def test_mesh_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")["resolutions"]
    for key in (
        "continuous_l2",
        "continuous_h1",
        "polygon_current_relative",
        "core_circulation_relative",
        "outer_circulation_relative",
    ):
        assert d["fine"][key] < d["medium"][key] < d["coarse"][key]
    assert d["fine"]["native_screen"] == "PASS"


def test_archive_and_unmodified_prediction(tmp_path):
    c = StaticWireConfig()
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["weak_relative"] < 1e-9
    assert max(predicted_ledger(c, y).values()) < 1e-9
    assert predicted_ledger(c, np.full_like(y, 1e-7))["gauge_relative"] > 0
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["gradient_normalized"][0, 0] += 1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="gradient"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)


def test_scope():
    with pytest.raises(ValueError):
        StaticWireConfig(current_a=0.6)
    with pytest.raises(ValueError):
        StaticWireConfig(radius_m=0.02)
