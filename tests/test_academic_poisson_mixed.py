"""Independent mathematical mixed Poisson references and explicit legacy sign conversion."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.academic_poisson_mixed import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_analysis.validation.pinn import poisson_2d as validation_poisson
from pinneapple_data.datasets.physics import _load_poisson_2d
from pinneapple_simulation.numerical_solvers.academic_poisson_mixed import (
    PoissonConfig,
    audit,
    exact,
    solve,
    source_laplacian,
    source_negative_laplacian,
)
from pinneapple_tools.benchmark_suite.crossframework.problems import get_problem


def test_sign_convention_existing_alias_controls():
    c = PoissonConfig(
        Lx=1, Ly=1, amplitude=1, harmonic=0, curvature=0, offset=0, contrast=0, mode="dirichlet"
    )
    d = _load_poisson_2d(16)
    x, y = np.meshgrid(d["x"], d["y"], indexing="ij")
    assert np.allclose(exact(c, x, y), d["u"], rtol=1e-13, atol=1e-14)
    assert np.allclose(source_negative_laplacian(c, x, y), d["f"], rtol=1e-13, atol=1e-14)
    X = np.column_stack((x.ravel(), y.ravel()))
    assert np.allclose(
        source_laplacian(c, *X.T), get_problem("poisson").source(X), rtol=1e-13, atol=1e-14
    )
    assert np.allclose(
        source_negative_laplacian(c, *X.T),
        validation_poisson(1, 1).forcing(X).ravel(),
        rtol=1e-13,
        atol=1e-14,
    )
    assert audit(c, solve(c))["analytic_relative_l2"] < 0.005


def test_mixed_source_flux_and_energy():
    c = PoissonConfig()
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in ("local_flux_relative", "global_flux_relative", "energy_identity_relative")
        )
        < 1e-10
    )
    assert d["source_total"] == pytest.approx(-2 * c.curvature * c.Lx / c.Ly, rel=1e-10)
    assert d["boundary_net_flux"] == pytest.approx(d["source_total"], rel=1e-10)
    assert np.all(r["flux_y"][:, 0] == 0)
    assert np.allclose(r["flux_y"][:, -1], -2 * c.curvature / c.Ly * c.Lx / c.n)
    assert d["analytic_relative_l2"] < 0.005
    rev = audit(replace(c, curvature=-c.curvature), solve(replace(c, curvature=-c.curvature)))
    assert rev["source_total"] > 0


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    for k in ("mixed", "dirichlet"):
        assert 1.8 < d["observed_orders"][k][-1] < 2.2
        assert d["resolutions"][f"{k}_64"]["native_screen"] == "PASS"
    # Equal sine modes cancel the native discrete eigenvalue against the
    # exact cell source integral; their quadrature convergence is not generic FV order.
    assert d["resolutions"]["legacy_32"]["analytic_relative_l2"] < 1e-9


def test_archive_and_predicted_balance(tmp_path):
    c = PoissonConfig()
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)[
            "energy_identity_relative"
        ]
        < 1e-10
    )
    assert predicted_ledger(c, q, y)["local_flux_relative"] < 1e-10
    bad = y.copy()
    bad[10, 0] += 0.3
    assert predicted_ledger(c, q, bad)["local_flux_relative"] > 0.01
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["flux_x"][2, 2] += 0.1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="flux mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
