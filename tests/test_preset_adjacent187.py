"""Independent cross-protocol sample and FD regression."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "kovasznay_contract",
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "preset_adjacent187"
    / "kovasznay_contract.py",
)
_contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_contract)


@pytest.mark.parametrize("re", [20, 40, 80])
def test_cross_protocol(re):
    row = _contract.audit(re)
    for name in (
        "dataset_error",
        "arena_error",
        "validation_exact_error",
        "velocity_boundary_error",
    ):
        assert row[name] < 1e-12
    for name in ("dataset_pde_mse", "dataset_bc_mse", "arena_pde_mse", "arena_bc_mse"):
        assert row[name] < 1e-20
    levels = row["fd_levels"]
    for i in (0, 1):
        assert levels[i + 1]["fd_rms"] < 0.35 * levels[i]["fd_rms"]
    assert max(v["net_flux"] for v in levels) < 1e-12
    assert all(c["status"] != "fail" for c in row["vp_checks"])


def test_pressure_gauge_contract():
    import numpy as np

    from pinneapple_analysis.validation.pinn import kovasznay

    p = kovasznay()
    _, targets = p.boundary(128, np.random.default_rng(187))
    assert np.isfinite(targets[:, :2]).all()
    assert np.isnan(targets[:, 2]).all()
    assert tuple(p.gauge) == (2,)
