"""Stationary thermal processing conservative native references."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_furnace_thermal_load import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_furnace_thermal_load import (
    FurnaceThermalConfig,
    audit,
    solve,
)


def test_normal_balance_and_control():
    c = FurnaceThermalConfig(steps=60)
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "volume_flux_max",
                "energy_relative",
                "local_relative",
                "stock_energy_relative",
            )
        )
        < 1e-7
    )
    assert d["heat_input_j"] == c.heat_power_w * 2 * c.duration_s / 3
    assert d["peak_gas_mean_k"] > 650
    assert d["stock_exchange_j"] > 0
    assert d["peak_stock_mean_k"] >= 650
    assert d["final_gas_mean_k"] < d["peak_gas_mean_k"]
    assert d["max_temperature_k"] < 1500


def test_insulated_energy_independent():
    c = FurnaceThermalConfig(control="insulated", heat_power_w=1000.0, steps=60)
    d = audit(c, solve(c))
    assert d["net_wall_j"] == 0
    assert np.isclose(d["stored_final_j"], c.heat_power_w * 2 * c.duration_s / 3, rtol=1e-9)


def test_uniform_diffusion_limit():
    c = FurnaceThermalConfig(
        control="diffusion", heat_power_w=0, nx=12, stock_ny=3, gas_ny=6, steps=60
    )
    a = audit(c, solve(c))
    bconf = replace(c, nx=24, stock_ny=6, gas_ny=12, steps=240)
    b = audit(bconf, solve(bconf))
    assert b["analytic_l2"] < a["analytic_l2"] / 3
    assert b["energy_relative"] < 1e-7


def test_archive_and_prediction(tmp_path):
    c = FurnaceThermalConfig(steps=60)
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["energy_relative"] < 1e-7
    assert max(predicted_ledger(y).values()) == 0
    assert predicted_ledger(np.array([[1.0, 2.0]]))["final_above_peak_k"] == 1
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["wall_w"][0] += 1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="wall_w"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)


def test_predeclared_heat_domain():
    with pytest.raises(ValueError):
        FurnaceThermalConfig(heat_power_w=60000.0)
