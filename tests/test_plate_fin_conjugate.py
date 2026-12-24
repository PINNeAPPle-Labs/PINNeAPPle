from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.plate_fin_conjugate import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.plate_fin_conjugate import (
    PlateFinConfig,
    audit,
    duct_velocity,
    fin_limit,
    rectangular_reference,
    solve,
)


def test_conjugate_heat_and_momentum():
    c = PlateFinConfig(nx=8, ny=4, nz_gap=2, ny_base=1)
    r = solve(c)
    d = audit(c, r)
    assert d["thermal_global_relative"] < 1e-8
    assert d["thermal_local_relative"] < 1e-8
    assert d["momentum_relative"] < 1e-8
    assert d["flow_relative"] < 1e-8
    assert d["air_convective_heat_w"] > 0
    assert d["source_peak_k"] > c.air_inlet_k
    assert np.all(r["velocity_m_s"][r["solid"]] == 0.0)
    assert np.ptp(r["temperature_k"]) > 0


def test_independent_duct_and_fin_limits():
    g = rectangular_reference(0.005, 0.025, 2.0)
    errs = []
    fin = []
    for m in (1, 2, 4, 8):
        _, grad = duct_velocity(0.005, 0.025, 4 * m, 2 * m, 2.0)
        errs.append(abs(grad - g) / g)
        fin.append(fin_limit(0.025, 0.0015, 205.0, 25.0, 350.0, 303.0, 8 * m))
    assert errs[3] < errs[2] < errs[1] < errs[0]
    assert errs[-1] < 0.02
    assert fin[3] < fin[2] < fin[1] < fin[0]
    assert fin[-1] < 1e-4


def test_heat_source_tim_and_archive_tamper(tmp_path):
    c = PlateFinConfig(nx=8, ny=4, nz_gap=2, ny_base=1)
    _, _, q, y = simulate_native({}, {}, tmp_path / "native", config=c)
    path = tmp_path / "native" / "native_fields.npz"
    a = audit_native(path, {}, {}, q, y, config=c)
    cc = replace(c, tim_m2k_w=c.tim_m2k_w * 2)
    b = audit(cc, solve(cc))
    assert b["source_peak_k"] - a["source_peak_k"] == pytest.approx(
        c.power_w / c.heater_m**2 * c.tim_m2k_w
    )
    with np.load(path, allow_pickle=False) as f:
        r = {k: f[k].copy() for k in f.files}
    r["temperature_k"][1, 2, 1] += 3.0
    np.savez_compressed(path, **r)
    with pytest.raises(ValueError):
        audit_native(path, {}, {}, q, y, config=c)
    with pytest.raises(ValueError):
        solve(replace(c, mean_velocity_m_s=50.0))


def test_spatial_sensitivity():
    c = PlateFinConfig(nx=6, ny=4, nz_gap=2, ny_base=1)
    a = audit(c, solve(c))
    cc = replace(c, nx=12, ny=8, nz_gap=4, ny_base=2, nz_fin=2)
    b = audit(cc, solve(cc))
    assert b["cells"] == a["cells"] * 8
    assert b["analytic_pressure_relative_error"] < a["analytic_pressure_relative_error"]
    assert (
        abs(b["air_convective_heat_w"] - a["air_convective_heat_w"]) / b["air_convective_heat_w"]
        < 0.1
    )
