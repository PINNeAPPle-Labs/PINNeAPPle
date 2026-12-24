from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.water_district_eps import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.water_district_eps import (
    WaterDistrictConfig,
    audit,
    independent_snapshot,
    series_limit,
    solve,
)


def test_actual_district_events_storage_and_mixed_reference():
    c = WaterDistrictConfig(steps=24)
    r = solve(c)
    d = audit(c, r)
    assert d["max_node_mass_residual_m3_s"] < 1e-8
    assert d["max_energy_residual_w"] < 1e-4
    assert d["volume_residual_m3"] < 1e-3
    t = r["time_s"] - c.duration_s / c.steps / 2
    outage = (t >= c.outage_start_s) & (t < c.outage_end_s)
    pump = r["kind"] == 1
    assert np.all(r["flow_m3_s"][outage][:, pump] == 0.0)
    assert np.any(r["flow_m3_s"][~outage][:, pump] > 0.0)
    assert np.ptp(r["head_m"][:, 14]) > 0
    assert np.all(r["delivered_m3_s"] <= r["requested_m3_s"])
    for i in (0, 10, 23):
        diag = independent_snapshot(c, r, i)
        assert diag["max_head_difference_m"] < 1e-5
        assert diag["max_flow_difference_m3_s"] < 1e-7


def test_serial_and_graph_invariance():
    q, h = series_limit(50.0, 40.0, [1000.0, 2000.0, 3000.0])
    assert q == pytest.approx(np.sqrt(10 / 6000))
    assert h[-1] == pytest.approx(40.0)
    c = WaterDistrictConfig(steps=8)
    r = solve(c)
    cc = replace(c, subdivisions=2)
    rr = solve(cc)
    assert len(rr["nodes_m"]) > len(r["nodes_m"])
    assert np.allclose(rr["head_m"][:, :15], r["head_m"], atol=1e-5, rtol=0)


def test_archive_tamper(tmp_path):
    c = WaterDistrictConfig(steps=16)
    _, _, q, y = simulate_native({}, {}, tmp_path / "native", config=c)
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, {}, {}, q, y, config=c)["volume_residual_m3"] < 1e-3
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k].copy() for k in a.files}
    r["flow_m3_s"][2, 3] += 0.001
    np.savez_compressed(path, **r)
    with pytest.raises(ValueError):
        audit_native(path, {}, {}, q, y, config=c)
    with pytest.raises(ValueError):
        solve(replace(c, lateral_diameter_m=0.0))


def test_time_sensitivity():
    c = WaterDistrictConfig(steps=24)
    d = audit(c, solve(c))
    cc = replace(c, steps=48)
    dd = audit(cc, solve(cc))
    assert (
        abs(d["delivered_volume_m3"] - dd["delivered_volume_m3"]) / dd["delivered_volume_m3"] < 0.03
    )
