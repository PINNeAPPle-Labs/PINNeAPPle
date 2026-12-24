"""OPM bridge tests; byte fixtures are synthetic, actual runtime opt-in."""
import os
import struct

import numpy as np
import pytest

from pinneapple_simulation.oilfield import OpmWaterflood, run_opm_waterflood, waterflood_deck
from pinneapple_simulation.oilfield.opm import read_waterflood_restart


def _record(payload):
    size = struct.pack(">i", len(payload))
    return size + payload + size


def _keyword(key, kind, values):
    dtype = {"INTE": ">i4", "REAL": ">f4", "DOUB": ">f8"}[kind]
    data = np.asarray(values, dtype=dtype)
    out = _record(key.ljust(8).encode() + struct.pack(">i", data.size) + kind.encode())
    for part in np.array_split(data, 2) if data.size > 1 else (data,):
        out += _record(part.tobytes())
    return out


def _restart(config, path, *, phases=3, unit=1, active=None, days=None, bad_saturation=False):
    n = np.prod(config.shape)
    header = np.zeros(100, dtype=int)
    header[2] = unit
    header[8:11] = config.shape
    header[11] = n if active is None else active
    header[14] = phases
    contents = b""
    for step, time in enumerate(config.report_days if days is None else days):
        contents += _keyword("SEQNUM", "INTE", [step + 1])
        contents += _keyword("INTEHEAD", "INTE", header)
        contents += _keyword("DOUBHEAD", "DOUB", [time])
        contents += _keyword("PRESSURE", "REAL", 200 + np.arange(n) + step)
        contents += _keyword("SWAT", "REAL", np.full(n, 1.1 if bad_saturation else .25))
    path.write_bytes(contents)
    return path


def test_deck_explicit_two_phase_metric_and_report_intervals():
    cfg = OpmWaterflood(nx=4, ny=2, nz=3, report_days=(2., 5., 9.))
    deck = waterflood_deck(cfg)
    assert "DIMENS\n 4 2 3 /" in deck
    assert "METRIC" in deck and "OIL\nWATER" in deck
    assert "TSTEP\n 2 3 4 /" in deck
    assert "PORO\n 24*0.2 /" in deck and "INCLUDE" not in deck


@pytest.mark.parametrize("kwargs", [
    {"nx": 1}, {"ny": True}, {"porosity": -1}, {"initial_water": 1.},
    {"report_days": (1., 1.)}, {"injection_m3_day": float("nan")},
    {"producer_bhp_bar": 210.},
])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        OpmWaterflood(**kwargs)


def test_restart_shape_si_units_and_eclipse_order(tmp_path):
    cfg = OpmWaterflood(nx=3, ny=2, nz=2)
    data = read_waterflood_restart(_restart(cfg, tmp_path / "test.UNRST"), cfg)
    assert data.pressure_pa.shape == (3, 3, 2, 2)
    np.testing.assert_allclose(data.time_s, np.array(cfg.report_days) * 86400)
    np.testing.assert_allclose(data.x_m, [10., 30., 50.])
    np.testing.assert_allclose(data.depth_m, [1002.5, 1007.5])
    assert data.pressure_pa[0, 2, 1, 1] == 211e5
    np.testing.assert_allclose(data.water_saturation + data.oil_saturation, 1.)


@pytest.mark.parametrize("kwargs", [
    {"phases": 7}, {"unit": 2}, {"active": 1}, {"days": (1., 3.)},
    {"days": (1., 7., 3.)}, {"bad_saturation": True},
])
def test_restart_refuses_incompatible_or_incomplete_output(tmp_path, kwargs):
    cfg = OpmWaterflood()
    path = _restart(cfg, tmp_path / "test.UNRST", **kwargs)
    with pytest.raises(ValueError):
        read_waterflood_restart(path, cfg)


def test_truncated_restart_rejected(tmp_path):
    cfg = OpmWaterflood()
    path = _restart(cfg, tmp_path / "test.UNRST")
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match="truncated"):
        read_waterflood_restart(path, cfg)


def test_missing_executable_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError, match="OPM Flow executable not found"):
        run_opm_waterflood(OpmWaterflood(), tmp_path, executable="/not/an/opm/flow")


@pytest.mark.skipif(not os.environ.get("OPM_FLOW_TEST_EXECUTABLE"),
                    reason="set OPM_FLOW_TEST_EXECUTABLE to run actual external solver")
def test_actual_opm_waterflood(tmp_path):
    cfg = OpmWaterflood()
    result = run_opm_waterflood(cfg, tmp_path, executable=os.environ["OPM_FLOW_TEST_EXECUTABLE"])
    assert result.pressure_pa.shape[1:] == cfg.shape
    assert result.time_s[-1] == pytest.approx(cfg.report_days[-1] * 86400.)
    assert np.isfinite(result.pressure_pa).all()
    np.testing.assert_allclose(result.water_saturation + result.oil_saturation, 1.)
    assert result.water_saturation[-1].max() > cfg.initial_water
    assert len(result.provenance["deck_sha256"]) == 64


def test_legacy_restart_accepts_whole_second_floor_but_not_drift(tmp_path):
    cfg = OpmWaterflood(report_days=(7/3, 14/3, 7.))
    actual = np.array([201599., 403199., 604799.])
    data = read_waterflood_restart(_restart(cfg, tmp_path / "floor.UNRST", days=actual / 86400.), cfg)
    np.testing.assert_allclose(data.time_s, actual, rtol=0., atol=1e-8)
    with pytest.raises(ValueError, match="quantization bound"):
        read_waterflood_restart(_restart(cfg, tmp_path / "drift.UNRST",
                                         days=(actual - 1.) / 86400.), cfg)
