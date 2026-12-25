from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.footbridge_frame import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.footbridge_frame import (
    FootbridgeConfig,
    audit,
    beam_limit,
    solve,
)


def test_native_static_modal_and_supports():
    c = FootbridgeConfig()
    r = solve(c)
    d = audit(c, r)
    assert d["force_relative"] < 1e-8
    assert d["moment_relative"] < 1e-8
    assert d["energy_relative"] < 1e-8
    assert d["modal_residual_relative"] < 1e-6
    assert d["mass_orthogonality_error"] < 1e-7
    assert d["max_downward_deflection_m"] > 0
    assert d["first_vertical_frequency_hz"] > 0
    assert d["vertical_participation"] > 0.6
    n = c.bays * c.elements_per_bay
    assert np.all(r["displacement"][[0, n, n + 1, 2 * n + 1], 2] == 0)
    assert r["eigenvalue_rad2_s2"].size == 8


def test_independent_beam_and_refinement():
    a, b, c = [beam_limit(n) for n in (4, 8, 16)]
    assert (
        max(
            a["deflection_relative_error"],
            b["deflection_relative_error"],
            c["deflection_relative_error"],
        )
        < 1e-8
    )
    assert (
        c["frequency_relative_error"]
        < b["frequency_relative_error"]
        < a["frequency_relative_error"]
    )
    assert c["frequency_relative_error"] < 1e-5
    cc = FootbridgeConfig(elements_per_bay=1)
    d = audit(cc, solve(cc))
    dd = replace(cc, elements_per_bay=2)
    f = audit(dd, solve(dd))
    assert f["nodes"] > d["nodes"]
    assert (
        abs(f["first_vertical_frequency_hz"] - d["first_vertical_frequency_hz"])
        / f["first_vertical_frequency_hz"]
        < 0.05
    )


def test_archive_and_tamper(tmp_path):
    c = FootbridgeConfig(elements_per_bay=1)
    _, _, q, y = simulate_native({}, {}, tmp_path / "native", config=c)
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, {}, {}, q, y, config=c)["force_relative"] < 1e-8
    with np.load(path, allow_pickle=False) as f:
        r = {k: f[k].copy() for k in f.files}
    r["reaction"][0, 2] += 10.0
    np.savez_compressed(path, **r)
    with pytest.raises(ValueError):
        audit_native(path, {}, {}, q, y, config=c)
    with pytest.raises(ValueError):
        solve(replace(c, girder_web_thickness_m=0.5))


def test_linear_service_load():
    c = FootbridgeConfig(elements_per_bay=1, pedestrian_pressure_pa=1000.0)
    r = solve(c)
    cc = replace(c, pedestrian_pressure_pa=2000.0)
    rr = solve(cc)
    d = audit(c, r)
    dd = audit(cc, rr)
    assert dd["max_downward_deflection_m"] > d["max_downward_deflection_m"]
    assert dd["vertical_load_n"] - d["vertical_load_n"] == pytest.approx(
        c.span_m * c.deck_width_m * 1000.0
    )
    assert dd["first_vertical_frequency_hz"] == pytest.approx(
        d["first_vertical_frequency_hz"], rel=1e-8
    )
