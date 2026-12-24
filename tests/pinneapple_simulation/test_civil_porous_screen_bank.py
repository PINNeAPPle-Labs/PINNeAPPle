"""Stationary civilian porous pressure, exact limit and archive audit."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_porous_screen_bank import (
    audit_native,
    predicted_ledger,
    simulate_native,
    surfaces,
    target_fields,
)
from pinneapple_simulation.numerical_solvers.civil_porous_screen_bank import (
    PorousScreenConfig,
    audit,
    series_limit,
    solve,
)


@pytest.fixture(scope="module")
def native():
    c = PorousScreenConfig()
    return c, solve(c)


def test_segmented_native(native):
    c, r = native
    assert r["pressure_gauge_pa"].shape == (c.nx, c.ny)
    assert np.max(abs(r["v_m_s"])) > 0
    assert set(np.unique(r["permeability_m2"])) == {
        c.bulk_permeability_m2,
        c.screen_permeability_m2,
    }
    d = audit(c, r)
    for key in (
        "local_continuity_relative",
        "global_continuity_relative",
        "darcy_face_relative",
        "sealed_boundary_relative",
        "work_relative",
        "pressure_bound_violation_pa",
        "cell_velocity_replay_m_s",
    ):
        assert d[key] < 1e-8, key
    assert d["pore_re_proxy"] < 0.1
    assert d["inlet_volume_m3_s"] > 0


@pytest.mark.parametrize("layout", ["uniform", "layered"])
def test_exact_series_limit(layout):
    c = replace(PorousScreenConfig(), layout=layout)
    for k in (1, 2, 4):
        cc = replace(c, nx=12 * k, ny=6 * k)
        r = solve(cc)
        d = audit(cc, r)
        assert d["series_limit_relative"] < 1e-10
        assert np.max(abs(r["v_m_s"])) < 1e-12
        assert np.isclose(d["dissipation_w"], series_limit(cc) * cc.inlet_gauge_pa, rtol=1e-10)
        # Independent cell-centre pressure profile from exact resistance integral.
        resistance = np.cumsum(1 / r["permeability_m2"][:, 0]) - 0.5 / r["permeability_m2"][:, 0]
        exact = cc.inlet_gauge_pa * (1 - resistance / np.sum(1 / r["permeability_m2"][:, 0]))
        assert np.allclose(r["pressure_gauge_pa"], exact[:, None], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "change",
    [
        {"nx": 19},
        {"inlet_gauge_pa": 500},
        {"screen_permeability_m2": 2e-9},
        {"viscosity_pa_s": 0},
        {"layout": "rotating"},
    ],
)
def test_invalid_scope(change):
    with pytest.raises(ValueError):
        solve(replace(PorousScreenConfig(), **change))


def test_tamper_face(native):
    c, r = native
    altered = {k: v.copy() for k, v in r.items()}
    altered["qx_m3_s"][2, 2] += 0.0001
    d = audit(c, altered)
    assert d["local_continuity_relative"] > 0.1
    assert d["darcy_face_relative"] > 0.1
    assert d["work_relative"] > 0.1


def test_learned_replay(native):
    c, r = native
    _, y = target_fields(c, r)
    d = predicted_ledger(c, y)
    assert max(d.values()) < 1e-8
    y[10, 0] += 5.0
    d = predicted_ledger(c, y)
    assert d["local_continuity_relative"] > 0.1
    assert d["velocity_consistency_relative"] > 0.1


def test_exact_surface_extrusion(native):
    c, _ = native
    p, n, g, v, t = surfaces(c)
    assert set(g) == {0, 1, 2}
    assert np.all(v >= 0)
    assert np.all(v <= np.array([c.length_m, c.height_m, c.depth_m]) + 1e-12)
    normal = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    assert np.all(np.einsum("ij,ij->i", normal, np.repeat(n, 2, axis=0)) > 0)
    assert np.allclose(np.linalg.norm(n, axis=1), 1)


def test_archive_tamper(tmp_path, native):
    c, _ = native
    folder = tmp_path / "case"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["work_relative"] < 1e-8
    y[0, 0] += 0.5
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
