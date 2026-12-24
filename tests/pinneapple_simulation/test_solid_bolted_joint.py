from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.solid_bolted_joint import (
    audit,
    audit_native,
    query_ids,
    simulate_native,
)
from pinneapple_simulation.external_solvers.calculix.contact.solid_bolted_joint import (
    SolidBoltConfig,
    deck_for,
    exterior,
    geometry,
    parse_section_history,
)
from pinneapple_simulation.external_solvers.calculix.runner import ccx_executable


def test_solid_geometry_and_cut():
    c = SolidBoltConfig()
    x, e, mat, s, sets, weights = geometry(c)
    assert set(mat) == {0, 1, 2}
    assert e.shape[1] == 6
    assert e.min() == 1 and e.max() == len(x)
    assert all(
        np.linalg.norm(x[e[mat == i] - 1][:, :, :2], axis=-1).min() >= c.hole_radius_m - 1e-12
        for i in (0, 1)
    )
    assert len(s["CUT"]) > 1
    assert np.isclose(
        sum(weights["CUT"].values()),
        c.theta_cells * c.shank_radius_m**2 * np.sin(2 * np.pi / c.theta_cells) / 2,
    )
    p, n, tri = exterior(x, e)
    assert len(p) == len(n) and np.allclose(np.linalg.norm(n, axis=1), 1.0)
    up, lo = query_ids(c)
    assert np.array_equal(x[up - 1], x[lo - 1])
    d, _ = deck_for(c)
    assert "*PRE-TENSION SECTION,SURFACE=CUT" in d
    assert d.count("TYPE=SURFACE TO SURFACE") == 3
    assert "TYPE=B31" not in d


def test_area_converges():
    errs = []
    for n in (12, 24, 48):
        c = replace(SolidBoltConfig(), theta_cells=n)
        area = sum(geometry(c)[-1]["CUT"].values())
        errs.append(abs(area / (np.pi * c.shank_radius_m**2) - 1.0))
    assert errs[2] < errs[1] < errs[0]


def test_missing_native_statistics():
    with pytest.raises(ValueError, match="Missing"):
        parse_section_history("")


def test_clearance_reject():
    with pytest.raises(ValueError):
        geometry(replace(SolidBoltConfig(), lateral_m=0.001))


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    if not ccx_executable():
        pytest.skip("Native CalculiX unavailable")
    c = SolidBoltConfig(theta_cells=12, plate_radial_cells=2, shank_radial_cells=1)
    p = tmp_path_factory.mktemp("solid-bolt") / "case"
    _, _, q, y = simulate_native({}, {}, p, config=c)
    return c, p, q, y


def test_native_balance(native):
    c, p, q, y = native
    d = audit_native(p / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["clamp_relative"] < 0.01
    assert d["coulomb_bound_relative"] < 1e-4
    assert d["global_horizontal_relative"] < 0.01
    assert d["final_friction_bound_ratio"] > 0.9
    assert d["max_plate_slip_m"] < c.hole_radius_m - c.shank_radius_m


@pytest.mark.parametrize("k", ["relative_slip_x_m", "plate_up_resultants", "query_m"])
def test_tamper(native, k):
    c, p, q, y = native
    with np.load(p / "native_fields.npz", allow_pickle=False) as f:
        a = {j: f[j].copy() for j in f.files if j != "target"}
    a[k].flat[0] += 1e6
    with pytest.raises(ValueError):
        audit(c, a)
