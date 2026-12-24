from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.resolved_pcb_package import (
    audit_native,
    predicted_ledger,
    simulate_native,
    targets,
)
from pinneapple_simulation.numerical_solvers.resolved_pcb_package import (
    ResolvedPCBConfig,
    audit,
    column_reference,
    mesh,
    solve,
)


@pytest.fixture(scope="module")
def ref():
    c = ResolvedPCBConfig()
    return c, solve(c)


def test_native_energy_and_nonnegative_temperatures(ref):
    c, r = ref
    d = audit(c, r)
    assert d["cells"] > 1000 and all(n > 0 for n in d["die_cells"])
    assert d["heat_input_w"] == pytest.approx(3.5)
    assert d["global_energy_relative"] < 1e-8
    assert d["max_cell_energy_relative"] < 1e-8
    assert d["top_loss_w"] + d["bottom_loss_w"] + d["side_loss_w"] == pytest.approx(3.5)
    assert c.ambient_k < d["junction_mean_k"][1] < d["junction_mean_k"][0]


def test_actual_material_source_volume():
    c = ResolvedPCBConfig()
    e, m, die, heat = mesh(c)
    v = np.diff(e[0])[:, None, None] * np.diff(e[1])[None, :, None] * np.diff(e[2])[None, None, :]
    assert set(np.unique(m)) == set(range(7))
    for k, p in ((1, c.power_left_w), (2, c.power_right_w)):
        assert np.all(m[die == k] == 5)
        assert np.sum(v[die == k]) == pytest.approx(c.die_width_m**2 * c.die_thickness_m)
        assert heat[die == k].sum() == pytest.approx(p)
    assert heat[die == 0].sum() == 0


@pytest.mark.parametrize("n", [1, 2, 3])
def test_analytical_series_resistance(n):
    d = column_reference(replace(ResolvedPCBConfig(), z_refine=n))
    assert d["relative_error"] < 1e-8


def test_symmetric_heat_sources():
    c = replace(ResolvedPCBConfig(), power_right_w=2.0)
    d = audit(c, solve(c))
    assert d["junction_mean_k"][0] == pytest.approx(d["junction_mean_k"][1], rel=1e-10)


def test_increased_contact_resistance():
    c = ResolvedPCBConfig()
    a = audit(c, solve(c))
    b = replace(c, die_contact_m2_k_w=c.die_contact_m2_k_w * 10)
    d = audit(b, solve(b))
    assert d["junction_mean_k"][0] > a["junction_mean_k"][0]


@pytest.mark.parametrize("key", ["temperature_k", "heat_w", "heat_flux_w_m2", "material"])
def test_tamper(ref, key):
    c, r = ref
    b = {k: v.copy() for k, v in r.items()}
    b[key].flat[0] += 1
    with pytest.raises(ValueError):
        audit(c, b)


def test_predicted_native_replay(ref):
    c, r = ref
    q, y = targets(c, r)
    d = predicted_ledger(c, q, y[:, 0], y[:, 2:])
    assert max(d.values()) < 1e-8
    d = predicted_ledger(c, q, y[:, 0] + 10.0, y[:, 2:])
    assert d["energy_relative"] > 0.1


def test_archive(tmp_path):
    c = ResolvedPCBConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    p = tmp_path / "case" / "native_fields.npz"
    assert audit_native(p, {}, {}, q, y, config=c)["global_energy_relative"] < 1e-8
    y[0, 0] += 1
    with pytest.raises(ValueError, match="label/query"):
        audit_native(p, {}, {}, q, y, config=c)
