from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_electric_furnace_shell import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_electric_furnace_shell import (
    FurnaceConfig,
    analytic_box_control,
    assemble_grid,
    audit,
    build_mesh,
    solve,
)


def test_geometry_door_sample_and_conduction():
    c = FurnaceConfig()
    a, q, r = build_mesh(c)
    m = assemble_grid(a, r)
    assert set(np.unique(r)) == set(range(7))
    assert len(m["inner"][0]) > 0 and len(m["outer"][0]) > 0
    assert np.max(abs(m["K"] @ np.ones(len(m["points"])))) < 1e-10
    assert np.sum(m["volume"][m["region"] == 6]) == pytest.approx(
        c.cavity_length_m * c.cavity_width_m * c.cavity_height_m * c.sample_fraction**3
    )


def test_actual_transient_energy_balance():
    c = FurnaceConfig(n_steps=80)
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "local_energy_relative",
                "global_energy_relative",
                "radiant_node_balance_relative",
                "surface_physics_relative",
                "volume_relative",
                "initial_max_error_k",
            )
        )
        < 1e-6
    )
    assert d["electric_energy_j"] == pytest.approx(
        c.power_w * c.duration_s * c.heat_fraction, rel=1e-12
    )
    assert d["sample_peak_k"] > c.ambient_k
    assert d["door_peak_k"] > c.ambient_k
    assert d["ambient_loss_j"] > 0.0


def test_independent_insulated_uniform_and_input_inventory():
    c = FurnaceConfig(
        power_w=0.0, outer_h_w_m2k=0.0, outer_emissivity=0.0, n_steps=20, ambient_k=295
    )
    r = solve(c)
    assert np.max(abs(r["temperature_k"] - 295)) == 0.0
    c = replace(c, power_w=1000.0, n_steps=40, heat_fraction=0.61)
    d = audit(c, solve(c))
    assert d["ambient_loss_j"] == pytest.approx(0.0, abs=1e-7)
    assert d["stored_energy_j"] == pytest.approx(
        c.power_w * c.duration_s * c.heat_fraction, rel=1e-9
    )


def test_independent_cosine_box_control():
    errors = [analytic_box_control(n, 160)["analytic_relative_l2"] for n in (6, 12, 24)]
    assert errors[-1] < errors[1] < errors[0]


@pytest.mark.parametrize(
    "k,v",
    [
        ("casing_m", 0.0),
        ("power_w", 20000.0),
        ("sample_fraction", 0.8),
        ("outer_emissivity", 2.0),
        ("n_steps", 21),
    ],
)
def test_scope(k, v):
    with pytest.raises(ValueError):
        build_mesh(replace(FurnaceConfig(), **{k: v}))


def test_archive_and_predicted_inventory(tmp_path):
    c = FurnaceConfig(n_steps=40)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    assert audit_native(f, {}, {}, q, y, config=c)["volume_relative"] < 1e-9
    assert predicted_ledger(c, y)["inventory_excess_relative"] < 1e-9
    wrong = y.copy()
    wrong[:, -1] += 1000
    assert predicted_ledger(c, wrong)["inventory_excess_relative"] > 0.0
    with np.load(f) as a:
        r = {k: a[k] for k in a.files}
    r["inner_flux_w"][0, 0] += 100
    np.savez_compressed(f, **r)
    assert audit_native(f, {}, {}, q, y, config=c)["surface_physics_relative"] > 0.0
    r["cell_volume_m3"][0] *= 2
    np.savez_compressed(f, **r)
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(f, {}, {}, q, y, config=c)
