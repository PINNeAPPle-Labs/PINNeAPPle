from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.shell_tube_baffled import (
    audit_native,
    make,
    simulate_native,
    surface_samples,
    training_surface_indices,
)
from pinneapple_systems.process_components.shell_tube_baffled import (
    BaffledShellTubeConfig,
    audit,
    network,
    solve,
    tube_layout,
)


def test_layout_and_flow():
    c = BaffledShellTubeConfig()
    centers, ys, idx, counts = tube_layout(c)
    distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
    np.fill_diagonal(distance, np.inf)
    assert centers.shape == (200, 2)
    assert distance.min() >= c.tube_od_m
    assert np.all(np.linalg.norm(centers, axis=1) + c.tube_od_m / 2 < c.shell_id_m / 2)
    assert counts[ys < 0].sum() == counts[ys > 0].sum() == 100
    g = network(c)
    assert np.isclose(g["total_heat_area_m2"], np.pi * c.tube_od_m * c.n_tubes * c.length_m)
    shell_y = g["query_m"][g["shell_order"], 1].reshape(c.n_baffles + 1, -1)
    assert shell_y[0, -1] > shell_y[0, 0] and shell_y[1, -1] < shell_y[1, 0]
    p, n, groups = surface_samples(c)
    assert (groups == "segmental_baffle").sum() > 0
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    assert np.all(np.isfinite(p))
    sample = training_surface_indices(p, groups, c)
    assert len(sample) == c.n_tubes * 2 + 5 * 8 + c.n_baffles * 12
    assert np.all(np.bincount(sample[: 2 * c.n_tubes] // 16, minlength=c.n_tubes) == 2)


def test_native_conservation_and_zero_transfer():
    c = replace(
        BaffledShellTubeConfig(), time_s=30.0, time_steps=30, axial_subcells=1, shell_subcells=1
    )
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "local_energy_relative",
                "global_energy_relative",
                "steady_duty_relative",
                "mass_relative",
                "exchange_area_relative",
            )
        )
        < 1e-9
    )
    assert (
        0
        < d["heat_duty_w"]
        < min(c.hot_mass_kg_s, c.cold_mass_kg_s) * r["cp_j_kgk"] * (c.hot_inlet_k - c.cold_inlet_k)
    )
    assert d["shell_dp_pa"] > 0 and d["tube_dp_pa"] > 0
    zero = replace(c, thermal_factor=0.0)
    z = solve(zero)
    dz = audit(zero, z)
    assert abs(dz["heat_duty_w"]) < 1e-5
    assert np.allclose(z["steady_temperature_k"][z["region"] == 0], zero.hot_inlet_k)
    assert np.allclose(z["steady_temperature_k"][z["region"] != 0], zero.cold_inlet_k)
    assert np.allclose(z["temperature_k"][:, z["region"] != 0], zero.cold_inlet_k)


def test_convergence_and_archive_tamper(tmp_path):
    c = replace(
        BaffledShellTubeConfig(), time_s=30.0, time_steps=30, axial_subcells=1, shell_subcells=1
    )
    d = []
    for a in (1, 2, 4):
        conf = replace(c, axial_subcells=a, shell_subcells=a)
        d.append(audit(conf, solve(conf)))
    assert d[0]["nodes"] < d[1]["nodes"] < d[2]["nodes"]
    assert abs(d[2]["heat_duty_w"] - d[1]["heat_duty_w"]) < abs(
        d[1]["heat_duty_w"] - d[0]["heat_duty_w"]
    )
    _, _, q, t = simulate_native({}, {}, tmp_path / "native", config=c)
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, {}, {}, q, t, config=c)["steady_duty_relative"] < 1e-9
    with np.load(path, allow_pickle=False) as z:
        r = {k: z[k] for k in z.files}
    r["temperature_k"][2, 0] += 1.0
    np.savez_compressed(path, **r)
    with pytest.raises(ValueError):
        audit_native(path, {}, {}, q, t, config=c)


def test_factory_and_invalid_domain(tmp_path):
    p, _ = make("shell_tube_cooler_baffled", tmp_path)
    assert p.name == "shell_tube_cooler_baffled"
    with pytest.raises(ValueError):
        BaffledShellTubeConfig(n_tubes=199)
    with pytest.raises(ValueError):
        tube_layout(BaffledShellTubeConfig(shell_id_m=0.3))
