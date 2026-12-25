"""Server multi-component physical balance, analytical controls and archive."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.server_multi_thermal import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.server_multi_thermal import (
    ServerMultiThermal,
    audit,
    plug_exact,
    rc_exact,
    solve,
)


def test_native_server_layers_energy():
    c = ServerMultiThermal()
    r = solve(c)
    d = audit(c, r)
    assert set(r["component_id"]) == set(range(9))
    assert set(r["layer_id"]) == set(range(4))
    assert (
        max(
            d[k]
            for k in (
                "mass_relative",
                "global_flow_relative",
                "local_energy_relative",
                "global_energy_relative",
                "step_energy_relative",
                "volume_relative",
                "source_relative",
            )
        )
        < 1e-8
    )
    assert (
        min(
            d[k]
            for k in ("cpu_peak_rise_k", "gpu_peak_rise_k", "ram_peak_rise_k", "outlet_peak_rise_k")
        )
        > 0
    )
    assert d["return_j"] > 0 and d["chassis_ambient_j"] > 0
    assert d["end_peak_rise_k"] < d["peak_rise_k"]


def test_independent_rc_convergence_and_plug():
    c = ServerMultiThermal(control="rc")
    err = []
    for n in (15, 30, 60):
        conf = replace(c, stage1_steps=n, stage2_steps=2 * n, cooldown_steps=n)
        err.append(rc_exact(conf, solve(conf))["relative_l2"])
    assert err[2] < err[1] < err[0]
    assert err[2] < 0.01
    assert plug_exact(replace(c, control="plug"))["relative"] < 1e-10


def test_zero_energy_and_invalid_geometry():
    c = ServerMultiThermal(cpu_w=0.0, gpu_w=0.0, ram_w=0.0)
    r = solve(c)
    assert np.array_equal(r["temperature_rise_k"], np.zeros_like(r["temperature_rise_k"]))
    with pytest.raises(ValueError):
        solve(replace(c, air_height_m=0.004))


def test_legacy_api():
    from pinneapple_physics.pde_environment.presets.engineering import datacenter_server_thermal

    p = datacenter_server_thermal()
    assert p.pde.kind == "heat_equation_steady"
    assert p.name == "datacenter_server_thermal"


def test_archive_tampering(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "native")
    p = tmp_path / "native/native_fields.npz"
    assert audit_native(p, {}, {}, q, y)["global_energy_relative"] < 1e-10
    with np.load(p, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["source_w"][0, 0] += 1.0
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError):
        audit_native(p, {}, {}, q, y)
