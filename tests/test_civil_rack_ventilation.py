"""Civil reduced rack ventilation: nonlinear pressure law and heat checks."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_rack_ventilation import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.civil_rack_ventilation import (
    RackVentilation,
    audit,
    solve,
    uniform_limit,
)


def test_native_rack_and_energy_ledger():
    c = RackVentilation()
    r = solve(c)
    d = audit(c, r)
    assert set(r["region_id"]) == set(range(6))
    assert (
        max(
            d[k]
            for k in (
                "mass_relative",
                "global_flow_relative",
                "pressure_law_relative",
                "work_relative",
                "thermal_local_relative",
                "thermal_energy_relative",
                "thermal_step_relative",
                "volume_relative",
            )
        )
        < 1e-8
    )
    assert (
        min(
            d[k]
            for k in (
                "rack1_supply_m3_s",
                "rack2_supply_m3_s",
                "rack3_supply_m3_s",
                "bypass_supply_m3_s",
            )
        )
        > 0
    )
    assert d["temperature_peak_rise_k"] > d["temperature_end_peak_rise_k"] >= 0
    assert d["pressure_work_w"] > 0


def test_independent_uniform_nonlinear_pressure_and_heat():
    c = RackVentilation(uniform_control=True, conductivity_w_mk=0.0)
    for n in (1, 2):
        d = uniform_limit(replace(c, resolution=n))
        assert d["pressure_relative_l2"] < 1e-9
        assert d["outlet_relative"] < 1e-9


def test_zero_load_and_invalid():
    c = RackVentilation(rack_power_w=0.0)
    r = solve(c)
    assert np.array_equal(r["temperature_rise_k"], np.zeros_like(r["temperature_rise_k"]))
    with pytest.raises(ValueError):
        solve(replace(c, supply_m3_s=0.0))


def test_legacy_api():
    from pinneapple_physics.pde_environment.presets.engineering import datacenter_airflow_2d

    p = datacenter_airflow_2d()
    assert p.pde.kind == "incompressible_navier_stokes_energy_2d"
    assert p.solver_spec["solver"] == "buoyantSimpleFoam"


def test_native_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "native")
    p = tmp_path / "native/native_fields.npz"
    assert audit_native(p, {}, {}, q, y)["thermal_energy_relative"] < 1e-8
    with np.load(p, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["edge_q_m3_s"][1] += 0.1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError):
        audit_native(p, {}, {}, q, y)
