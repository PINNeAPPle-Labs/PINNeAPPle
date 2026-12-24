from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.servo_magnetic_refined import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.servo_magnetic_refined import (
    ServoMagneticConfig,
    audit,
    machine,
    solve,
    wire_limit,
)


def test_actual_nonlinear_magnetic_balance():
    c = ServoMagneticConfig()
    r = solve(c)
    d = audit(c, r)
    assert d["weak_relative"] < 1e-7
    assert d["energy_relative"] < 1e-7
    assert d["normal_flux_jump_relative"] < 1e-7
    assert d["slot_current_error_a_turn"] < 1e-7
    assert d["active_copper_loss_w"] > 0.0
    assert d["copper_loss_relative"] < 1e-9
    assert d["max_flux_t"] > 0.0
    assert abs(sum(r["phase_currents_a"])) < 1e-9


def test_independent_analytic_wire_and_radial_mesh():
    errors = [wire_limit(n) for n in (32, 64, 128)]
    assert errors[2] < errors[1] < errors[0]
    assert errors[-1] < 0.001
    c = ServoMagneticConfig()
    a = machine(c).mesh(c.rotor_angle_rad)
    b = machine(replace(c, radial_refinement=2)).mesh(c.rotor_angle_rad)
    assert b.n_elements > a.n_elements
    assert np.all(b.areas() > 0)
    assert np.any(b.mask("shaft"))
    assert b.region_names == a.region_names


def test_native_archive_tamper(tmp_path):
    c = ServoMagneticConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "native", config=c)
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, {}, {}, q, y, config=c)["weak_relative"] < 1e-7
    with np.load(path, allow_pickle=False) as f:
        r = {k: f[k].copy() for k in f.files}
    r["potential_wb_m"][10] += 0.01
    np.savez_compressed(path, **r)
    with pytest.raises(ValueError):
        audit_native(path, {}, {}, q, y, config=c)
    with pytest.raises(ValueError):
        machine(replace(c, airgap_m=0.0))


def test_prescribed_copper_temperature():
    c = ServoMagneticConfig()
    a = audit(c, solve(c))
    cc = replace(c, copper_temperature_k=c.copper_temperature_k + 20)
    b = audit(cc, solve(cc))
    expected = (1 + 0.00393 * (cc.copper_temperature_k - 293.15)) / (
        1 + 0.00393 * (c.copper_temperature_k - 293.15)
    )
    assert b["active_copper_loss_w"] / a["active_copper_loss_w"] == pytest.approx(
        expected, rel=1e-8
    )
