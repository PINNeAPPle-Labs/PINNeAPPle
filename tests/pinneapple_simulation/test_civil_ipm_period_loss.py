"""Actual civil nonlinear IPM simulation and independently replayed ledgers."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_ipm_period_loss import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.civil_ipm_period_loss import (
    CivilIPMConfig,
    analytic_wire_reference,
    audit,
    machine,
    solve,
)


@pytest.fixture(scope="module")
def native():
    c = CivilIPMConfig(n_gap=288, n_positions=12, h_max_m=0.006)
    return c, solve(c)


def test_full_native_period(native):
    c, r = native
    d = audit(c, r)
    assert d["nodes"] > 1000 and d["triangles"] > 5000
    assert d["angular_positions"] == 12
    assert (
        max(
            d[k]
            for k in (
                "weak_relative",
                "source_work_relative",
                "flux_normal_jump_relative",
                "copper_circuit_relative",
            )
        )
        < 1e-6
    )
    assert d["torque_mean_nm"] > 0
    assert d["active_copper_loss_w"] > 0
    assert d["stator_fundamental_iron_loss_w"] > 0
    assert d["rotor_fundamental_iron_loss_w"] >= 0
    assert d["frequency_hz"] == pytest.approx(c.rpm / 60 * 4)


def test_current_frame_and_uniform_grid(native):
    c, r = native
    cur = r["phase_currents_a"]
    assert np.max(abs(cur.sum(1))) < 1e-10
    assert np.allclose(np.sum(cur**2, axis=1), 1.5 * c.phase_current_peak_a**2)
    assert np.allclose(np.diff(r["theta_rad"]), 2 * np.pi / (4 * c.n_positions))


def test_analytic_ampere_limit():
    assert analytic_wire_reference(32) < 0.02
    assert analytic_wire_reference(64) < analytic_wire_reference(32)


def test_uniform_angle_reject():
    with pytest.raises(ValueError, match="uniform"):
        machine(replace(CivilIPMConfig(), n_positions=13))


@pytest.mark.parametrize(
    "key",
    [
        "potential_history_wb_m",
        "flux_history_t",
        "copper_loss_w",
        "virtual_coenergy_j",
        "phase_currents_a",
    ],
)
def test_tamper(native, key):
    c, r = native
    bad = {k: v.copy() for k, v in r.items()}
    bad[key].flat[0] += 1.0
    with pytest.raises(ValueError):
        audit(c, bad)


def test_real_archive(tmp_path):
    c = CivilIPMConfig(n_gap=288, n_positions=12, h_max_m=0.006)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    p = tmp_path / "case" / "native_fields.npz"
    assert audit_native(p, {}, {}, q, y, config=c)["weak_relative"] < 1e-6
    y[0, 0] += 1
    with pytest.raises(ValueError, match="query/field"):
        audit_native(p, {}, {}, q, y, config=c)
