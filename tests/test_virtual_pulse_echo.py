"""Independent acoustic wave propagation, energy and native replay tests."""

from __future__ import annotations

import numpy as np
import pytest

from pinneapple_simulation.numerical_solvers.pulse_echo import (
    PulseEchoConfig,
    echo_features,
    material,
    solve_shot,
    timestep,
)


def test_heterogeneous_cfl_and_energy_ledger():
    c = PulseEchoConfig()
    rho, K, mask = material(c)
    assert mask.any() and np.all(rho[mask] < rho[~mask].min())
    dt, _ = timestep(c)
    assert dt * np.sqrt(K.max() / rho.min()) * np.linalg.norm(1 / np.asarray(c.spacing)) <= 1.0
    probe = c.transducer_indices[4]
    a = solve_shot(c, probe, [probe], snapshot_stride=8)
    b = solve_shot(c, probe, [probe], homogeneous=True)
    for shot in (a, b):
        assert (
            np.max(abs(shot.energy_j_m - shot.cumulative_work_j_m))
            / np.max(abs(shot.cumulative_work_j_m))
            < 1e-9
        )
    y = echo_features(c, a.time_s, a.receiver_pa.T, b.receiver_pa.T)
    assert y[0, 0] > 0 and 0 < y[0, 2] <= y[0, 0]
    assert c.blank_until_s <= y[0, 1] <= c.duration_s
    assert np.allclose(echo_features(c, b.time_s, b.receiver_pa.T, b.receiver_pa.T)[:, [0, 2]], 0)


def test_homogeneous_first_arrival_analytical_limit():
    c = PulseEchoConfig()
    src = (20, 30)
    rcv = (60, 30)
    a = solve_shot(c, src, [rcv], homogeneous=True)
    distance = (rcv[0] - src[0]) * c.spacing[0]
    arrival = c.source_peak_s + distance / c.background_speed_m_s
    early = a.time_s < arrival + 2 / c.frequency_hz
    measured = a.time_s[early][np.argmax(abs(a.receiver_pa[early, 0]))]
    # Finite aperture and 2-D wavelet phase: allow one carrier period.
    assert abs(measured - arrival) < 1.25 / c.frequency_hz


def test_planar_interface_echo_analytic_timing():
    c = PulseEchoConfig()
    probe = c.transducer_indices[4]
    a = solve_shot(c, probe, [probe], planar=True)
    b = solve_shot(c, probe, [probe], homogeneous=True)
    dz = c.spacing[1]
    _, mask_k, mask = material(c, planar=True)
    interface = np.flatnonzero(mask[probe[0]])[0] * dz
    arrival = c.source_peak_s + 2 * (interface - c.axes[1][probe[1]]) / c.background_speed_m_s
    keep = (a.time_s >= c.blank_until_s) & (a.time_s < arrival + 2 / c.frequency_hz)
    delta = a.receiver_pa[:, 0] - b.receiver_pa[:, 0]
    measured = a.time_s[keep][np.argmax(abs(delta[keep]))]
    assert abs(measured - arrival) < 1.5 / c.frequency_hz
    assert np.max(abs(delta[keep])) > 0


def test_native_shot_features_and_tamper(tmp_path):
    from examples.industrial_lpm.pulse_echo import audit_native, simulate_native

    g = {}
    o = {}
    _, _, q, y = simulate_native(g, o, tmp_path / "native")
    p = tmp_path / "native" / "native_fields.npz"
    work, energy = audit_native(p, g, o, q, y)
    assert max(work, energy) < 1e-9
    wrong = y.copy()
    wrong[0, 0] += 100.0
    with pytest.raises(ValueError, match="target reconstruction"):
        audit_native(p, g, o, q, wrong)
