"""Refined paired roll geometry, thermal/mechanical native and archive checks."""

from __future__ import annotations

import os

import numpy as np
import pytest

from examples.industrial_lpm import rolling_refined as roll

G = {"half_length_m": 0.03, "half_width_m": 0.015, "half_thickness_m": 0.005, "roll_radius_m": 0.20}
OPERATING = {
    "initial_temperature_k": 1000.0,
    "roll_temperature_k": 350.0,
    "cooling_duration_s": 0.2,
    "heat_transfer_w_m2k": 5000.0,
    "reduction_fraction": 0.10,
    "friction_coefficient": 0.06,
}


def test_full_section_paired_curved_tools_and_configurable_mesh():
    res = roll.RollResolution(nx=8, ny=2, nz=6)
    mesh, si, up, ui, down, di, gap = roll.geometry(G, res)
    assert np.ptp(mesh.nodes[:, 1]) == pytest.approx(2 * G["half_width_m"])
    assert np.ptp(mesh.nodes[:, 2]) == pytest.approx(2 * G["half_thickness_m"])
    R = G["roll_radius_m"]
    p = up.nodes[ui[:, :, 0] - 1]
    assert np.allclose(p[..., 2], G["half_thickness_m"] + gap + R - np.sqrt(R**2 - p[..., 0] ** 2))
    assert np.allclose(down.nodes[di[:, :, -1] - 1][..., 2], -p[..., 2])
    assert len(mesh.cells) == res.nx * res.ny * res.nz
    deck, d = roll.mechanical_deck(
        G, OPERATING, np.full(len(mesh.nodes), 1000.0), res, roll.RollMaterial()
    )
    assert deck.count("*CONTACT PAIR") == 2 and "*FRICTION" in deck and d > 0


@pytest.mark.skipif(
    not os.environ.get("PINNEAPPLE_CCX"), reason="Explicit native CalculiX required"
)
def test_actual_paired_roll_native_and_archive_tamper(tmp_path):
    res = roll.RollResolution(nx=8, ny=2, nz=6, thermal_steps=20, mechanical_step=0.08)
    mesh, q, y = roll.simulate_native(
        G, OPERATING, tmp_path / "native", res, roll.material_for(OPERATING)
    )
    assert y.shape == (len(mesh.cells), 4)
    assert y[:, 2].max() > 0
    p = tmp_path / "native" / "native_fields.npz"
    heat, force = roll.audit_native(p, G, OPERATING, q, y, res)
    assert heat < 0.025 and force < 0.03
    corrupted = y.copy()
    corrupted[0, 0] += 10.0
    with pytest.raises(ValueError, match="target reconstruction"):
        roll.audit_native(p, G, OPERATING, q, corrupted, res)


def test_thermal_overshoot_has_explicit_span_tolerance():
    assert roll.thermal_overshoot(OPERATING, np.array([350.0, 1004.5])) == pytest.approx(4.5 / 650.0)
    assert roll.thermal_overshoot(OPERATING, np.array([350.0, 1007.0])) > 0.01
