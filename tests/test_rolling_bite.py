"""Rolling bite geometry, native deck and optional actual CalculiX solve."""

import os

import numpy as np
import pytest

from examples.industrial_lpm import rolling_bite as roll

G = {"half_length_m": 0.03, "half_width_m": 0.015, "half_thickness_m": 0.005, "roll_radius_m": 0.20}
OPERATING = {
    "initial_temperature_k": 1000.0,
    "roll_temperature_k": 350.0,
    "cooling_duration_s": 0.2,
    "heat_transfer_w_m2k": 5000.0,
    "reduction_fraction": 0.1,
}


def test_curved_tool_mesh_and_contact_faces():
    strip, si, tool, ti, gap = roll.geometry(G)
    p = tool.nodes[ti[:, :, 0] - 1]
    assert np.allclose(
        p[..., 2],
        G["half_thickness_m"]
        + gap
        + G["roll_radius_m"]
        - np.sqrt(G["roll_radius_m"] ** 2 - p[..., 0] ** 2),
    )
    assert np.all(strip.volumes > 0) and np.all(tool.volumes > 0)
    assert len(roll.element_faces(strip, si[:, :, -1])) == 24
    assert len(roll.element_faces(tool, ti[:, :, 0])) == 24


def test_native_deck_uses_actual_temperature_and_curved_contact():
    strip, _, _, _, _ = roll.geometry(G)
    therm = roll.thermal_deck(G, OPERATING)
    mech, d = roll.mechanical_deck(
        G, OPERATING, np.full(len(strip.nodes), OPERATING["initial_temperature_k"])
    )
    assert "*HEAT TRANSFER" in therm and "*FILM" in therm and "DC3D8" in therm
    assert "*STEP, NLGEOM" in mech and "*PLASTIC, HARDENING=ISOTROPIC" in mech
    assert "*CONTACT PAIR" in mech and "*TEMPERATURE" in mech and "1, 1000" in mech
    assert d > G["half_thickness_m"] * OPERATING["reduction_fraction"]
    with pytest.raises(ValueError):
        roll.mechanical_deck(G, OPERATING, np.array([1.0, 2.0]))


@pytest.mark.skipif(
    not os.environ.get("PINNEAPPLE_CCX"), reason="Explicit native CalculiX runtime required"
)
def test_native_midpoint_reference(tmp_path):
    mesh, q, y = roll.simulate_native(G, OPERATING, tmp_path / "native")
    assert len(q) == len(mesh.cells)
    assert (y[:, 2] >= 0).all() and y[:, 2].max() > 0
    assert y[:, 0].min() < OPERATING["initial_temperature_k"]
    heat, force = roll.audit_native_ledger(
        tmp_path / "native" / "native_fields.npz", G, OPERATING, q, y
    )
    assert heat <= 0.025 and force <= 0.03
    archive = tmp_path / "native" / "native_fields.npz"
    with np.load(archive, allow_pickle=False) as data:
        tampered = {k: data[k] for k in data.files}
    tampered["target"] = y.copy()
    tampered["target"][0, 0] += 1.0
    np.savez_compressed(tmp_path / "tampered.npz", **tampered)
    with pytest.raises(ValueError, match="target reconstruction"):
        roll.audit_native_ledger(tmp_path / "tampered.npz", G, OPERATING, q, tampered["target"])
