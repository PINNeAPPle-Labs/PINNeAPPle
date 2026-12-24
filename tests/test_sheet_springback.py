"""Geometry, real native punch release and independent elastic bending check."""

from __future__ import annotations

import os

import numpy as np
import pytest

from examples.industrial_lpm import sheet_springback as sheet

G = {"length_m": 0.04, "width_m": 0.012, "thickness_m": 0.002, "punch_radius_m": 0.017}
OPERATING = {
    "young_modulus_pa": 200e9,
    "poisson_ratio": 0.3,
    "yield_stress_pa": 300e6,
    "hardening_modulus_pa": 1e9,
    "punch_travel_fraction": 0.085,
}


def test_sheet_curved_contact_mesh_and_deck():
    m, si, tool, pi, gap = sheet.geometry(G)
    assert np.all(m.volumes > 0) and np.all(tool.volumes > 0)
    p = tool.nodes[pi[:, :, 0] - 1]
    centre = 0.85 * G["length_m"]
    R = G["punch_radius_m"]
    assert np.allclose(
        p[..., 2], G["thickness_m"] / 2 + gap + R - np.sqrt(R**2 - (p[..., 0] - centre) ** 2)
    )
    deck, d = sheet.deck_for(G, OPERATING)
    assert deck.count("*STEP, NLGEOM") == 2 and "*CONTACT PAIR" in deck and "*PLASTIC" in deck
    assert "PUNCH, 3, 3, 0" in deck and d > 0


@pytest.mark.skipif(
    not os.environ.get("PINNEAPPLE_CCX"), reason="Explicit native CalculiX required"
)
def test_native_punch_springback_and_tamper(tmp_path):
    m, q, t = sheet.simulate_native(G, OPERATING, tmp_path / "native")
    assert t.shape == (len(m.cells), 4)
    force, moment, release = sheet.audit_native(
        tmp_path / "native" / "native_fields.npz", G, OPERATING, q, t
    )
    assert max(force, moment, release) < 0.03
    assert t[:, 2].max() > 0
    wrong = t.copy()
    wrong[-1, 1] += 1e-3
    with pytest.raises(ValueError, match="target reconstruction"):
        sheet.audit_native(tmp_path / "native" / "native_fields.npz", G, OPERATING, q, wrong)


@pytest.mark.skipif(
    not os.environ.get("PINNEAPPLE_CCX"), reason="Explicit native CalculiX required"
)
def test_native_elastic_cantilever_analytical(tmp_path):
    actual, expected, error = sheet.elastic_cantilever_reference(G, OPERATING, tmp_path / "native")
    assert actual < 0 and expected < 0
    assert error < 0.08
