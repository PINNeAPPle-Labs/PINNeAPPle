"""Native three-tool contact bending and independent elastic reference."""

import os

import numpy as np
import pytest

from examples.industrial_lpm import three_tool_bend as b

G = dict(
    length_m=0.05,
    width_m=0.012,
    thickness_m=0.002,
    punch_radius_m=0.01,
    support_radius_m=0.008,
    support_span_m=0.032,
)
OPERATING = dict(
    young_modulus_pa=200e9,
    poisson_ratio=0.3,
    yield_stress_pa=300e6,
    hardening_modulus_pa=1e9,
    punch_travel_fraction=0.085,
    friction=0.04,
)


def test_three_tools_geometry_and_deck():
    s, si, tools, ids = b.geometry(G, (16, 2, 2))
    assert len(s.cells) == 64 and len(tools) == 3
    assert all(np.min(x.volumes) > 0 for x in (s, *tools))
    assert np.allclose(tools[1].nodes[ids[1][:, :, -1] - 1, 2].max(), -G["thickness_m"] / 2)
    deck, d, anchor = b.deck_for(G, OPERATING, (16, 2, 2), 0.05)
    assert deck.count("*CONTACT PAIR") == 3 and deck.count("*STEP, NLGEOM") == 3
    assert "*FRICTION" in deck and "*SPRING" in deck and d > 0 and anchor > 0
    with pytest.raises(ValueError):
        b.geometry({**G, "support_span_m": 0.01})


@pytest.mark.skipif(
    not os.environ.get("PINNEAPPLE_CCX"), reason="Explicit native CalculiX required"
)
def test_three_tool_native_and_tamper(tmp_path):
    m, q, t = b.simulate_native(G, OPERATING, tmp_path / "native", (16, 2, 2), 0.05)
    a = tmp_path / "native" / "native_fields.npz"
    force, moment, release, datum = b.audit_native(a, G, OPERATING, q, t)
    assert max(force, moment, release) < 0.03 and datum < 0.005 and t[:, 2].max() > 0
    wrong = t.copy()
    wrong[-1, 1] += 0.001
    with pytest.raises(ValueError, match="target reconstruction"):
        b.audit_native(a, G, OPERATING, q, wrong)
    with np.load(a, allow_pickle=False) as archive:
        data = {k: archive[k].copy() for k in archive.files}
    data["final_contact_pressure_pa"][0] = 1e9
    np.savez_compressed(tmp_path / "tamper.npz", **data)
    with pytest.raises(ValueError, match="residual contact"):
        b.audit_native(tmp_path / "tamper.npz", G, OPERATING, q, t)


@pytest.mark.skipif(
    not os.environ.get("PINNEAPPLE_CCX"), reason="Explicit native CalculiX required"
)
def test_independent_elastic_reference(tmp_path):
    r = b.elastic_reference({**G, "length_m": 0.048}, OPERATING, tmp_path / "elastic")
    assert r["native_deflection_m"] < 0
    assert r["relative_discrepancy"] < 0.12
    assert r["force_relative_discrepancy"] < 0.001
