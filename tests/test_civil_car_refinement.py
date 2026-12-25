"""Native evidence and resolution controls for ordinary civilian early-contact demonstrator."""

import numpy as np
import pytest

from examples.industrial_lpm import full_car
from examples.industrial_lpm.advanced_mechanics import _lumped_mass
from examples.industrial_lpm.full_car_refinement import axial_subdivide

G = {
    "length_m": 4.35,
    "width_m": 1.82,
    "height_m": 1.46,
    "equivalent_skin_m": 0.026,
    "cabin_ratio": 1.0,
}
OPERATING = {"young_modulus_pa": 3e9, "density_kg_m3": 2100.0, "speed_m_s": 1.5}


def test_axial_subdivision_geometry_and_mass():
    m, t = full_car.geometry(G)
    mass = _lumped_mass(m, OPERATING["density_kg_m3"]).sum()
    for k in (2, 3):
        a, b = axial_subdivide(m, t, k)
        assert len(a.cells) == k * len(m.cells)
        assert np.array_equal(a.nodes[: len(m.nodes)], m.nodes)
        assert np.array_equal(b, np.repeat(t, k))
        assert _lumped_mass(a, OPERATING["density_kg_m3"]).sum() == pytest.approx(mass, rel=1e-12)
        assert np.array_equal(a.nodes.min(0), m.nodes.min(0))
        assert np.array_equal(a.nodes.max(0), m.nodes.max(0))


def test_time_and_contact_law_fixed():
    baseline, m, _, end, _, _ = full_car.impact_deck(G, OPERATING)
    for a, b in ((1, 2), (1, 3), (2, 1), (3, 1)):
        deck, refined, _, t, _, _ = full_car.impact_deck(
            G, OPERATING, axial_refinement=a, time_refinement=b
        )
        assert t == pytest.approx(end, rel=1e-7)
        assert len(refined.cells) == a * len(m.cells)
        law = "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n"
        assert deck.split(law)[1].splitlines()[0] == baseline.split(law)[1].splitlines()[0]

        def dt(d):
            return float(d.split("*DYNAMIC, EXPLICIT=2, ALPHA=-0.05\n")[1].split(",")[0])

        if a == 1:
            assert dt(deck) == pytest.approx(dt(baseline) / b, rel=1e-7)
    with pytest.raises(ValueError):
        full_car.impact_deck(G, OPERATING, axial_refinement=0)


def test_actual_archived_case_if_available():
    import os
    from pathlib import Path

    from examples.industrial_lpm.full_car_refinement import audit_archives

    native, model = os.getenv("PINNEAPPLE_CAR_NATIVE_ZIP"), os.getenv("PINNEAPPLE_CAR_MODEL_ZIP")
    if not native or not model:
        pytest.skip("Requires the genuine original civil native/model evidence bundles")
    result = audit_archives(Path(native), Path(model))
    assert len(result["cases"]) == 6
    assert all(v["energy_relative"] < 0.05 for v in result["cases"].values())
    assert all(v["momentum_history_relative"] < 0.05 for v in result["cases"].values())
    assert (
        result["model_sha256"] == "eefdb46d66ffcfdbb93310ab37d52ddfefd295328f01a13251c618232efcf336"
    )


def test_independent_stress_component_schema():
    from examples.industrial_lpm.full_car_refinement import verify_stress_order

    accepted = {
        "result_blocks": [
            {"name": "STRESS", "components": ["SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX"]}
        ]
    }
    verify_stress_order(accepted)
    accepted["result_blocks"][0]["components"][0] = "SZZ"
    with pytest.raises(ValueError, match="component order"):
        verify_stress_order(accepted)


def test_actual_three_level_study_if_available():
    import json
    import os
    from pathlib import Path

    from examples.industrial_lpm.full_car_refinement import summarize_study

    root = os.getenv("PINNEAPPLE_CAR_STUDY_ROOT")
    if not root:
        pytest.skip("Requires four genuine native sensitivity run folders")
    p = Path(root)
    report = summarize_study(
        json.loads((p / "archive_audit.json").read_text()),
        {
            key: [json.loads((p / f"{prefix}{i}" / "study.json").read_text()) for i in (2, 3)]
            for key, prefix in (("axial", "mesh"), ("time", "time"))
        },
    )
    assert len(report["axial"]["levels"]) == len(report["time"]["levels"]) == 3
    assert not report["production_approved"]
    assert report["axial"]["levels"][2]["cells"] == 3240
