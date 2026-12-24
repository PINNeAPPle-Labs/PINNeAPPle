"""Full civil vehicle: actual geometry/deck and optional solver-native impact."""

import os
import shutil

import numpy as np
import pytest

from examples.industrial_lpm import full_car as car
from examples.industrial_lpm.advanced_mechanics import _lumped_mass

G = {
    "length_m": 4.35,
    "width_m": 1.82,
    "height_m": 1.46,
    "equivalent_skin_m": 0.026,
    "cabin_ratio": 1.0,
}
OPERATING = {"young_modulus_pa": 3e9, "density_kg_m3": 2100.0, "speed_m_s": 1.5}


@pytest.mark.parametrize(
    "g",
    [
        G,
        dict(
            G, length_m=4.15, width_m=1.72, height_m=1.38, equivalent_skin_m=0.022, cabin_ratio=0.96
        ),
        dict(
            G, length_m=4.55, width_m=1.92, height_m=1.55, equivalent_skin_m=0.030, cabin_ratio=1.04
        ),
    ],
)
def test_full_length_conforming_hollow_car_geometry(g, tmp_path):
    mesh, region = car.geometry(g)
    assert mesh.nodes.shape == (2112, 3)
    assert mesh.cells.shape == (1080, 8)
    assert mesh.surface_triangles.shape == (4208, 3)
    assert mesh.volumes.min() > 0
    # Entire car contains real floor, roof, sills, rails, endcaps, walls.
    assert set(region) == {
        "end_closure",
        "floor",
        "roof_hood_trunk",
        "side_sill_skin",
        "longitudinal_rail",
        "transverse_web",
    }
    assert np.ptp(mesh.nodes[:, 0]) == pytest.approx(g["length_m"])
    assert np.ptp(mesh.nodes[:, 1]) > 0.8 * g["width_m"]
    assert mesh.nodes[:, 2].max() > 0.9 * g["height_m"]
    assert mesh.volumes.sum() < 0.25 * np.prod(np.ptp(mesh.nodes, axis=0))
    # Actual native model is a hollow body (not a solid car-shaped block).
    mass = _lumped_mass(mesh, OPERATING["density_kg_m3"])
    assert mass.min() > 0
    assert mass.sum() / OPERATING["density_kg_m3"] == pytest.approx(mesh.volumes.sum(), rel=0.002)
    mesh.export(tmp_path)
    car.export_wheels_obj(g, tmp_path / "display_only_wheels.obj")
    exported = np.load(tmp_path / "geometry.npz")
    assert np.array_equal(exported["vertices_m"], mesh.nodes)
    assert np.array_equal(exported["hex_cells"], mesh.cells)
    assert "DISPLAY ONLY" in (tmp_path / "display_only_wheels.obj").read_text()
    assert (
        len(
            [
                line
                for line in (tmp_path / "display_only_wheels.obj").read_text().splitlines()
                if line.startswith("v ")
            ]
        )
        == 264
    )


def test_contact_deck_is_full_body_and_native_surface():
    deck, mesh, wall, end, gap, regions = car.impact_deck(G, OPERATING)
    assert "*DYNAMIC, EXPLICIT=2" in deck
    assert "MOVING, 1, 1.5" in deck
    assert "MOVING, 2, 3, 0" not in deck  # no kinematic lock on structural DOFs
    assert "WALLFIX, 1, 3, 0" in deck
    assert "LONGITUDINAL_RAIL" in deck and "TRANSVERSE_WEB" in deck
    assert "*CONTACT PAIR" in deck
    assert end > gap / OPERATING["speed_m_s"]
    dt_text = deck.split("*DYNAMIC, EXPLICIT=2, ALPHA=-0.05\n")[1].splitlines()[0]
    dt, native_end, _, _ = map(float, dt_text.split(","))
    output_frequency = int(deck.split("*NODE FILE, FREQUENCY=")[1].splitlines()[0])
    assert native_end == pytest.approx(dt * output_frequency * 100, rel=1e-12)
    assert native_end - gap / OPERATING["speed_m_s"] == pytest.approx(
        0.12 * G["length_m"] / np.sqrt(OPERATING["young_modulus_pa"] / OPERATING["density_kg_m3"]),
        rel=1e-6,
    )
    assert len(mesh.cells) > 1000
    front = car._surface_at_x(mesh, G["length_m"])
    rearwall = car._surface_at_x(wall, G["length_m"] + gap, len(mesh.cells))
    assert len(front) == 70 and len(rearwall) == 4
    assert all(v.endswith("S4") for v in front)
    assert all(v.endswith("S6") for v in rearwall)
    assert len(regions) == len(mesh.cells)


@pytest.mark.skipif(
    os.getenv("PINNEAPPLE_TEST_FULL_CAR_NATIVE") != "1" or shutil.which("ccx") is None,
    reason="Opt-in native full vehicle reference; requires CalculiX executable",
)
def test_native_full_car_impact(tmp_path):
    mesh, q, target = car.simulate_native(G, OPERATING, tmp_path / "native")
    assert len(mesh.cells) == 1080
    assert target.shape == (len(mesh.nodes), 5) and np.isfinite(target).all()
    assert np.array_equal(q, mesh.nodes)
    assert np.max(target[:, -1]) > 0
    import json

    report = json.loads((tmp_path / "native" / "provenance.json").read_text())
    assert report["energy_residual_relative"] < 0.05
    assert report["momentum_residual_relative"] < 0.05
    assert report["max_contact_pressure_pa"] > 0
    assert report["production_approved"] is False


def test_registered_parameter_box_has_native_increment_budget():
    from itertools import product

    # Largest E/rho and lowest speed maximize the explicit increment count.
    o = {"young_modulus_pa": 4e9, "density_kg_m3": 1700.0, "speed_m_s": 1.5}
    for values in product((4.15, 4.55), (1.72, 1.92), (1.38, 1.55), (0.026, 0.032), (0.96, 1.04)):
        g = dict(zip(G, values, strict=True))
        deck, mesh, wall, end, gap, tags = car.impact_deck(g, o)
        dt = float(deck.split("*DYNAMIC, EXPLICIT=2, ALPHA=-0.05\n")[1].split(",")[0])
        assert end / dt < 20000


def test_contact_node_identity_for_randomized_length_with_native_ascii_rounding():
    # Native FRD rounds random dimensions; selection is by checked deck node
    # identity, not by a tight coordinate equality on rounded FRD values.
    g = dict(G, length_m=4.34712832)
    mesh, _ = car.geometry(g)
    order = np.arange(len(mesh.nodes))[::-1]
    actual = np.array([float(f"{x:.6g}") for x in mesh.nodes[:, 0]])
    assert not np.any(np.isclose(actual, g["length_m"], rtol=0, atol=1e-8))
    chosen = car._front_solver_indices(mesh, order, g["length_m"])
    truth = order[np.flatnonzero(mesh.nodes[:, 0] == g["length_m"])]
    assert np.array_equal(chosen, truth)
    assert len(chosen) > 0
