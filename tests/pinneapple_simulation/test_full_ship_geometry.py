"""Geometry and native smoke tests for the whole civilian cargo ship candidate."""

import json
import shutil

import numpy as np
import pytest

from examples.industrial_lpm.advanced_mechanics import _lumped_mass
from examples.industrial_lpm.full_ship import (
    CASE_NAME,
    DENSITY,
    GEOMETRY,
    OPERATING,
    G,
    _surface_load,
    cargo_ship_geometry,
    design,
    make,
    simulate_native,
)


def sample(parameters, fraction):
    return {k: v[0] + fraction * (v[1] - v[0]) for k, v in parameters.items()}


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_entire_ship_closed_cargo_structure(fraction, tmp_path):
    g = sample(GEOMETRY, fraction)
    mesh, regions, wet, deck, fix = cargo_ship_geometry(g)
    assert mesh.nodes[:, 0].min() == 0
    assert mesh.nodes[:, 0].max() == g["length_m"]
    assert mesh.nodes[:, 2].max() == pytest.approx(g["depth_m"] + g["deckhouse_height_m"])
    assert np.ptp(mesh.nodes[:, 1]) == pytest.approx(g["beam_m"], rel=0.01)
    assert np.all(mesh.volumes > 0) and len(mesh.cells) > 2000
    assert set(regions) == {
        "center_girder",
        "deckhouse",
        "double_bottom",
        "end_closure",
        "hull_shell",
        "main_deck",
        "transverse_bulkhead",
    }
    assert len(np.unique(mesh.cells)) == len(mesh.nodes)
    assert np.allclose(np.linalg.norm(mesh.normals, axis=1), 1)
    assert not np.any(wet & deck)
    assert set(mesh.nodes[fix[:, 2], 0]) == {g["length_m"] * 0.25, g["length_m"] * 0.75}
    assert np.count_nonzero(fix[:, 0]) == 1
    mesh.export(tmp_path)
    with np.load(tmp_path / "geometry.npz", allow_pickle=False) as a:
        assert np.array_equal(a["hex_cells"], mesh.cells)
        assert np.allclose(a["vertices_m"], mesh.nodes)
        assert np.array_equal(a["surface_quad_faces"], mesh.surface_faces)
    assert (tmp_path / "surface.obj").stat().st_size > 0


def test_supported_loads_deck_and_mass():
    g = sample(GEOMETRY, 0.5)
    o = sample(OPERATING, 0.5)
    deck, mesh, regions, wet, deck_mask, fix, load, water, cargo, weight, scope = design(g, o)
    assert "supported linear-static" in scope and "*ELEMENT, TYPE=C3D8" in deck
    assert deck.count("*STEP") == 1 and deck.endswith("*END STEP\n")
    defined_nodes = deck.split("*NODE\n")[1].split("*ELEMENT")[0].splitlines()
    defined_elements = (
        deck.split("*ELEMENT, TYPE=C3D8, ELSET=DOMAIN\n")[1].split("*MATERIAL")[0].splitlines()
    )
    assert len(defined_nodes) == len(mesh.nodes)
    assert len(defined_elements) == len(mesh.cells)
    assert np.isfinite(load).all() and np.allclose(load, water + cargo + weight)
    assert np.all(weight[:, 2] <= 0) and water[:, 2].sum() > 0 and cargo[:, 2].sum() < 0
    exact_mass = _lumped_mass(mesh, DENSITY)
    assert np.allclose(weight[:, 2], -G * exact_mass)
    assert abs(exact_mass.sum() - DENSITY * mesh.volumes.sum()) / exact_mass.sum() < 0.005
    oo = {**o, "draft_m": o["draft_m"] * 0.8}
    assert design(g, oo)[7][:, 2].sum() < water[:, 2].sum()
    assert len(deck_mask) == len(wet) == len(mesh.surface_faces)


def test_consistent_pressure_force_on_rectangle():
    nodes = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 3.0, 0.0], [0.0, 3.0, 0.0]])
    f = _surface_load(nodes, np.arange(4), np.ones(4) * 7)
    assert np.allclose(f.sum(0), [0, 0, -42])
    assert np.allclose(np.cross(nodes - np.array([1.0, 1.5, 0.0]), f).sum(0), 0)


def test_invalid_profile_rejected():
    g = sample(GEOMETRY, 0.5)
    o = sample(OPERATING, 0.5)
    with pytest.raises(ValueError):
        cargo_ship_geometry({**g, "bow_rise_m": g["depth_m"]})
    with pytest.raises(ValueError):
        design(g, {**o, "draft_m": g["depth_m"]})


def test_lpm_case_factory(tmp_path):
    pytest.importorskip("pinneapple")
    p, sim = make(CASE_NAME, tmp_path)
    assert callable(sim)
    # The native simulation has its own integration test below; factory is pure.


@pytest.mark.skipif(not shutil.which("ccx"), reason="native CalculiX executable unavailable")
def test_native_ccx_full_ship_smoke(tmp_path):
    mesh, q, target = simulate_native(
        sample(GEOMETRY, 0.5), sample(OPERATING, 0.5), tmp_path / "ship"
    )
    assert q.shape == (len(mesh.nodes), 3)
    assert target.shape == (len(mesh.nodes), 4)
    assert np.isfinite(target).all() and np.all(target[:, -1] >= 0)
    info = json.loads((tmp_path / "ship" / "provenance.json").read_text())
    assert info["force_equilibrium_relative"] < 2e-4
    assert info["moment_equilibrium_relative"] < 2e-4
    assert info["production_approved"] is False
