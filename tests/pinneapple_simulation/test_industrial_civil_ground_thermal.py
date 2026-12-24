"""Non-flight civilian ground thermal storage only."""

from __future__ import annotations

import numpy as np
import pytest

from examples.industrial_lpm import civil_ground_thermal as case
from examples.industrial_lpm import run

G = {"height_m": 4.0, "inner_radius_m": 1.0, "insulation_m": 0.2}
OPERATING = {"inside_k": 295.0, "outside_k": 320.0}


def test_ground_jacket_deck_and_closed_geometry(tmp_path):
    deck, mesh, tags = case.deck(G, OPERATING)
    assert len(mesh.cells) == 48 * 5 * 8
    assert np.all(mesh.volumes > 0)
    assert set(tags) == {"inside", "outside", "bottom", "top"}
    assert "TYPE=DC3D8" in deck and "*HEAT TRANSFER, STEADY STATE" in deck
    assert "*BOUNDARY" in deck and "11, 11, 295" in deck and "11, 11, 320" in deck
    exact = case.analytic(G, OPERATING, mesh.nodes)
    inner = np.unique(mesh.surface_faces[tags == "inside"])
    outer = np.unique(mesh.surface_faces[tags == "outside"])
    np.testing.assert_allclose(exact[inner], OPERATING["inside_k"], atol=1e-10)
    np.testing.assert_allclose(exact[outer], OPERATING["outside_k"], atol=1e-10)
    mesh.export(tmp_path)
    with np.load(tmp_path / "geometry.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["hex_cells"], mesh.cells)
    assert case.CASE_NAME in run.CASES


def test_ground_jacket_thermal_envelope_rejects_nonphysical_prediction():
    envelope = run.thermal_envelope(
        case.CASE_NAME, OPERATING, np.array([280.0, 320.0]), np.array([295.0, 320.0])
    )
    assert envelope["status"] == "failed"


def test_native_stationary_jacket(tmp_path):
    from pinneapple_simulation.external_solvers.calculix.runner import ccx_executable

    if not ccx_executable():
        pytest.skip("CalculiX runtime is not installed")
    pytest.importorskip("pinneapple_simulation.external_solvers.calculix.native")
    mesh, xyz, temp = case.simulate_native(G, OPERATING, tmp_path / "native")
    assert len(xyz) == len(mesh.nodes)
    assert np.max(np.abs(temp[:, 0] - case.analytic(G, OPERATING, xyz))) < 0.02 * (
        OPERATING["outside_k"] - OPERATING["inside_k"]
    )
