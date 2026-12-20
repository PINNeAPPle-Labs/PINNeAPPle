"""The perforated-plate dataset: independent variables, a sound mesh, and stresses checked against the literature."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pinneapple_arena.aiphysics.plate import howland_kt
from pinneapple_arena.fieldbench import FieldDataset
from pinneapple_simulation.pipelines import perforated_plate
from pinneapple_simulation.pipelines.perforated_plate import (
    HOLE_BOUNDS,
    NOMINAL_STRESS,
    PLATE_BOUNDS,
    build_perforated_plate_dataset,
    plate_mesh,
    sample_plates,
    solve_plate,
    split_plates,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "benchmark" / "perforated_plates_500"


def _round_hole(radius=0.15, width=0.1):
    hole = {"radius": radius, "x": 0.0, "y": 0.0, "second": 0.0, "fourth": 0.0, "rotation": 0.0}
    return {"width": width, "thickness": 0.01, "load_angle": 0.0, "holes": [hole]}


def _volumes(mesh):
    """Signed corner volumes: every one positive means no element is inverted."""
    p = mesh.nodes[mesh.elements]
    corners = [(0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6), (3, 0, 2, 7), (4, 7, 5, 0), (5, 4, 6, 1), (6, 5, 7, 2),
               (7, 6, 4, 3)]
    return np.stack([np.einsum("ij,ij->i", np.cross(p[:, b] - p[:, a], p[:, c] - p[:, a]), p[:, d] - p[:, a])
                     for a, b, c, d in corners])


def test_the_design_variables_are_independent_and_fill_their_range():
    designs = sample_plates(300, seed=1)
    x = np.array([[d[k] for k in PLATE_BOUNDS] + [d["holes"][0][k] for k in HOLE_BOUNDS] for d in designs])
    corr = np.corrcoef(x.T) - np.eye(x.shape[1])
    assert np.abs(corr).max() < 0.2
    lo, hi = np.array([*PLATE_BOUNDS.values(), *HOLE_BOUNDS.values()]).T
    assert (x >= lo).all() and (x <= hi).all()
    assert ((x.max(0) - x.min(0)) > 0.95 * (hi - lo)).all()
    assert [len(d["holes"]) for d in designs[:6]] == [1, 2, 3, 1, 2, 3]


def test_no_element_is_inverted_and_the_cells_are_joined():
    for design in sample_plates(60, seed=2):
        mesh = plate_mesh(design)
        assert _volumes(mesh).min() > 0
        assert len(np.unique(mesh.elements)) == len(mesh.nodes)
        assert np.ptp(mesh.nodes, axis=0) == pytest.approx(mesh.size)
        faces = mesh.boundary_faces()
        inside = mesh.nodes[faces].mean(1)
        cuts = [k * mesh.size[0] / len(design["holes"]) for k in range(1, len(design["holes"]))]
        assert not any(np.isclose(inside[:, 0], c, atol=1e-9).any() for c in cuts)     # no crack between two cells


def test_the_volume_is_that_of_a_plate_with_a_round_hole():
    mesh = plate_mesh(_round_hole())
    p = mesh.nodes[mesh.elements[:, :4]][..., :2]
    d1, d2 = p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]
    layers = len(np.unique(mesh.nodes[:, 2])) - 1
    area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum() / layers
    assert area == pytest.approx(0.24 * 0.1 - np.pi * 0.015 ** 2, rel=1e-3)


@pytest.mark.parametrize("radius", [0.10, 0.15, 0.20])
def test_the_stress_concentration_of_a_round_hole_is_howlands(radius):
    out = solve_plate(_round_hole(radius))
    ratio = 2 * radius
    at_hole = np.abs(np.hypot(out["points"][:, 0] - 0.12, out["points"][:, 1]) - radius * 0.1) < 1e-6
    peak = out["stress"][at_hole, 0].max()
    assert peak / (NOMINAL_STRESS / (1 - ratio)) == pytest.approx(float(howland_kt(ratio)), rel=0.05)
    assert out["force_balance"] < 1e-8


def test_a_small_campaign_round_trips_and_balances_the_hole_counts(tmp_path):
    summary = build_perforated_plate_dataset(30, str(tmp_path), seed=0, refine=0.5, max_nodes=500, verbose=False)
    assert summary["n_samples"] == 30 and not summary["failures"]
    data = FieldDataset.load(str(tmp_path / "perforated_plates.npz"))
    data.validate_grouped_splits()
    assert data[0].values.shape == (500, 4) and data[0].extra.shape == (500, 4)
    assert data.splits == split_plates(30, seed=0)
    for ids in data.splits.values():
        assert len({data[i].category for i in ids}) == 3
    for sample in data.samples:                                               # as they come back from the file
        assert sample.meta["units"] == {"coordinates": "-", "ux": "m", "uy": "m", "uz": "m", "von_mises": "Pa"}
        assert sample.meta["coordinate_unit"] == "m"
    x = np.concatenate([s.points[:, 0] * s.meta["coord_scale"] + s.meta["coord_shift"][0] for s in data.samples])
    assert [x.min(), x.max()] == pytest.approx([0.0, 0.24], abs=1e-6)         # metres, the length of the plate


@pytest.mark.parametrize("n", [30, 31, 32, 33, 60, 500])
def test_no_split_is_empty_or_misses_a_hole_count(n):
    for seed in range(50):
        splits = split_plates(n, seed)
        assert sorted(i for ids in splits.values() for i in ids) == [f"plate{i:04d}" for i in range(n)]
        for ids in splits.values():
            assert {int(i[5:]) % 3 for i in ids} == {0, 1, 2}


def test_failed_designs_that_empty_a_split_stop_the_campaign(tmp_path, monkeypatch):
    lost = [int(i[5:]) for i in split_plates(30)["val"]]
    angles = {sample_plates(30)[i]["load_angle"] for i in lost}
    solve = perforated_plate.solve_plate

    def fails_on_val(design, refine):
        if design["load_angle"] in angles:
            raise ArithmeticError("singular")
        return solve(design, refine)

    monkeypatch.setattr(perforated_plate, "solve_plate", fails_on_val)
    with pytest.raises(RuntimeError, match="left in val"):
        build_perforated_plate_dataset(30, str(tmp_path), refine=0.25, max_nodes=100, verbose=False)
    assert not list(tmp_path.iterdir())


def test_the_benchmark_script_reuses_only_results_of_the_same_run(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("perforated_plates", ROOT / "benchmarks" / "perforated_plates.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    trained = []

    def no_training(row, data, seed, config):
        trained.append(config)
        return {"model": row["name"], "seed": seed, "config": config, "params_m": 0.1, "train_seconds": 1.0,
                "scores": dict.fromkeys(("stress", "peak_stress", "displacement"), [0.1, 0.2, 0.3])}

    def call(device="cpu", epochs="1"):
        before = len(trained)
        script.main([str(tmp_path), "--models", "pointnet", "--seeds", "0", "--designs", "30", "--epochs", epochs,
                     "--device", device])
        return len(trained) - before

    monkeypatch.setattr(script, "run", no_training)
    build_perforated_plate_dataset(30, str(tmp_path), refine=0.25, max_nodes=100, verbose=False)
    assert call() == 1 and call() == 0                                        # the second call reuses the result
    assert call(device="cuda") == 1 and call(epochs="2") == 1
    path = tmp_path / "perforated_plates.npz"
    data = FieldDataset.load(str(path))
    data.splits = split_plates(30, seed=1)
    data.save(str(path))                                                      # as many plates, another split
    assert call() == 1 and call() == 0
    record = next((tmp_path / "results").glob("*.json"))
    result = json.loads(record.read_text(encoding="utf-8"))
    assert script.cached(record, result["config"], "pointnet", 0) == result
    assert script.cached(record, {**result["config"], "device": "other"}, "pointnet", 0) is None


def test_the_generator_gives_the_designs_and_the_split_of_the_committed_benchmark():
    campaign = json.loads((BENCHMARK / "campaign.json").read_text(encoding="utf-8"))
    assert split_plates(500) == campaign["splits"]
    assert [len(v) for v in campaign["splits"].values()] == [398, 51, 51]
    for made, kept in zip(sample_plates(500), campaign["designs"], strict=True):
        assert {k: made[k] for k in PLATE_BOUNDS} == pytest.approx({k: kept[k] for k in PLATE_BOUNDS}, rel=1e-12)
        for a, b in zip(made["holes"], kept["holes"], strict=True):
            assert a == pytest.approx(b, rel=1e-12)
