"""The Mixing Tank pack, the POD-ROM fitted on it, and the guards the platform's instruction file asks for.

Everything here runs on a synthetic pack written in the test, so the suite needs no download and no GPU: three
proportions, four frames, twelve nodes, and a field built the way the real one behaves -- bounded by the two fluids,
linear in the proportion, and with one void node that never changes.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from pinneapple_arena.aiphysics.mixingtank import (
    HEAVY_DENSITY,
    LIGHT_DENSITY,
    CasePack,
    MixingTankROM,
    PackError,
    apply_guards,
    read_pack,
    rel_l2,
    score,
)

pyvista = pytest.importorskip("pyvista", reason="the pack's case meshes are VTP, read through pyvista")

PROPORTIONS = (0.2, 0.5, 0.8)
FRAMES = (1.0, 3.0, 5.0, 7.0)
NODES = 12


def _mesh(nodes: int = NODES) -> pyvista.PolyData:
    points = np.stack([np.linspace(0.0, 1.0, nodes), np.zeros(nodes), np.linspace(0.0, 2.0, nodes)], axis=1)
    return pyvista.PolyData(points)


def _field(proportion: float, when: float) -> np.ndarray:
    """Bounded, linear in the proportion, oscillating in time, and void at node 3 in every case."""
    nodes = _mesh().points.shape[0]
    base = LIGHT_DENSITY + (HEAVY_DENSITY - LIGHT_DENSITY) * proportion * (0.5 + 0.5 * np.sin(when))
    values = np.full(nodes, base) + np.linspace(-20, 20, nodes)
    values = np.clip(values, LIGHT_DENSITY, HEAVY_DENSITY)
    values[3] = 0.0
    return values


def write_pack(root: Path, *, proportions=PROPORTIONS, frames=FRAMES) -> Path:
    pack = root / "synthetic-train-v1"
    rows = []
    for i, proportion in enumerate(proportions):
        for j, when in enumerate(frames):
            case = pack / "cases" / f"case{i}{j}_s{i}f{j}"
            case.mkdir(parents=True)
            mesh = _mesh()
            mesh.point_data["density"] = _field(proportion, when)
            mesh.save(case / "case_data.vtp")
            (case / "case_meta.yml").write_text(
                "kind: rescale-case\nglobal_values:\n"
                f"  mu: {proportion}\n  t: {when}\n"
                f"mesh:\n  fields:\n  - density\n  num_points: {NODES}\n")
            rows.append({"case_path": f"cases/{case.name}", "mu": str(proportion), "t": str(when)})
    with (pack / "training.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_path", "mu", "t"])
        writer.writeheader()
        writer.writerows(rows)
    return pack


def test_read_pack_returns_the_split_and_finds_the_void_node(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    assert isinstance(pack, CasePack)
    assert pack.n_cases == len(PROPORTIONS) * len(FRAMES)
    assert pack.n_nodes == NODES
    assert pack.proportions == PROPORTIONS
    assert pack.constant_nodes.tolist() == [3], "node 3 is void in every case"
    assert pack.fields[0, 3] == 0.0
    assert pack.inputs["t"].min() == FRAMES[0] and pack.inputs["t"].max() == FRAMES[-1]
    assert pack.fluid_nodes.size == NODES - 1
    assert "sha256" not in pack.as_dict()  # the record carries counts and ranges, not a digest it never took


def test_read_pack_refuses_a_row_that_disagrees_with_its_case(tmp_path):
    pack = write_pack(tmp_path)
    csv_path = pack / "training.csv"
    rows = list(csv.DictReader(csv_path.open()))
    rows[0]["mu"] = "0.9"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_path", "mu", "t"])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(PackError, match="case_meta.yml says"):
        read_pack(pack)


def test_read_pack_refuses_a_case_on_a_different_mesh(tmp_path):
    pack = write_pack(tmp_path)
    case = sorted((pack / "cases").iterdir())[0]
    other = _mesh(NODES + 1)
    other.point_data["density"] = np.full(NODES + 1, LIGHT_DENSITY)
    other.save(case / "case_data.vtp")
    with pytest.raises(PackError, match="not the shared sample"):
        read_pack(pack)
    with pytest.raises(PackError, match="do not share one node count"):
        read_pack(pack, check_geometry=False)


def test_fit_predict_and_the_registration_is_exact_on_a_grid_node(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    rom = MixingTankROM.fit(pack, energy=0.999)
    assert rom.modes >= 1 and 0.99 <= rom.explained <= 1.0
    index = pack.case_ids.index("case11_s1f1") if "case11_s1f1" in pack.case_ids else 0
    predicted = rom.predict(float(pack.inputs["mu"][index]), float(pack.inputs["t"][index]))
    truth = pack.fields[index]
    assert predicted.shape == truth.shape
    assert np.allclose(predicted[pack.constant_nodes], 0.0)
    # the registration passes through a training case: only the basis truncation is left
    assert np.linalg.norm(predicted - truth) / np.linalg.norm(truth) < 0.2


def test_covered_says_when_the_answer_is_an_interpolation(tmp_path):
    rom = MixingTankROM.fit(read_pack(write_pack(tmp_path)))
    assert rom.covered(0.5, 4.0)
    assert not rom.covered(0.5, 9.0), "a time past the last frame is not covered"
    assert not rom.covered(0.95, 4.0), "a proportion past the last grid point is not covered"
    outside = rom.predict(0.95, 4.0)
    assert np.isfinite(outside).all(), "an uncovered case is still answered, and clipped to the fluid range"


def test_guards_clip_to_the_fluid_range_and_restore_the_void_node():
    raw = np.array([999.0, 1000.0, 1100.0, 0.0, 1200.0])
    guarded, record = apply_guards(raw, constant_nodes=[3], constant_values=[0.0])
    assert guarded.tolist() == [1000.0, 1000.0, 1100.0, 0.0, 1150.0]
    assert record["clipped_low"] == 1 and record["clipped_high"] == 1, (
        "the void node sits below the fluid range and is restored, not counted as a clip")
    assert record["restored_nodes"] == [3]
    assert record["mean_before"] == pytest.approx(raw.mean())
    assert record["mean_after"] == pytest.approx(guarded.mean())


def test_score_matches_the_platform_definitions():
    reference = np.array([1.0, 1.0, 1.0, 1.0])
    truth = np.array([2.0, 2.0, 2.0, 4.0])
    assert rel_l2(truth, truth, reference) == pytest.approx(0.0)
    assert score(truth, truth, reference)["density_r2"] == pytest.approx(1.0)
    result = score(truth + 1.0, truth, reference)
    assert result["rel_l2_mean"] == pytest.approx(np.linalg.norm(np.ones(4)) / np.linalg.norm(truth - reference))
    assert result["density_r2"] < 1.0
    assert {"rel_l2_mean", "rel_l2_median", "rel_l2_p95", "rel_l2_max", "density_r2"} <= set(result)


def test_save_and_load_round_trip_and_the_points_travel(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    rom = MixingTankROM.fit(pack, energy=0.999)
    path = rom.save(tmp_path / "rom.npz")
    again = MixingTankROM.load(path)
    assert again.points is not None and again.points.shape == pack.points.shape
    assert np.allclose(again.predict(0.5, 4.0), rom.predict(0.5, 4.0))
    assert again.modes == rom.modes and again.explained == pytest.approx(rom.explained)


def test_leave_one_out_withholds_the_case_and_reports_both_errors(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    rom = MixingTankROM.fit(pack, energy=0.999)
    loo = rom.leave_one_out(pack)
    # a 3 x 4 grid has one interior proportion and two interior frames, so two cases can be withheld honestly
    assert loo["n_cases"] == (len(PROPORTIONS) - 2) * (len(FRAMES) - 2)
    assert loo["registration"]["rel_l2_mean"] >= loo["projection"]["rel_l2_mean"], (
        "withholding the case cannot beat fitting it")
    assert 0.0 <= loo["projection"]["density_r2"] <= 1.0
    assert loo["modes"] == rom.modes
