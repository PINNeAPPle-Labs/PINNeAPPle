"""The AirfRANS pack index and one case's arrays, on a synthetic export written in the test.

The real split is 1.2 GB of VTPs, so the suite builds two cases of a handful of points in the published layout and
reads them back. What is checked is the contract the reader enforces: the index and each case's metadata have to agree,
the scored fields have to be declared, and nothing is opened until a case is asked for.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from pinneapple_arena.aiphysics.airfrans import (
    INPUTS,
    SCALARS,
    SCORED_FIELDS,
    AirfoilPack,
    PackError,
    airfoil_parameters,
    load_case,
    read_pack,
)

pyvista = pytest.importorskip("pyvista", reason="the pack's case meshes are VTP, read through pyvista")

FIELDS = SCORED_FIELDS + ("sdf", "surface")


def _mesh(nodes: int) -> pyvista.PolyData:
    points = np.stack([np.linspace(-1.0, 2.0, nodes), np.linspace(-0.5, 0.5, nodes), np.full(nodes, 0.5)], axis=1)
    mesh = pyvista.PolyData(points)
    mesh.point_data["pressure"] = np.linspace(-1000.0, 500.0, nodes)
    mesh.point_data["Ux"] = np.linspace(-5.0, 50.0, nodes)
    mesh.point_data["Uy"] = np.linspace(-1.0, 1.0, nodes)
    mesh.point_data["nu_t"] = np.linspace(0.0, 0.02, nodes)
    mesh.point_data["sdf"] = np.linspace(0.0, 1.5, nodes)
    surface = np.zeros(nodes)
    surface[[0, -1]] = 1.0
    mesh.point_data["surface"] = surface
    return mesh


def write_pack(root: Path, *, cases=(("caseA", 11.319, 2.4e6, 20), ("caseB", -3.563, 3.8e6, 24))) -> Path:
    pack = root / "scarce-train-v1"
    rows = []
    for name, aoa, re_, nodes in cases:
        case_dir = pack / "cases" / name
        case_dir.mkdir(parents=True)
        _mesh(nodes).save(case_dir / "case_data.vtp")
        airfoil = f"airFoil2D_SST_{36.5 + nodes}_{aoa}_{3.9}_{5.4}_{1.0}_{16.2}"
        (case_dir / "case_meta.yml").write_text(
            "kind: rescale-case\nglobal_values:\n"
            f"  AoA: {aoa}\n  Re: {re_}\n  airfoil: {airfoil}\n  Cl: 0.5\n  Cd: 0.02\n"
            "mesh:\n  fields:\n" + "".join(f"  - {field}\n" for field in FIELDS)
            + f"  num_points: {nodes}\n  num_cells: {nodes}\n")
        rows.append({"case_path": f"cases/{name}", "AoA": aoa, "Re": re_, "airfoil": airfoil, "Cl": 0.5, "Cd": 0.02})
    with (pack / "training.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_path", "AoA", "Re", "airfoil", "Cl", "Cd"])
        writer.writeheader()
        writer.writerows(rows)
    return pack


def test_airfoil_parameters_returns_the_numbers_and_names_nothing():
    parameters = airfoil_parameters("airFoil2D_SST_36.622_11.319_3.941_5.424_1.0_16.283")
    assert parameters == (36.622, 11.319, 3.941, 5.424, 1.0, 16.283)
    assert parameters[1] == pytest.approx(11.319), "the second value is the angle of attack"
    assert airfoil_parameters("airFoil2D_SST_58.831_-3.563_2.815_4.916_10.078") == (58.831, -3.563, 2.815, 4.916,
                                                                                    10.078)
    with pytest.raises(PackError, match="no numeric parameters"):
        airfoil_parameters("airFoil2D_SST")


def test_the_parameter_count_is_not_fixed_across_the_split(tmp_path):
    # the real split has 111 names with six values and 89 with five; the reader keeps the two lengths as published
    assert len(airfoil_parameters("airFoil2D_SST_36.622_11.319_3.941_5.424_1.0_16.283")) == 6
    assert len(airfoil_parameters("airFoil2D_SST_58.831_-3.563_2.815_4.916_10.078")) == 5


def test_read_pack_indexes_the_split_without_opening_a_mesh(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    assert isinstance(pack, AirfoilPack) and len(pack) == 2
    assert pack.fields == FIELDS
    assert pack.case_ids == ("caseA", "caseB")
    assert pack.case("caseA").inputs == {"AoA": 11.319, "Re": 2.4e6}
    assert pack.case("caseA").scalars == {"Cl": 0.5, "Cd": 0.02}
    assert pack.case("caseA").n_points == 20
    assert pack.inputs_matrix().shape == (2, 2)
    assert pack.scalars_matrix().shape == (2, 2)
    assert pack.as_dict()["publishes_scalars"] is True
    assert pack.as_dict()["n_points_range"] == [20, 24]
    with pytest.raises(KeyError, match="is not in this pack"):
        pack.case("nope")


def test_read_pack_refuses_a_case_whose_metadata_disagrees_with_the_index(tmp_path):
    pack_dir = write_pack(tmp_path)
    meta = pack_dir / "cases" / "caseA" / "case_meta.yml"
    meta.write_text(meta.read_text().replace("AoA: 11.319", "AoA: 9.999"))
    with pytest.raises(PackError, match="training.csv says AoA"):
        read_pack(pack_dir)


def test_read_pack_refuses_a_case_that_does_not_declare_the_scored_fields(tmp_path):
    pack_dir = write_pack(tmp_path)
    meta = pack_dir / "cases" / "caseA" / "case_meta.yml"
    meta.write_text(meta.read_text().replace("  - nu_t\n", ""))
    with pytest.raises(PackError, match=r"missing \['nu_t'\]"):
        read_pack(pack_dir)


def test_a_directory_without_an_index_is_not_a_pack(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(PackError, match="has no training.csv"):
        read_pack(tmp_path / "empty")


def test_load_case_returns_every_array_and_checks_the_point_count(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    case = load_case(pack, "caseA")
    assert case.points.shape == (20, 3)
    assert set(case.fields) == set(FIELDS)
    assert case.scored["pressure"].shape == (20,)
    assert case.surface_mask.sum() == 2
    assert case.as_dict()["points"] == (20, 3)

    meta = tmp_path / "scarce-train-v1" / "cases" / "caseA" / "case_meta.yml"
    meta.write_text(meta.read_text().replace("num_points: 20", "num_points: 21"))
    with pytest.raises(PackError, match="says 21 points and the mesh has 20"):
        load_case(read_pack(tmp_path / "scarce-train-v1", ), "caseA")


def test_the_module_names_the_three_accepted_ids_and_the_two_inputs():
    from pinneapple_arena.aiphysics.airfrans import BENCHMARK_IDS
    from pinneapple_arena.aiphysics.problems import BENCHMARKS

    assert BENCHMARK_IDS == ("airfrans-scarce", "airfrans-aoa", "airfrans-reynolds")
    for name in BENCHMARK_IDS:
        assert name in BENCHMARKS
    assert INPUTS == ("AoA", "Re") and SCALARS == ("Cl", "Cd")
    assert "pressure" in SCORED_FIELDS and "sdf" not in SCORED_FIELDS
