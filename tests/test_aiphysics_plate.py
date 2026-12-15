"""The plate pack, the calibrated peak formula and the fitted field basis, on a pack the test builds itself.

The real D1 pack is 154 MB of VTUs, so the suite writes three small cases whose field is Kirsch's solution scaled to a
known peak: the model has to recover a field it was given the shape of, the formula is checked at the two limits that
can be computed by hand, and the two things the module refuses (a moved hole, an index without the seven inputs) are
refused in a test rather than in production.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from pinneapple_arena.aiphysics.plate import (
    INPUTS,
    SCALARS,
    SCORED_FIELD,
    PackError,
    PlateStressModel,
    basis,
    howland_kt,
    kirsch_principal_max,
    read_pack,
)

pyvista = pytest.importorskip("pyvista", reason="the packs ship VTU meshes, read through pyvista")

CASES = (("caseA", 60.0), ("caseB", 120.0), ("caseC", 180.0))     # d in mm, W = 300


def _points(n_radial: int = 12, n_theta: int = 24) -> np.ndarray:
    radii = np.linspace(80.0, 400.0, n_radial)
    theta = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    grid_r, grid_t = np.meshgrid(radii, theta)
    y = (grid_r * np.sin(grid_t)).reshape(-1)
    z = (grid_r * np.cos(grid_t)).reshape(-1)
    return np.stack([np.zeros_like(y), y, z], axis=1)


def write_pack(root: Path) -> Path:
    pack = root / "plate-nafems-d1-train-v1"
    rows = []
    points = _points()
    for name, diameter in CASES:
        case_dir = pack / "cases" / name
        case_dir.mkdir(parents=True)
        sigma_net = 100000.0 / ((300.0 - diameter) * 5.0)
        peak = 2.0 * sigma_net                                  # a known peak: the test's own construction
        field = kirsch_principal_max(points[:, 1], points[:, 2], diameter / 2) * (peak / 3.0)
        mesh = pyvista.UnstructuredGrid()
        mesh.points = points
        mesh.point_data[SCORED_FIELD] = field
        mesh.save(case_dir / f"{name}.vtu")
        (case_dir / "case_meta.yml").write_text(
            "fields:\n" + "".join(f"- {field}\n" for field in (SCORED_FIELD, "S_Mises"))
            + f"num_points: {points.shape[0]}\n")
        rows.append({"case_path": f"cases/{name}", "d_mm": diameter, "t_mm": 5.0, "L_mm": 600.0, "W_mm": 300.0,
                     "offset_w_mm": 0.0, "offset_z_mm": 0.0, "F_N": 100000.0, "peak_S1_MPa": peak,
                     "Ktn_measured": 2.0, "split": "train"})
    with (pack / "training.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return pack


def test_read_pack_indexes_the_split(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    assert len(pack) == 3 and pack.field_name == SCORED_FIELD
    assert pack.case("caseA").inputs == {"d_mm": 60.0, "t_mm": 5.0, "L_mm": 600.0, "W_mm": 300.0,
                                         "offset_w_mm": 0.0, "offset_z_mm": 0.0, "F_N": 100000.0}
    assert pack.case("caseA").scalars["peak_S1_MPa"] > 0
    assert np.allclose(pack.ratios(), [0.2, 0.4, 0.6])
    assert pack.as_dict()["all_centred"] is True
    assert pack.as_dict()["n_points_range"] == [288, 288]


def test_read_pack_refuses_an_index_without_the_seven_inputs(tmp_path):
    pack_dir = write_pack(tmp_path)
    rows = list(csv.DictReader((pack_dir / "training.csv").open()))
    for row in rows:
        row.pop("offset_z_mm")
    with (pack_dir / "training.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(PackError, match="all seven inputs"):
        read_pack(pack_dir)


def test_the_formula_has_the_two_limits_that_can_be_checked_by_hand():
    assert howland_kt(0.0) == pytest.approx(3.0), "an infinite plate concentrates three times"
    stress = kirsch_principal_max(np.array([1.0]), np.array([0.0]), a=1.0)     # at the hole, on the load's flank
    assert stress[0] == pytest.approx(3.0), "Kirsch gives 3 sigma at theta = 90 degrees on the hole"
    far = kirsch_principal_max(np.array([1000.0]), np.array([0.0]), a=1.0)
    assert far[0] == pytest.approx(1.0, rel=1e-3), "far from the hole the remote stress is all there is"


def test_the_basis_has_the_far_field_constant_and_the_expected_width():
    design = basis(np.array([0.0, 10.0]), np.array([100.0, 10.0]), a=5.0)
    assert design.shape == (2, 10), "1 constant + three powers x (1, cos, sin)"
    assert design[0, 0] == 1.0
    assert design[1, 0] == 1.0, "the constant is the far field, not the hole"


def test_fit_recovers_a_field_it_was_given_the_shape_of(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    model = PlateStressModel.fit(pack)
    assert model.coefficients.shape[0] == 3, "a quadratic in d/W"
    points = _points()
    field, peak, kt = model.predict(d_mm=90.0, t_mm=5.0, W_mm=300.0, F_N=100000.0, points=points)
    sigma_net = 100000.0 / ((300.0 - 90.0) * 5.0)
    assert peak == pytest.approx(model.calibration * howland_kt(0.3) * sigma_net, rel=1e-9)
    assert kt == pytest.approx(peak / sigma_net, rel=1e-9)
    assert field.shape == (points.shape[0],)
    assert np.isfinite(field).all()


def test_leave_one_out_reports_a_field_error_and_a_peak_error_per_case(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    model = PlateStressModel.fit(pack, degree=1)   # three cases leave two out: one constant and one slope are identified
    loo = model.leave_one_out(pack)
    assert loo["n_cases"] == 3
    assert loo["field_r2_mean"] is not None
    assert all("peak_error_pct" in row for row in loo["per_case"])
    assert all(row["peak_measured"] is not None for row in loo["per_case"])


def test_a_moved_hole_is_refused_rather_than_centred(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    model = PlateStressModel.fit(pack)
    with pytest.raises(PackError, match="centred hole"):
        model.predict(d_mm=90.0, t_mm=5.0, W_mm=300.0, F_N=100000.0, points=_points(), offset_w_mm=10.0)


def test_save_and_load_round_trip(tmp_path):
    pack = read_pack(write_pack(tmp_path))
    model = PlateStressModel.fit(pack)
    path = model.save(tmp_path / "plate.npz")
    again = PlateStressModel.load(path)
    assert again.calibration == pytest.approx(model.calibration)
    assert np.allclose(again.coefficients, model.coefficients)
    points = _points()
    first, peak_a, _ = model.predict(d_mm=90.0, t_mm=5.0, W_mm=300.0, F_N=100000.0, points=points)
    second, peak_b, _ = again.predict(d_mm=90.0, t_mm=5.0, W_mm=300.0, F_N=100000.0, points=points)
    assert np.allclose(first, second) and peak_a == pytest.approx(peak_b)


def test_the_module_names_the_six_ids_and_the_two_scalars():
    from pinneapple_arena.aiphysics.plate import BENCHMARK_IDS
    from pinneapple_arena.aiphysics.problems import BENCHMARKS

    for name in BENCHMARK_IDS:
        assert name in BENCHMARKS
    assert SCALARS == ("peak_S1_MPa", "Ktn_measured")
    assert INPUTS[0] == "d_mm" and INPUTS[-1] == "F_N"
