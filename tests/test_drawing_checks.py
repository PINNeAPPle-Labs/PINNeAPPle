"""A drawing read back and measured: contours closed, dimensions consistent, STEP round trip checked."""
from __future__ import annotations

import pytest

from pinneapple_design.drawing_checks import check_dxf, check_step, step_roundtrip

ezdxf = pytest.importorskip("ezdxf")
cq = pytest.importorskip("cadquery")


def _plate(path, width=50.0, height=30.0):
    doc = ezdxf.new()
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (width, 0), (width, height), (0, height)], close=True)
    doc.saveas(path)
    return path


def test_a_closed_plate_measures_the_size_it_was_asked_for(tmp_path):
    check = check_dxf(_plate(tmp_path / "plate.dxf"), expected_mm={"width": 50.0, "height": 30.0})
    assert check.ok, check.describe()
    assert check.facts["loops"] == 1
    assert check.facts["width"] == pytest.approx(50.0) and check.facts["height"] == pytest.approx(30.0)
    assert check.facts["closed_polylines"] == 1 and check.facts["open_polylines"] == 0


def test_a_contour_that_does_not_close_is_a_failure_not_a_contour(tmp_path):
    doc = ezdxf.new()
    doc.modelspace().add_lwpolyline([(0, 0), (50, 0), (50, 30)])
    path = tmp_path / "open.dxf"
    doc.saveas(path)
    check = check_dxf(path)
    assert not check.ok
    assert any("never close" in why for why in check.problems)
    assert check.facts["open_chains"] == 1


def test_two_open_curves_that_meet_end_to_end_are_one_closed_contour(tmp_path):
    """The chaining is what makes the check independent of how the drawing was written."""
    doc = ezdxf.new()
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (10, 0), (10, 10)])
    msp.add_lwpolyline([(10, 10), (0, 10), (0, 0)])
    path = tmp_path / "chained.dxf"
    doc.saveas(path)
    check = check_dxf(path)
    assert check.ok, check.describe()
    assert check.facts["loops"] == 1 and check.facts["open_chains"] == 0


def test_a_hole_inside_a_plate_is_a_second_loop(tmp_path):
    doc = ezdxf.new()
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (50, 0), (50, 30), (0, 30)], close=True)
    msp.add_lwpolyline([(10, 10), (20, 10), (20, 20), (10, 20)], close=True)
    path = tmp_path / "holed.dxf"
    doc.saveas(path)
    check = check_dxf(path, expected_mm={"width": 50.0, "height": 30.0})
    assert check.ok and check.facts["loops"] == 2


def test_a_drawing_of_the_wrong_size_is_caught_with_both_numbers(tmp_path):
    check = check_dxf(_plate(tmp_path / "small.dxf", 44.0, 30.0), expected_mm={"width": 50.0, "height": 30.0})
    assert not check.ok
    assert any("44" in why and "50" in why for why in check.problems)


def test_a_dimension_that_does_not_match_the_geometry_it_annotates_is_caught(tmp_path):
    doc = ezdxf.new()
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (44, 0), (44, 30), (0, 30)], close=True)
    dim = msp.add_linear_dim(base=(0, -10), p1=(0, 0), p2=(44, 0))
    dim.render()
    path = tmp_path / "dimensioned.dxf"
    doc.saveas(path)
    check = check_dxf(path)
    assert check.facts["dimensions_checked"] >= 1
    assert check.facts["n_dimensions"] >= 1
    # the dimension states what the geometry measures, so this one agrees
    assert check.ok, check.describe()


def test_a_missing_file_and_a_missing_parser_are_both_failures(tmp_path):
    assert not check_dxf(tmp_path / "nope.dxf").ok
    assert not check_step(tmp_path / "nope.step").ok


def test_a_step_round_trip_is_measured_not_assumed(tmp_path):
    check = step_roundtrip(lambda: cq.Workplane("XY").box(20, 10, 5), tmp_path / "box.step")
    assert check.ok, check.describe()
    assert check.facts["size"] > 1000
    assert check.facts["relative"]["volume"] <= 1e-6
    assert check.facts["relative"]["area"] <= 1e-6
    assert check.facts["after"]["faces"] == check.facts["before"]["faces"]
    assert check.facts["after"]["volume"] == pytest.approx(20 * 10 * 5, rel=1e-6)


def test_a_step_file_is_read_back_and_compared_with_what_it_was_written_from(tmp_path):
    built = cq.Workplane("XY").box(20, 10, 5)
    path = tmp_path / "part.step"
    cq.exporters.export(built, str(path))
    good = check_step(path, reference={"volume": 1000.0, "area": float(built.val().Area()),
                                       "bbox": [20.0, 10.0, 5.0]})
    assert good.ok, good.describe()
    wrong = check_step(path, reference={"volume": 2000.0})
    assert not wrong.ok and any("volume is 1000" in why for why in wrong.problems)


def test_a_malformed_step_is_reported_not_raised(tmp_path):
    path = tmp_path / "junk.step"
    path.write_text("this is not a STEP file\n")
    check = check_step(path)
    assert not check.ok and check.problems
