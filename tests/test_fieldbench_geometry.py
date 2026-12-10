"""2-D geometry from a DXF: the outline, the shape descriptor, and the shape channels it puts in the design vector."""
import json

import numpy as np
import pytest

from pinneapple_arena.fieldbench import OpenDatasetError, OpenDatasetSpec
from pinneapple_arena.fieldbench.geometry import (
    DESCRIPTOR_NAMES,
    DRAWS_GEOMETRY,
    UnsupportedDxf,
    boundary_points,
    read_outline,
    shape_descriptor,
)


def _dxf(*entities: str) -> str:
    return "0\nSECTION\n2\nENTITIES\n" + "".join(entities) + "0\nENDSEC\n0\nEOF\n"


def _polyline(points, closed: bool = True) -> str:
    head = f"0\nLWPOLYLINE\n8\n0\n90\n{len(points)}\n70\n{1 if closed else 0}\n"
    return head + "".join(f"10\n{x}\n20\n{y}\n" for x, y in points)


def _circle(cx, cy, r) -> str:
    return f"0\nCIRCLE\n8\n0\n10\n{cx}\n20\n{cy}\n40\n{r}\n"


def _line(x1, y1, x2, y2) -> str:
    return f"0\nLINE\n8\n0\n10\n{x1}\n20\n{y1}\n11\n{x2}\n21\n{y2}\n"


SQUARE = _polyline([(0, 0), (2, 0), (2, 1), (0, 1), (0, 0)])


def test_a_polyline_and_a_circle_become_polylines(tmp_path):
    path = tmp_path / "shape.dxf"
    path.write_text(_dxf(SQUARE, _circle(1.0, 0.5, 0.25), _line(0, 0, 2, 1)))
    outline = read_outline(path)
    assert outline.n_polylines == 3
    assert outline.ignored == {}                          # structure tokens are not entities
    lengths = sorted(len(p) for p in outline.polylines)
    assert lengths[0] == 2                                # the line
    assert lengths[1] == 5                                # the polyline's own vertices
    assert lengths[2] > 5                                 # the circle, sampled


def test_the_descriptor_measures_the_shape_and_is_ordered():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "square.dxf"
        path.write_text(_dxf(SQUARE))
        outline = read_outline(path)
    descriptor = shape_descriptor(outline)
    assert list(descriptor) == list(DESCRIPTOR_NAMES)
    assert descriptor["bbox_width"] == pytest.approx(2.0)
    assert descriptor["bbox_height"] == pytest.approx(1.0)
    assert descriptor["perimeter"] == pytest.approx(6.0)   # closed: the last vertex repeats the first
    assert descriptor["area"] == pytest.approx(2.0)
    assert descriptor["compactness"] == pytest.approx(4 * np.pi * 2.0 / 36.0)
    assert descriptor["aspect"] == pytest.approx(2.0)
    assert descriptor["closed_share"] == pytest.approx(1.0)


def test_an_entity_that_draws_geometry_is_reported_not_dropped(tmp_path):
    path = tmp_path / "shape.dxf"
    path.write_text(_dxf(SQUARE, "0\nSPLINE\n8\n0\n10\n0\n20\n0\n", "0\nTEXT\n8\n0\n1\nhello\n"))
    outline = read_outline(path)
    assert outline.ignored == {"SPLINE": 1, "TEXT": 1}
    assert "SPLINE" in DRAWS_GEOMETRY
    assert "TEXT" not in DRAWS_GEOMETRY


def test_a_file_with_no_outline_raises_instead_of_returning_nothing(tmp_path):
    path = tmp_path / "empty.dxf"
    path.write_text(_dxf("0\nSPLINE\n8\n0\n10\n0\n20\n0\n"))
    with pytest.raises(UnsupportedDxf, match="no 2-D outline"):
        read_outline(path)


def test_boundary_points_are_spread_by_arc_length_in_the_unit_chord():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "square.dxf"
        path.write_text(_dxf(SQUARE))
        outline = read_outline(path)
    points = boundary_points(outline, 8)
    assert points.shape == (8, 2)
    assert points.min() == pytest.approx(0.0)
    assert points.max() == pytest.approx(1.0)
    raw = boundary_points(outline, 8, scale="raw")
    assert raw[:, 0].max() == pytest.approx(2.0)
    with pytest.raises(ValueError, match="scale"):
        boundary_points(outline, 8, scale="feet")
    with pytest.raises(ValueError, match="at least 3"):
        boundary_points(outline, 2)


# -- the geometry block of a dataset description --------------------------------------------------------------


def _dataset_with_geometry(tmp_path, *, dxf_body: str = SQUARE) -> OpenDatasetSpec:
    """Four cases, four geometries — one per partition, so the split has nothing to leak."""
    (tmp_path / "cases").mkdir(parents=True, exist_ok=True)
    (tmp_path / "geom").mkdir(parents=True, exist_ok=True)
    (tmp_path / "geom" / "g0.dxf").write_text(_dxf(dxf_body))
    for i, width in enumerate((3.0, 2.5, 1.5), start=1):
        (tmp_path / "geom" / f"g{i}.dxf").write_text(_dxf(_polyline([(0, 0), (width, 0), (width, 1.0), (0, 1.0),
                                                                    (0, 0)])))
    rng = np.random.default_rng(0)
    entries = []
    for i in range(4):
        xy = rng.uniform(0, 1, (20, 2))
        np.savez(tmp_path / "cases" / f"c{i}.npz", xy=xy, p=xy[:, 0] + i, u=xy[:, 1])
        entries.append({"id": f"c{i}", "geometry_id": f"g{i}", "path": f"cases/c{i}.npz",
                        "design": {"rpm": 1450.0 + 400 * i}})
    doc = {"schema": "pinneapple-open-dataset-v1", "name": "outlines", "format": "npz", "coordinates": "xy",
           "fields": {"pressure": "p", "velocity_x": "u"}, "design": ["rpm"],
           "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s"},
           "geometry": {"dxf": "geom/{geometry_id}.dxf"}, "cases": entries,
           "splits": {"train": ["c0", "c1"], "val": ["c2"], "test": ["c3"]}}
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return OpenDatasetSpec.load(path)


def test_the_geometry_block_adds_shape_channels_to_the_design_vector(tmp_path):
    spec = _dataset_with_geometry(tmp_path)
    names = spec.design_channel_names()
    assert names[0] == "rpm"
    assert len(names) == 1 + len(DESCRIPTOR_NAMES)
    sample = spec.read_case(spec.cases[0])
    assert sample.extra.shape == (sample.n_points, len(names))
    assert np.allclose(sample.extra[:, 0], 1450.0)                     # the declared parameter
    width = names.index("dxf_bbox_width")
    assert sample.extra[0, width] == pytest.approx(2.0)                # the square
    other = spec.read_case(spec.cases[1])
    assert other.extra[0, width] == pytest.approx(3.0)                 # the wider outline
    assert spec.manifest()["design_channels"] == names


def test_a_geometry_block_without_a_template_is_refused(tmp_path):
    spec = _dataset_with_geometry(tmp_path)
    doc = json.loads(spec.path.read_text())
    doc["geometry"] = {"dxf": "geom/one_shape.dxf"}
    spec.path.write_text(json.dumps(doc))
    with pytest.raises(OpenDatasetError, match="geometry_id"):
        OpenDatasetSpec.load(spec.path)


def test_a_missing_outline_names_the_geometry(tmp_path):
    spec = _dataset_with_geometry(tmp_path)
    (tmp_path / "geom" / "g1.dxf").unlink()
    with pytest.raises(OpenDatasetError, match="g1"):
        OpenDatasetSpec.load(spec.path)


def test_an_outline_read_incompletely_is_refused(tmp_path):
    with pytest.raises(OpenDatasetError, match="SPLINE"):
        _dataset_with_geometry(tmp_path, dxf_body=SQUARE + "0\nSPLINE\n8\n0\n10\n0\n20\n0\n")


def test_the_fingerprint_covers_the_outlines(tmp_path):
    spec = _dataset_with_geometry(tmp_path)
    first = spec.fingerprint()
    (tmp_path / "geom" / "g0.dxf").write_text(_dxf(_polyline([(0, 0), (1, 0), (1, 1), (0, 0)])))
    assert OpenDatasetSpec.load(spec.path).fingerprint() != first
