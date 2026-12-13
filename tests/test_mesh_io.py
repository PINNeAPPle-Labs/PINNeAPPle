"""Reading a mesh from the formats people send, and judging whether it is fit to solve on."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_core.mesh import Mesh
from pinneapple_core.mesh_io import (
    CELLS,
    FORMATS,
    check,
    convert,
    formats,
    quality,
    read,
    readable,
    unavailable,
    write,
)

SQUARE_POINTS = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
SQUARE_CELLS = np.array([[0, 1, 2], [0, 2, 3]])


def _square() -> Mesh:
    return Mesh(SQUARE_POINTS, SQUARE_CELLS)


# -- what can be read --------------------------------------------------------
def test_the_formats_are_measured_not_declared():
    found = formats()
    assert set(found) == set(FORMATS)
    for name, info in found.items():
        assert info["available"] is (info["reason"] == ""), f"{name} reports a reason and availability that disagree"


def test_every_format_is_either_readable_or_named_as_unavailable():
    assert set(readable() + unavailable()) == set(formats())
    assert not set(readable()) & set(unavailable())


def test_the_formats_the_program_names_are_all_here():
    assert {"vtu", "cgns", "exodus", "msh", "stl"} <= set(FORMATS)


def test_each_format_says_what_it_holds():
    assert formats()["stl"]["holds"] == "surface"
    assert formats()["cgns"]["holds"] == "volume"


# -- reading and writing -----------------------------------------------------
@pytest.mark.parametrize("name", ["vtu", "vtk", "msh"])
def test_a_mesh_survives_a_roundtrip_through_a_volume_format(tmp_path, name):
    extension = FORMATS[name][0]
    path = write(_square(), tmp_path / f"square{extension}")
    assert path.exists() and path.stat().st_size > 0
    back = read(path)
    assert isinstance(back, Mesh)
    assert back.points.shape == (4, 2)
    assert back.cells.shape == (2, 3)


def test_a_mesh_converts_between_two_formats(tmp_path):
    source = write(_square(), tmp_path / "square.vtu")
    target = convert(source, tmp_path / "square.msh")
    assert target.exists()
    assert isinstance(read(target), Mesh)


def test_a_surface_in_space_stays_a_surface(tmp_path):
    from pinneapple_design.geometry import MeshData

    surface = MeshData(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]), np.array([[0, 1, 2]]))
    path = write(surface, tmp_path / "surface.stl")
    assert isinstance(read(path), MeshData)


def test_a_planar_mesh_read_back_is_still_a_mesh_not_a_surface(tmp_path):
    # VTU insists on three components and pads a planar mesh with z = 0; the type must not change
    path = write(_square(), tmp_path / "square.vtu")
    back = read(path)
    assert isinstance(back, Mesh)
    assert back.points.shape[1] == 2


def test_reading_a_missing_file_says_so():
    with pytest.raises(FileNotFoundError, match="does not exist"):
        read("/tmp/definitely-not-a-mesh-here.vtu")


def test_reading_an_unknown_extension_names_the_formats_it_knows():
    with pytest.raises(ValueError, match="is not a format this module knows"):
        read("/tmp/mesh.xyz")


def test_writing_an_unknown_extension_is_refused():
    with pytest.raises(ValueError, match="is not a format this module writes"):
        write(_square(), "/tmp/mesh.xyz")


# -- quality -----------------------------------------------------------------
def test_the_quality_of_a_square_mesh_is_the_square():
    report = quality(SQUARE_POINTS, SQUARE_CELLS)
    assert report["cells"] == 2.0
    assert report["points"] == 4.0
    assert report["measure_total"] == pytest.approx(1.0)
    assert report["measure_min"] == pytest.approx(0.5)
    assert report["degenerate"] == 0.0


def test_a_known_bad_mesh_is_reported_degenerate():
    """The check is only worth having if it fails on a mesh that is wrong, so here is one."""
    points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1e-14], [5.0, 5.0]])
    cells = np.array([[0, 1, 2], [0, 1, 3]])  # the first triangle is a sliver with no area
    report = quality(points, cells)
    assert report["degenerate"] == 1.0
    assert report["measure_min"] < 1e-12
    assert report["aspect_max"] > 1e12


def test_the_check_names_the_degenerate_cell():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1e-14], [5.0, 5.0]])
    cells = np.array([[0, 1, 2], [0, 1, 3]])
    problems = check(points, cells)
    assert len(problems) == 1
    assert "1 cell(s) have no area" in problems[0]


def test_a_good_mesh_passes_the_check():
    assert check(SQUARE_POINTS, SQUARE_CELLS) == []


def test_a_cell_referring_to_a_point_that_does_not_exist_is_reported():
    problems = check(SQUARE_POINTS, np.array([[0, 1, 9]]))
    assert len(problems) == 1
    assert "refers to point 9" in problems[0]


def test_a_negative_point_index_is_reported():
    problems = check(SQUARE_POINTS, np.array([[0, 1, -1]]))
    assert any("negative point index" in p for p in problems)


def test_a_cell_that_repeats_a_vertex_is_reported():
    problems = check(SQUARE_POINTS, np.array([[0, 1, 1]]))
    assert any("repeat a vertex" in p for p in problems)


def test_a_point_no_cell_uses_is_reported():
    points = np.vstack([SQUARE_POINTS, [[9.0, 9.0]]])
    problems = check(points, SQUARE_CELLS)
    assert any("not used by any cell" in p for p in problems)


def test_a_mesh_with_no_cell_is_reported_rather_than_crashing():
    assert check(SQUARE_POINTS, np.zeros((0, 3), dtype=int)) == ["the mesh has no cell; a mesh with no cell cannot be solved on"]


def test_quality_refuses_an_empty_cell_array():
    with pytest.raises(ValueError, match="at least one cell"):
        quality(SQUARE_POINTS, np.zeros((0, 3), dtype=int))


def test_the_cell_types_the_module_measures_are_the_ones_it_documents():
    assert CELLS == {"line": 2, "triangle": 3, "quad": 4, "tetra": 4, "hexahedron": 8}


def test_a_tetrahedron_has_the_volume_its_coordinates_say():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    report = quality(points, np.array([[0, 1, 2, 3]]))
    assert report["measure_total"] == pytest.approx(1.0 / 6.0)


# -- the namespace -----------------------------------------------------------
def test_the_mesh_namespace_reaches_the_reader_and_the_check():
    import pinneapple as pp

    assert pp.mesh.formats()["vtu"]["available"] is True
    assert pp.mesh.check(SQUARE_POINTS, SQUARE_CELLS) == []
    assert pp.mesh.quality(SQUARE_POINTS, SQUARE_CELLS)["cells"] == 2.0
