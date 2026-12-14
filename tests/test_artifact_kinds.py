"""The container carries every type a study is made of, not only the solved result."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_core.artifact import KINDS, Artifact, IntegrityError, load, save
from pinneapple_core.mesh import Mesh
from pinneapple_data.schema import AxisSpec, Field, Physics, PhysicsDataBundle
from pinneapple_physics.physical_problem import PhysicalProblem

POINTS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
CELLS = np.array([[0, 1, 2]])


class Shape:
    """What a geometry looks like from here: coordinates and named regions."""

    name = "plate"
    units = {"coordinates": "m"}

    def __init__(self) -> None:
        self.points = POINTS
        self.regions = {"inlet": [0, 1], "wall": [2]}


def problem() -> PhysicalProblem:
    return PhysicalProblem(name="heat", coords=("x", "y"), fields=("T",))


def bundle() -> PhysicsDataBundle:
    u = np.linspace(0.0, 1.0, 12).reshape(3, 4)
    return PhysicsDataBundle.from_arrays(
        arrays={"field:u": u, "axis:t": np.linspace(0.0, 1.0, 3), "axis:x": np.linspace(0.0, 1.0, 4)},
        fields=[Field.from_array("u", u, unit="m/s", axes=("t", "x"))],
        axes=[AxisSpec("t", "s"), AxisSpec("x", "m")],
        physics=Physics(governing="u_t + c u_x = 0", symbols={"u": "velocity"}),
        source="unit test", license="CC0-1.0", citation="none, synthetic", title="a wave", kind="synthetic",
    )


class Twin:
    name = "hx201"
    parts = ("art-geometry", "art-mesh", "art-model")

    def to_dict(self) -> dict:
        return {"name": self.name, "parts": list(self.parts)}


# -- the kinds ---------------------------------------------------------------
def test_the_container_names_every_type_a_study_is_made_of():
    assert set(KINDS) == {"solution", "model", "geometry", "mesh", "problem", "dataset", "twin", "report"}


# -- each constructor --------------------------------------------------------
def test_a_mesh_round_trips_its_points_and_its_connectivity(tmp_path):
    path = save(Artifact.from_mesh(Mesh(POINTS, CELLS), title="tri"), tmp_path / "m.ppx")
    back = load(path)
    assert back.meta["kind"] == "mesh"
    assert np.array_equal(back.arrays["points"], POINTS)
    assert np.array_equal(back.arrays["cells"], CELLS)
    assert back.config["n_cells"] == 1
    assert back.config["dim"] == 2


def test_a_geometry_round_trips_its_coordinates_and_its_regions(tmp_path):
    path = save(Artifact.from_geometry(Shape()), tmp_path / "g.ppx")
    back = load(path)
    assert back.meta["kind"] == "geometry"
    assert np.array_equal(back.arrays["points"], POINTS)
    assert back.config["regions"] == {"inlet": [0, 1], "wall": [2]}


def test_a_problem_round_trips_its_specification(tmp_path):
    path = save(Artifact.from_problem(problem()), tmp_path / "p.ppx")
    back = load(path)
    assert back.meta["kind"] == "problem"
    assert back.problem["name"] == "heat"
    assert back.config["fields"] == ["T"]
    assert back.config["coords"] == ["x", "y"]


def test_a_dataset_round_trips_its_arrays(tmp_path):
    source = bundle()
    path = save(Artifact.from_dataset(source), tmp_path / "d.ppx")
    back = load(path)
    assert back.meta["kind"] == "dataset"
    assert np.array_equal(back.arrays["field:u"], source.arrays["field:u"])
    assert back.datasets, "the manifest travels with the arrays"
    assert back.datasets[0]["title"] == "a wave"


def test_a_twin_names_its_parts_by_id_rather_than_copying_them(tmp_path):
    path = save(Artifact.from_twin(Twin()), tmp_path / "t.ppx")
    back = load(path)
    assert back.meta["kind"] == "twin"
    assert [part["id"] for part in back.datasets] == ["art-geometry", "art-mesh", "art-model"]
    assert all(part["role"] == "part" for part in back.datasets)


def test_a_report_is_carried_as_bytes_so_it_cannot_change_under_the_registry(tmp_path):
    path = save(Artifact.from_report(b"%PDF-1.4 a report", name="report.pdf"), tmp_path / "r.ppx")
    back = load(path)
    assert back.meta["kind"] == "report"
    assert back.files["report.pdf"] == b"%PDF-1.4 a report"


def test_a_report_can_be_stored_from_a_file(tmp_path):
    source = tmp_path / "study.pdf"
    source.write_bytes(b"%PDF-1.4 from disk")
    back = load(save(Artifact.from_report(source), tmp_path / "r.ppx"))
    assert back.files["study.pdf"] == b"%PDF-1.4 from disk"


def test_a_report_from_text_is_stored_as_utf8(tmp_path):
    back = load(save(Artifact.from_report(text="# a markdown report", name="r.md"), tmp_path / "r.ppx"))
    assert back.files["r.md"] == b"# a markdown report"


def test_a_string_is_read_as_a_path_and_never_as_content():
    with pytest.raises(FileNotFoundError, match="is not a file"):
        Artifact.from_report("# a markdown report")


# -- the refusals ------------------------------------------------------------
def test_an_altered_file_member_is_refused_on_load(tmp_path):
    import zipfile

    path = save(Artifact.from_report(b"%PDF original", name="r.pdf"), tmp_path / "r.ppx")
    with zipfile.ZipFile(path, "a") as package:
        package.writestr("files/r.pdf", b"%PDF tampered")
    with pytest.raises(IntegrityError):
        load(path)


def test_a_geometry_with_no_coordinates_is_refused():
    class Nothing:
        pass

    with pytest.raises(TypeError, match="no points or vertices"):
        Artifact.from_geometry(Nothing())


def test_a_surface_mesh_is_refused_by_the_mesh_constructor_and_pointed_at_the_geometry_one():
    class Surface:
        vertices = POINTS
        faces = CELLS

    with pytest.raises(TypeError, match="from_geometry"):
        Artifact.from_mesh(Surface())


def test_something_the_container_does_not_know_is_refused_with_the_list():
    with pytest.raises(TypeError, match="a mesh, a geometry"):
        save(object(), "/tmp/never.ppx")


def test_a_report_path_that_is_not_a_file_is_refused():
    with pytest.raises(FileNotFoundError, match="is not a file"):
        Artifact.from_report("/tmp/definitely-not-a-report.pdf")


# -- dispatch ----------------------------------------------------------------
def test_save_dispatches_a_mesh_without_naming_the_constructor(tmp_path):
    assert load(save(Mesh(POINTS, CELLS), tmp_path / "m.ppx")).meta["kind"] == "mesh"


def test_save_dispatches_a_geometry_without_naming_the_constructor(tmp_path):
    assert load(save(Shape(), tmp_path / "g.ppx")).meta["kind"] == "geometry"


def test_save_dispatches_a_specification_without_naming_the_constructor(tmp_path):
    back = load(save(problem(), tmp_path / "p.ppx"))
    assert back.meta["kind"] == "problem"
    assert back.problem["name"] == "heat"


def test_save_dispatches_a_report_path_without_naming_the_constructor(tmp_path):
    source = tmp_path / "study.pdf"
    source.write_bytes(b"%PDF dispatch")
    assert load(save(source, tmp_path / "r.ppx")).meta["kind"] == "report"


def test_every_kind_survives_the_round_trip_with_its_own_name(tmp_path):
    artifacts = {
        "mesh": Artifact.from_mesh(Mesh(POINTS, CELLS)),
        "geometry": Artifact.from_geometry(Shape()),
        "problem": Artifact.from_problem(problem()),
        "dataset": Artifact.from_dataset(bundle()),
        "twin": Artifact.from_twin(Twin()),
        "report": Artifact.from_report(b"bytes", name="r.bin"),
    }
    for kind, artifact in artifacts.items():
        back = load(save(artifact, tmp_path / f"{kind}.ppx"))
        assert back.meta["kind"] == kind
