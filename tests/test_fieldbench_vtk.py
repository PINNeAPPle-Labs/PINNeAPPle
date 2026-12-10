"""Reading a real VTK file: the case a CFD export actually arrives in.

The reader itself is exercised against files written by pyvista, which is the same library that reads a solver's own
output, so a regression in the array-name handling or in the vector-field reshape fails here.
"""
import json

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from pinneapple_arena.fieldbench import OpenDatasetError, OpenDatasetSpec  # noqa: E402


def _write_grid(path, *, offset: float = 0.0, points: int = 64) -> None:
    eixo = np.linspace(0.0, 1.0, int(np.sqrt(points)))
    xx, yy = np.meshgrid(eixo, eixo)
    grade = pv.StructuredGrid(xx, yy, np.zeros_like(xx))
    grade["Pressure"] = (1e5 + offset) * (1.0 + grade.points[:, 0])
    grade["Velocity"] = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=-1) * 3.0
    path.parent.mkdir(parents=True, exist_ok=True)
    grade.save(str(path))


def _dataset(tmp_path) -> OpenDatasetSpec:
    casos = []
    for i, geometry in enumerate(("g0", "g1", "g2", "g3")):
        nome = f"cases/c{i}.vts"
        _write_grid(tmp_path / nome, offset=1000.0 * i)
        casos.append({"id": f"c{i}", "geometry_id": geometry, "path": nome,
                      "design": {"rpm": 1450.0 + 200.0 * i}})
    doc = {"schema": "pinneapple-open-dataset-v1", "name": "vtk-toy", "format": "vtk", "coordinates": None,
           "fields": {"pressao": "Pressure", "velocidade": "Velocity"}, "design": ["rpm"],
           "units": {"coordinates": "m", "pressao": "Pa", "velocidade": "m/s"},
           "cases": casos, "splits": {"train": ["c0", "c1"], "val": ["c2"], "test": ["c3"]}}
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return OpenDatasetSpec.load(path)


def test_a_vtk_case_is_read_with_its_vector_field(tmp_path):
    spec = _dataset(tmp_path)
    sample = spec.read_case(spec.cases[0])
    assert sample.n_points == 64
    assert sample.values.shape == (64, 4)                  # pressure (1) + velocity (3), stacked
    assert np.allclose(sample.values[:, 0], 1e5 * (1.0 + sample.points[:, 0]))
    assert sample.extra.shape == (64, 1)


def test_the_spec_builds_the_benchmark_dataset_from_vtk(tmp_path):
    spec = _dataset(tmp_path)
    dataset = spec.build()
    assert len(dataset) == 4
    assert sorted(dataset.splits) == ["test", "train", "val"]
    assert dataset.splits["test"] == ["c3"]


def test_a_field_that_is_not_in_the_file_names_the_ones_that_are(tmp_path):
    spec = _dataset(tmp_path)
    doc = json.loads(spec.path.read_text())
    doc["fields"] = {"pressao": "pressure"}                # the file has "Pressure"
    spec.path.write_text(json.dumps(doc))
    spec = OpenDatasetSpec.load(spec.path)
    with pytest.raises(OpenDatasetError, match="Pressure"):
        spec.read_case(spec.cases[0])


def test_without_pyvista_the_error_says_what_to_install(tmp_path, monkeypatch):
    import builtins

    spec = _dataset(tmp_path)                              # the file exists; only the reader is blinded
    original = builtins.__import__

    def sem_pyvista(name, *args, **kwargs):
        if name == "pyvista":
            raise ImportError("no pyvista here")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", sem_pyvista)
    with pytest.raises(OpenDatasetError, match="pyvista"):
        spec.read_case(spec.cases[0])
