import subprocess

import numpy as np
import pytest

from pinneapple_design.geometry.core.mesh import MeshData
from pinneapple_design.geometry.mesh import mesher_3d as M


def tetrahedron():
    return MeshData(vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float),
                    faces=np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]), normals=None)


def test_tetrahedron_volume():
    pytest.importorskip("gmsh")
    mesh = M.mesh_from_surface(tetrahedron(), mesh_size=0.2, optimize=False, gmsh_timeout=30)
    assert mesh.meta["backend"] == "gmsh"
    assert mesh.n_tets > 0
    assert mesh.tet_volumes().sum() == pytest.approx(1 / 6, rel=1e-5)
    assert np.all(mesh.tet_volumes() > 0)


def test_timeout_propagates(monkeypatch):
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])
    monkeypatch.setattr(M.subprocess, "run", timeout)
    with pytest.raises(TimeoutError, match="Gmsh exceeded"):
        M.mesh_from_surface(tetrahedron(), gmsh_timeout=0.1)


def test_invalid_timeout():
    with pytest.raises(ValueError, match="finite and positive"):
        M.mesh_from_surface(tetrahedron(), gmsh_timeout=0)

def test_tetgen_timeout_propagates(monkeypatch):
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "tetgen" else None)
    def timeout(*args, **kwargs):
        assert kwargs["timeout"] == 0.25
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])
    monkeypatch.setattr(M.subprocess, "run", timeout)
    with pytest.raises(TimeoutError, match="Tetgen exceeded"):
        M.mesh_from_surface(tetrahedron(), tetgen_timeout=0.25)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_tetgen_timeout(value):
    with pytest.raises(ValueError, match="tetgen_timeout"):
        M.mesh_from_surface(tetrahedron(), tetgen_timeout=value)
