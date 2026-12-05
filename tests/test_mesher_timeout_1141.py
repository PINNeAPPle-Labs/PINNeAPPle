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

def test_tetgen_boundary_orientation():
    pytest.importorskip("pyvista")
    pytest.importorskip("tetgen")
    mesh = M._mesh_gmsh_bounded(tetrahedron(), timeout=30, backend="tetgen", mesh_size=0.2)
    assert mesh is not None
    assert mesh.n_tets > 0
    assert mesh.tet_volumes().sum() == pytest.approx(1 / 6, rel=1e-5)
    faces = mesh.surface_faces
    assert faces.min() >= 0 and faces.max() < len(mesh.vertices)
    a, b, c = (mesh.vertices[faces[:, i]] for i in range(3))
    center = np.array([0.25, 0.25, 0.25])
    assert np.all(np.einsum("ij,ij->i", np.cross(b-a, c-a), a-center) > 0)


def test_real_subprocess_timeout(monkeypatch):
    import importlib.util
    import sys
    original_run = subprocess.run
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    def run_sleeping_worker(args, **kwargs):
        return original_run([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
    monkeypatch.setattr(M.subprocess, "run", run_sleeping_worker)
    with pytest.raises(TimeoutError, match="Gmsh exceeded"):
        M.mesh_from_surface(tetrahedron(), gmsh_timeout=0.2)

def test_sphere_volume_gmsh():
    pytest.importorskip("gmsh")
    pytest.importorskip("skimage")
    mesh = M.mesh_from_sdf_3d(
        lambda xyz: np.linalg.norm(xyz, axis=1) - 1.0,
        (-1.2, -1.2, -1.2), (1.2, 1.2, 1.2),
        resolution=32, mesh_size=0.2, clean=False,
    )
    assert mesh is not None and mesh.meta["backend"] == "gmsh"
    assert mesh.n_tets > 0
    assert np.all(mesh.tet_volumes() > 0)
    assert mesh.tet_volumes().sum() == pytest.approx(4*np.pi/3, rel=0.05)
