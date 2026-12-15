"""The out-of-process Gmsh adapter: a .geo script, a separate executable and a .msh read back."""
from __future__ import annotations

import json
import stat

import pytest

from pinneapple_design.geometry.mesh import gmsh_cli

MSH = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
$EndNodes
$Elements
1
1 4 2 0 1 1 2 3 4
$EndElements
"""


def _fake_gmsh(tmp_path, body: str = MSH):
    path = tmp_path / "gmsh-fake"
    path.write_text("#!/usr/bin/env python3\nimport pathlib\n"
                    f"pathlib.Path('mesh.msh').write_text({body!r})\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_build_geo_primitive():
    geo = gmsh_cli.build_geo("cylinder", [0.5, 2.0], h=0.1)
    assert "Cylinder(0.0, 0.0, 0.0, 0, 0, 2.0, 0.5);" in geo
    assert "Mesh.MeshSizeMax = 0.1;" in geo
    assert "Mesh 3;" in geo
    assert 'Save "mesh.msh";' in geo


def test_build_geo_rectangle_is_2d_and_file_needs_to_exist(tmp_path):
    assert "Mesh 2;" in gmsh_cli.build_geo("rectangle", [1.0, 2.0], h=0.2)
    missing = tmp_path / "part.step"
    with pytest.raises(ValueError, match="no such file"):
        gmsh_cli.build_geo(str(missing), h=0.2)
    missing.write_text("ISO-10303-21;", encoding="utf-8")
    assert f'Merge "{missing.resolve()}";' in gmsh_cli.build_geo(str(missing), h=0.2)


def test_build_geo_refuses_what_it_cannot_represent(tmp_path):
    with pytest.raises(ValueError, match="does not scale"):
        gmsh_cli.build_geo("box", [1, 1, 1], h=0.1, scale=1e-3)
    stl = tmp_path / "part.stl"
    stl.write_text("solid x\nendsolid x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="STL"):
        gmsh_cli.build_geo(str(stl), h=0.1)


def test_generate_mesh_cli_runs_a_separate_process(tmp_path, monkeypatch):
    fake = _fake_gmsh(tmp_path)
    monkeypatch.setenv(gmsh_cli.COMMAND_ENV, str(fake))
    out = gmsh_cli.generate_mesh_cli("box", [1, 1, 1], h=1.0, out_dir=str(tmp_path / "out"))
    assert out["backend"] == "gmsh-cli"
    assert out["dim"] == 3
    assert out["n_nodes"] == 4
    assert out["element_counts"] == {"tetra": 1}
    assert out["volume"] == pytest.approx(1 / 6)
    assert out["files"]["msh"].endswith("mesh.msh")
    assert json.loads(json.dumps(out)) == out


def test_generate_mesh_routes_to_cli(tmp_path, monkeypatch):
    from pinneapple_design.geometry.mesh.generate import generate_mesh
    fake = _fake_gmsh(tmp_path)
    monkeypatch.setenv(gmsh_cli.COMMAND_ENV, str(fake))
    monkeypatch.setenv(gmsh_cli.BACKEND_ENV, "cli")
    out = generate_mesh("box", [1, 1, 1], h=1.0, out_dir=str(tmp_path / "routed"))
    assert out["backend"] == "gmsh-cli"
    assert out["n_elements"] == 1


def test_generate_mesh_cli_returns_gmsh_error(tmp_path, monkeypatch):
    path = tmp_path / "gmsh-fail"
    path.write_text("#!/usr/bin/env python3\nimport sys\nprint('boom', file=sys.stderr)\nsys.exit(2)\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv(gmsh_cli.COMMAND_ENV, str(path))
    with pytest.raises(RuntimeError, match="gmsh failed"):
        gmsh_cli.generate_mesh_cli("box", [1, 1, 1], h=1.0, out_dir=str(tmp_path / "fail"))
