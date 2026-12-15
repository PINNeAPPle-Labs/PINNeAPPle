"""The Unity bridge's export side: a folder that opens as a Unity project, with the field in ``COLOR_0`` and in
``field.json``.

``Assets/PINNeAPPle/Editor/PINNeAPPleImporter.cs`` compiles only inside a Unity install, so it is held to the file
names and payload keys it reads here, and never executed.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from pinneapple_tools.visualization.studio import export_unity
from pinneapple_tools.visualization.studio.scene import Scene
from pinneapple_tools.visualization.studio.unreal import MAX_VERTICES

_BODY = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
_LID = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1]], float)
_FACES = np.array([[0, 1, 2], [0, 2, 3]], int)
_TRI = np.array([[0, 1, 2]], int)


def _scene(field: bool = True) -> Scene:
    sc = Scene.from_arrays(_BODY, _FACES, name="body", material="steel")
    sc.surfaces.append(type(sc.surfaces[0])("lid", _LID, _TRI, "paint"))
    if field:
        sc.surfaces[0].fields["STRESS"] = np.array([0.0, 10.0, 20.0, 30.0])
        sc.surfaces[1].fields["STRESS"] = np.array([40.0, 50.0, 60.0])
        sc.labels["STRESS"] = "von Mises stress (MPa)"
    return sc


def test_the_export_writes_a_unity_project(tmp_path):
    folder = export_unity(_scene(), str(tmp_path / "unity"), field="STRESS")
    assets = tmp_path / "unity" / "Assets" / "PINNeAPPle"
    for name in ("geometry.glb", "field.json", "manifest.json", "PINNeAPPleField.shader",
                 "Editor/PINNeAPPleImporter.cs"):
        assert (assets / name).is_file(), name
    assert (tmp_path / "unity" / "Packages" / "manifest.json").is_file()
    assert (tmp_path / "unity" / "ProjectSettings" / "ProjectVersion.txt").is_file()
    assert (tmp_path / "unity" / "README.md").is_file()
    assert folder == str(tmp_path / "unity")


def test_the_glb_carries_the_field_as_vertex_colours(tmp_path):
    export_unity(_scene(), str(tmp_path / "u"), field="STRESS")
    blob = (tmp_path / "u" / "Assets" / "PINNeAPPle" / "geometry.glb").read_bytes()
    assert b"COLOR_0" in blob, "the colours are what Unity shows without a material of its own"


def test_the_payload_has_one_value_per_vertex_in_mesh_order(tmp_path):
    export_unity(_scene(), str(tmp_path / "u"), field="STRESS")
    payload = json.loads((tmp_path / "u" / "Assets" / "PINNeAPPle" / "field.json").read_text())
    assert payload["name"] == "STRESS" and payload["label"] == "von Mises stress (MPa)"
    assert payload["values"] == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    assert [s["vertices"] for s in payload["surfaces"]] == [4, 3]
    assert payload["range"] == [0.0, 60.0]


def test_a_surface_without_the_field_is_nan_not_a_guess(tmp_path):
    scene = _scene()
    del scene.surfaces[1].fields["STRESS"]
    export_unity(scene, str(tmp_path / "u"), field="STRESS")
    payload = json.loads((tmp_path / "u" / "Assets" / "PINNeAPPle" / "field.json").read_text())
    values = payload["values"]
    assert values[:4] == [0.0, 10.0, 20.0, 30.0]
    assert all(v != v for v in values[4:]), "NaN says 'this surface has no value here'; a number would not"


def test_the_project_declares_the_package_that_reads_glb(tmp_path):
    export_unity(_scene(), str(tmp_path / "u"))
    package = json.loads((tmp_path / "u" / "Packages" / "manifest.json").read_text())
    assert "com.unity.cloud.gltfast" in package["dependencies"]
    version = (tmp_path / "u" / "ProjectSettings" / "ProjectVersion.txt").read_text()
    assert version.startswith("m_EditorVersion: ")


def test_the_importer_reads_the_files_the_export_wrote(tmp_path):
    folder = export_unity(_scene(), str(tmp_path / "u"), field="STRESS")
    script = (tmp_path / "u" / "Assets" / "PINNeAPPle" / "Editor" / "PINNeAPPleImporter.cs").read_text()
    assert "MenuItem(\"PINNeAPPle/Import field scene\")" in script
    for name in ("geometry.glb", "field.json"):
        assert name in script, f"the script must point at {name}"
    for key in ("public float[] values", "public float[] range"):
        assert key in script, f"the payload key {key!r} is what JsonUtility fills"
    assert "Assets/PINNeAPPle" in script and folder.endswith("u")


def test_the_readme_names_the_limits_of_the_export(tmp_path):
    export_unity(_scene(), str(tmp_path / "u"))
    readme = (tmp_path / "u" / "README.md").read_text()
    assert "**not run by this repository's\ntests**" in readme or "not run by this repository" in readme
    assert "Open Project" in readme


def test_a_scene_without_fields_still_exports(tmp_path):
    export_unity(_scene(field=False), str(tmp_path / "u"))
    payload = json.loads((tmp_path / "u" / "Assets" / "PINNeAPPle" / "field.json").read_text())
    assert payload["name"] == "" and all(v != v for v in payload["values"])


def test_an_unknown_field_and_an_empty_scene_are_refused(tmp_path):
    with pytest.raises(KeyError):
        export_unity(_scene(), str(tmp_path / "u"), field="NOPE")
    with pytest.raises(ValueError):
        export_unity(Scene(), str(tmp_path / "u"))


def test_a_scene_above_the_import_limit_is_refused_with_the_fix(tmp_path):
    scene = _scene()
    scene.surfaces[0].vertices = np.zeros((MAX_VERTICES + 1, 3))
    with pytest.raises(ValueError, match="decimate"):
        export_unity(scene, str(tmp_path / "u"))


def test_the_shader_is_the_one_the_material_looks_up(tmp_path):
    export_unity(_scene(), str(tmp_path / "u"))
    shader = (tmp_path / "u" / "Assets" / "PINNeAPPle" / "PINNeAPPleField.shader").read_text()
    script = (tmp_path / "u" / "Assets" / "PINNeAPPle" / "Editor" / "PINNeAPPleImporter.cs").read_text()
    name = re.search(r'Shader "([^"]+)"', shader).group(1)
    assert f'Shader.Find("{name}")' in script
