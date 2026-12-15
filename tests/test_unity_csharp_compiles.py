"""The C# the Unity exporter writes is valid C#, compiled here against stand-ins.

The importer that ``export_unity`` writes only runs inside a Unity editor, and this machine's
editor is installed but not activated -- a batch run stops with ``No valid Unity Editor
license found`` (Unity 6000.0.85f2, measured). So the file is never *executed* by the suite.

What can be checked without a licence is whether the exporter produced a C# file the compiler
accepts. That is where the failure modes of a code generator live: a brace that lost its
doubling in the f-string template, a name that drifted from the payload, a method whose
arguments no longer line up. Roslyn compiles the generated file against
``tests/data/unity/UnityStubs.cs`` -- stand-ins written from the importer's own call sites.

Two honest limits. The stubs are not the Unity API, so an importer that calls a member Unity
does not have still compiles here. And nothing here says the import works at runtime; that
needs an activated editor.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pinneapple_tools.visualization.studio import export_unity
from pinneapple_tools.visualization.studio.scene import Scene

STUBS = Path(__file__).parent / "data" / "unity" / "UnityStubs.cs"


def _csc() -> str | None:
    """Roslyn's compiler from the installed .NET SDK, or None when there is none."""
    dotnet = shutil.which("dotnet")
    if dotnet is None:
        return None
    try:
        listing = subprocess.run(
            [dotnet, "--list-sdks"], capture_output=True, text=True, timeout=60, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in listing.splitlines():
        # "10.0.401 [/opt/homebrew/Cellar/dotnet/10.0.401/libexec/sdk]"
        if "[" not in line or "]" not in line:
            continue
        version = line.split()[0]
        base = line[line.index("[") + 1 : line.rindex("]")]
        candidate = Path(base) / version / "Roslyn" / "bincore" / "csc.dll"
        if candidate.is_file():
            return str(candidate)
    return None


def _references(csc: str) -> list[str]:
    """The reference assemblies next to the SDK that produced ``csc``."""
    sdk_root = Path(csc).parents[4]
    packs = sorted(sdk_root.glob("packs/Microsoft.NETCore.App.Ref/*/ref/net*"))
    if not packs:
        return []
    ref = packs[-1]
    wanted = ["System.Runtime.dll", "System.Console.dll", "System.Collections.dll", "netstandard.dll"]
    return [str(ref / name) for name in wanted if (ref / name).is_file()]


def _scene() -> Scene:
    body = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    lid = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1]], float)
    scene = Scene.from_arrays(body, np.array([[0, 1, 2], [0, 2, 3]]), name="body", material="steel")
    scene.surfaces.append(type(scene.surfaces[0])("lid", lid, np.array([[0, 1, 2]]), "paint"))
    for surface, values in zip(scene.surfaces, ([0.0, 10.0, 20.0, 30.0], [40.0, 50.0, 60.0]), strict=True):
        surface.fields["STRESS"] = np.array(values)
    scene.labels["STRESS"] = "von Mises stress (MPa)"
    return scene


def test_the_generated_importer_compiles(tmp_path):
    csc = _csc()
    if csc is None:
        pytest.skip("no .NET SDK with Roslyn on this machine, so the C# cannot be compiled here")

    project = export_unity(_scene(), str(tmp_path / "unity"), field="STRESS")
    importer = Path(project) / "Assets" / "PINNeAPPle" / "Editor" / "PINNeAPPleImporter.cs"
    assert importer.is_file(), "the exporter no longer writes the importer this test compiles"

    references = _references(csc)
    assert references, f"no reference assemblies found beside {csc}"
    out = tmp_path / "PINNeAPPleImporter.dll"
    command = [
        shutil.which("dotnet"), csc, "-nologo", "-target:library", "-nostdlib+",
        "-langversion:latest", f"-out:{out}",
        *[f"-r:{path}" for path in references],
        str(STUBS), str(importer),
    ]
    finished = subprocess.run(command, capture_output=True, text=True, timeout=300)
    errors = [line for line in (finished.stdout + finished.stderr).splitlines() if "error CS" in line]
    assert not errors, "the C# the exporter writes does not compile:\n" + "\n".join(errors)
    assert out.is_file(), finished.stdout + finished.stderr


def test_the_stub_file_and_the_generated_importer_still_describe_the_same_call_sites(tmp_path):
    """The compile above is only worth what the stubs cover, so the names the importer calls
    by name must be in both files: if the exporter stops emitting one of these, the stub for
    it is dead weight and the compile is checking less than it looks like it is."""
    text = STUBS.read_text()
    project = export_unity(_scene(), str(tmp_path / "unity"), field="STRESS")
    importer = (Path(project) / "Assets" / "PINNeAPPle" / "Editor" / "PINNeAPPleImporter.cs").read_text()

    called_by_name = ("GltfImport", "MenuItem", "JsonUtility", "AssetDatabase", "Shader",
                      "Material", "Debug", "Selection", "SceneView", "Mathf", "Color", "Bounds")
    for name in called_by_name:
        assert name in importer, f"the exporter no longer emits a call to {name!r}"
        assert name in text, f"{name!r} is called by the importer and has no stub"
