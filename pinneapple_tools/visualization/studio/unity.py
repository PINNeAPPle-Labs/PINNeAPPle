"""Unity bridge: a :class:`~.scene.Scene` exported as a folder Unity opens as a project, with the field on the surface.

    from pinneapple_tools.visualization.studio import Scene, export_unity
    sc = Scene.from_file("cantilever.frd")
    export_unity(sc, "unity/cantilever", field="STRESS")      # -> unity/cantilever/

The folder is a Unity project, not a pile of assets::

    Assets/PINNeAPPle/geometry.glb              geometry and materials; the field baked into COLOR_0
    Assets/PINNeAPPle/field.json                the numbers, the range and the colormap the colours came from
    Assets/PINNeAPPle/PINNeAPPleField.shader    unlit vertex-colour shader (built-in pipeline)
    Assets/PINNeAPPle/Editor/PINNeAPPleImporter.cs   the menu item that does the rest
    Packages/manifest.json                      declares com.unity.cloud.gltfast, which reads glb
    ProjectSettings/ProjectVersion.txt          the editor version the project was written for
    README.md                                   what to click

Why a project and not a ``.unitypackage``
-----------------------------------------
A ``.unitypackage`` is a gzipped tar of asset folders with ``.meta`` files carrying generated GUIDs; writing one
by hand means inventing GUIDs and a manifest that only a matching editor version reads back. A folder with an
``Assets/`` tree is what Unity itself creates, it opens with *Open Project*, and everything in it is a text file this
side can write with ``numpy`` and ``json`` alone.

Why the field is also in ``field.json``
---------------------------------------
``COLOR_0`` carries the colours, which is what a viewer shows. ``field.json`` carries the numbers, because a
material of one's own, a colour bar or a legend needs the value behind the colour, and reading it back out of a
vertex-colour buffer is a lossy round trip through a colormap.

The export side is pure Python and covered by the tests. ``PINNeAPPleImporter.cs`` only compiles inside a real Unity
install, so it is not executed by the suite: it is generated from the manifest, and the test holds it to the file
names and the payload keys it reads.
"""
from __future__ import annotations

import json
import os
from collections.abc import Sequence

import numpy as np

from .scene import AXES, MATERIALS, Scene, write_glb

# ``_linear`` is shared with the Unreal export on purpose: both write glTF ``COLOR_0``, and the two must not
# disagree about the colour space a viewer will see
from .unreal import MAX_VERTICES, _linear, color_range, vertex_colors

#: the ``manifest.json`` schema tag
FORMAT = "pinneapple.unity/1"

#: the editor version the generated project declares; Unity offers to upgrade a project opened by a newer editor
DEFAULT_UNITY_VERSION = "6000.0.23f1"

#: the package that reads ``.glb`` in Unity; declared by the generated ``Packages/manifest.json``
GLTF_PACKAGE = "com.unity.cloud.gltfast"
GLTF_PACKAGE_VERSION = "6.10.0"

AXES_NOTE = {"z_up": "z up, metres", "as_is": "as exported, unchanged",
             "aircraft": "aircraft axes (x aft, y right, z up)"}


def field_payload(scene: Scene, field: str | None, rng: tuple[float, float], cmap: str) -> dict:
    """The numbers behind the colours, in vertex order, surface by surface — what the editor script paints with."""
    values: list[float] = []
    per_surface: list[dict] = []
    for s in scene.surfaces:
        if field and field in s.fields:
            column = np.asarray(s.fields[field], float).ravel()
        else:                                     # a surface without the field takes its material colour
            column = np.full(len(s.vertices), np.nan)
        values.extend(float(v) for v in column)
        per_surface.append({"name": s.name, "vertices": int(len(s.vertices)),
                            "has_field": bool(field and field in s.fields)})
    return {
        "name": field or "",
        "label": scene.labels.get(field, field) if field else "",
        "cmap": cmap,
        "range": [float(rng[0]), float(rng[1])],
        "values": values,
        "surfaces": per_surface,
    }


def _manifest(scene: Scene, field: str | None, cmap: str, rng: tuple[float, float], files: dict[str, str],
              unity_version: str) -> dict:
    return {
        "format": FORMAT,
        "scene": {"title": scene.title, "axes": scene.axes,
                  "axes_note": AXES_NOTE.get(scene.axes, scene.axes),
                  "surfaces": len(scene.surfaces),
                  "vertices": int(sum(len(s.vertices) for s in scene.surfaces)),
                  "faces": int(scene.n_faces()), "labels": scene.labels},
        "field": {"name": field, "cmap": cmap, "range": [rng[0], rng[1]],
                  "label": scene.labels.get(field, field) if field else ""},
        "fields": {name: {"label": scene.labels.get(name, name)} for name in scene.field_names()},
        "surfaces": [{"name": s.name, "material": s.material, "group": s.group,
                      "vertices": int(len(s.vertices)), "faces": int(len(s.faces)),
                      "fields": sorted(s.fields)} for s in scene.surfaces],
        "unity": {"version": unity_version, "gltf_package": GLTF_PACKAGE,
                  "gltf_package_version": GLTF_PACKAGE_VERSION, "menu": "PINNeAPPle/Import field scene"},
        "files": files,
    }


_SHADER = """// Unlit vertex colour, generated by pinneapple_tools.visualization.studio.unity.
// The colours are the ones the report, the Blender render and the browser viewer use, baked into COLOR_0 through the
// same colormap, so a figure in Unity matches the figure in the report.
Shader "PINNeAPPle/FieldVertexColor"
{
    Properties
    {
        _Strength ("Brightness", Range(0, 4)) = 1
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" }
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            struct appdata { float4 vertex : POSITION; float4 color : COLOR; };
            struct v2f { float4 pos : SV_POSITION; float4 color : COLOR; };

            float _Strength;

            v2f vert (appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.color = v.color * _Strength;
                return o;
            }

            fixed4 frag (v2f i) : SV_Target { return fixed4(i.color.rgb, 1); }
            ENDCG
        }
    }
    Fallback "Unlit/Color"
}
"""

_IMPORTER = '''// PINNeAPPle -> Unity, generated by pinneapple_tools.visualization.studio.unity.
//
// Menu: {menu}
//
// It reads the two files this exporter wrote next to it -- geometry.glb and field.json -- and does the rest: import
// the mesh, paint the vertex colours from the numbers, build the material and frame the scene view. Every step logs
// on its own, so a step this editor version refuses does not abort the rest.
using System;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;
using GLTFast;
using UnityEditor;
using UnityEngine;

namespace PINNeAPPle
{{
    [Serializable]
    public class FieldPayload
    {{
        public string name;
        public string label;
        public string cmap;
        public float[] range;
        public float[] values;
    }}

    public static class Importer
    {{
        const string Folder = "Assets/{folder_in_assets}";

        [MenuItem("{menu}")]
        public static async void Import()
        {{
            var glbPath = Path.Combine(Folder, "{glb}");
            var jsonPath = Path.Combine(Folder, "{payload}");
            if (!File.Exists(glbPath) || !File.Exists(jsonPath))
            {{
                Debug.LogError($"[PINNeAPPle] missing {{glbPath}} or {{jsonPath}} -- run the exporter again");
                return;
            }}

            var payload = JsonUtility.FromJson<FieldPayload>(File.ReadAllText(jsonPath));
            Debug.Log($"[PINNeAPPle] {{payload.name}} ({{payload.label}}) on the {{payload.cmap}} scale, "
                      + $"{{payload.range[0].ToString("G4", CultureInfo.InvariantCulture)}} .. "
                      + $"{{payload.range[1].ToString("G4", CultureInfo.InvariantCulture)}}, "
                      + $"{{payload.values.Length}} values");

            var root = new GameObject("{{title}}");
            var gltf = new GltfImport();
            if (!await gltf.Load(glbPath))
            {{
                Debug.LogError("[PINNeAPPle] glTFast could not load the mesh; is {package} installed?");
                return;
            }}
            await gltf.InstantiateMainSceneAsync(root.transform);

            var material = MaterialFor();
            var painted = Paint(root, payload, material);
            Debug.Log($"[PINNeAPPle] {{painted}} mesh(es) painted; material {{material.name}}");

            Frame(root);
            Selection.activeGameObject = root;
        }}

        static Material MaterialFor()
        {{
            var shader = Shader.Find("PINNeAPPle/FieldVertexColor");
            var path = Path.Combine(Folder, "PINNeAPPleField.mat");
            var material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material == null)
            {{
                material = new Material(shader);
                AssetDatabase.CreateAsset(material, path);
            }}
            return material;
        }}

        // A mesh under the root takes the slice of the payload that belongs to its vertices, so a scene of several
        // surfaces keeps the numbers its own exporter measured.
        static int Paint(GameObject root, FieldPayload payload, Material material)
        {{
            var meshes = root.GetComponentsInChildren<MeshFilter>();
            var at = 0;
            var painted = 0;
            foreach (var filter in meshes)
            {{
                var mesh = filter.sharedMesh;
                var count = mesh.vertexCount;
                if (at + count > payload.values.Length)
                {{
                    Debug.LogWarning($"[PINNeAPPle] no values left for {{mesh.name}}: the payload is shorter than "
                                     + "the meshes -- the scene changed since the export");
                    break;
                }}
                var colors = new Color[count];
                for (var i = 0; i < count; i++)
                {{
                    var value = payload.values[at + i];
                    colors[i] = float.IsNaN(value) ? Color.gray : Colormap(value, payload.range[0], payload.range[1]);
                }}
                mesh.colors = colors;
                filter.GetComponent<MeshRenderer>().sharedMaterial = material;
                at += count;
                painted++;
            }}
            return painted;
        }}

        // The same ramp the exporter baked into COLOR_0: blue, cyan, green, yellow, red.
        static Color Colormap(float value, float low, float high)
        {{
            var t = Mathf.Clamp01(high > low ? (value - low) / (high - low) : 0.5f);
            return t < 0.25f ? Color.Lerp(Color.blue, Color.cyan, t / 0.25f)
                 : t < 0.50f ? Color.Lerp(Color.cyan, Color.green, (t - 0.25f) / 0.25f)
                 : t < 0.75f ? Color.Lerp(Color.green, Color.yellow, (t - 0.50f) / 0.25f)
                 : Color.Lerp(Color.yellow, Color.red, (t - 0.75f) / 0.25f);
        }}

        static void Frame(GameObject root)
        {{
            var bounds = new Bounds(root.transform.position, Vector3.one);
            var first = true;
            foreach (var renderer in root.GetComponentsInChildren<Renderer>())
            {{
                if (first) {{ bounds = renderer.bounds; first = false; }}
                else bounds.Encapsulate(renderer.bounds);
            }}
            var size = Mathf.Max(bounds.size.x, bounds.size.y, bounds.size.z, 0.001f);
            var scene = SceneView.lastActiveSceneView;
            if (scene != null)
            {{
                scene.LookAt(bounds.center, Quaternion.Euler(30f, 45f, 0f), size * 1.8f);
                scene.Repaint();
            }}
        }}
    }}
}}
'''


def _readme(scene: Scene, cfg: dict) -> str:
    f = cfg["field"]
    head = (f"**{f['label']}** on the {f['cmap']} scale, {f['range'][0]:.4g} to {f['range'][1]:.4g}"
            if f.get("name") else "No field: the scene's own materials.")
    return f"""# {scene.title} — Unity

Written by `pinneapple_tools.visualization.studio.unity`. Geometry: {cfg['scene']['axes_note']}. {head}.

| file | what it is |
|---|---|
| `Assets/PINNeAPPle/geometry.glb` | geometry; the field is in `COLOR_0` |
| `Assets/PINNeAPPle/field.json` | the numbers, the range and the colormap the colours came from |
| `Assets/PINNeAPPle/PINNeAPPleField.shader` | unlit vertex-colour shader |
| `Assets/PINNeAPPle/Editor/PINNeAPPleImporter.cs` | the menu item that imports, paints and frames |
| `Packages/manifest.json` | declares `{GLTF_PACKAGE}` `{GLTF_PACKAGE_VERSION}`, which reads `.glb` |
| `ProjectSettings/ProjectVersion.txt` | written for Unity `{cfg['unity']['version']}` |

## In Unity

1. **Open Project** on this folder (Unity `{cfg['unity']['version']}`, or let it upgrade).
2. Wait for the package manager to fetch `{GLTF_PACKAGE}`.
3. **{cfg['unity']['menu']}** — the mesh arrives, the vertex colours come from `field.json`, the material
   `PINNeAPPleField` is created in the same folder and the scene view frames the result.

## What the export side guarantees, and what it does not

The files above are written and checked by this repository's tests: the colours in `COLOR_0` are the colormap applied
to the measured range, `field.json` has one value per vertex in the same order as the mesh, and the manifest names
every surface. `PINNeAPPleImporter.cs` compiles only inside a Unity install, so it is **not run by this repository's
tests** — if your editor refuses a line, the message names the step that failed.
"""


def export_unity(scene: Scene, out_dir: str, *, field: str | None = None, cmap: str = "jet",
                 field_range: Sequence[float] | None = None, unity_version: str = DEFAULT_UNITY_VERSION,
                 assets_folder: str = "PINNeAPPle") -> str:
    """Write ``out_dir`` as a Unity project whose field view is one menu item away; returns the project folder.

    ``field``: the field baked into ``COLOR_0`` and written to ``field.json`` (default: the first the scene carries;
    a scene without fields still exports, in its own materials). ``cmap``/``field_range``: the colour scale, the same
    one the Blender render, the browser viewer and the Unreal export take. ``unity_version``: what
    ``ProjectSettings/ProjectVersion.txt`` declares.

    Raises ``KeyError`` for an unknown field and ``ValueError`` for an empty scene or one above
    :data:`~.unreal.MAX_VERTICES` (decimate first with :meth:`Scene.decimate`).
    """
    if not scene.surfaces:
        raise ValueError("the scene has no surfaces to export")
    total = int(sum(len(s.vertices) for s in scene.surfaces))
    if total > MAX_VERTICES:
        raise ValueError(f"{total:,} vertices is above the {MAX_VERTICES:,} limit for one Unity import; "
                         f"decimate the scene first: scene.decimate({MAX_VERTICES:,})")

    names = scene.field_names()
    if field is None:
        field = names[0] if names else None
    elif field not in names:
        raise KeyError(f"no surface carries the field {field!r} (fields: {names})")

    folder = os.path.join(out_dir, "Assets", assets_folder)
    os.makedirs(os.path.join(folder, "Editor"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "Packages"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "ProjectSettings"), exist_ok=True)
    here = os.path.abspath(out_dir)

    files = {"geometry": f"Assets/{assets_folder}/geometry.glb",
             "payload": f"Assets/{assets_folder}/field.json",
             "shader": f"Assets/{assets_folder}/PINNeAPPleField.shader",
             "script": f"Assets/{assets_folder}/Editor/PINNeAPPleImporter.cs",
             "manifest": f"Assets/{assets_folder}/manifest.json",
             "package_manifest": "Packages/manifest.json",
             "project_version": "ProjectSettings/ProjectVersion.txt",
             "readme": "README.md"}

    colors = vertex_colors(scene, field, cmap=cmap, rng=field_range) if field else None
    rng = color_range(scene, field, field_range, cmap) if field else (0.0, 1.0)
    glb = write_glb(scene.surfaces, AXES[scene.axes], {**MATERIALS, **scene.materials},
                    generator="PINNeAPPle (Unity)",
                    colors=None if colors is None else {k: _linear(v) for k, v in colors.items()})
    with open(os.path.join(folder, "geometry.glb"), "wb") as fh:
        fh.write(glb)

    payload = field_payload(scene, field, rng, cmap)
    with open(os.path.join(folder, "field.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    with open(os.path.join(folder, "PINNeAPPleField.shader"), "w", encoding="utf-8") as fh:
        fh.write(_SHADER)

    manifest = _manifest(scene, field, cmap, rng, files, unity_version)
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, ensure_ascii=False)

    importer = _IMPORTER.format(menu=manifest["unity"]["menu"], folder_in_assets=assets_folder,
                                glb="geometry.glb", payload="field.json", package=GLTF_PACKAGE,
                                title=scene.title.replace('"', "'"))
    with open(os.path.join(folder, "Editor", "PINNeAPPleImporter.cs"), "w", encoding="utf-8") as fh:
        fh.write(importer)

    with open(os.path.join(out_dir, "Packages", "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"dependencies": {GLTF_PACKAGE: GLTF_PACKAGE_VERSION}}, fh, indent=2)
    with open(os.path.join(out_dir, "ProjectSettings", "ProjectVersion.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"m_EditorVersion: {unity_version}\n")

    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(_readme(scene, {**manifest, "unity": manifest["unity"]}))
    return here
