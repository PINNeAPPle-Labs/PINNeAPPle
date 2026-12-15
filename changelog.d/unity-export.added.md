- **Added:** `pinneapple_tools.visualization.studio.export_unity` writes a Unity *project* — `Assets/PINNeAPPle`
  with `geometry.glb` (the field baked into `COLOR_0`), `field.json` (one value per vertex in mesh order, the range and
  the colormap the colours came from), an unlit vertex-colour `.shader`, an editor script under `Editor/`, and the
  `Packages/manifest.json`, `ProjectSettings/ProjectVersion.txt` and `README.md` that make the folder open with *Open
  Project*. `PINNeAPPle/Import field scene` imports the mesh, paints the colours, creates the material and frames the
  scene view. A surface without the field carries `NaN`, never a guessed number, and a scene above the import limit is
  refused with the decimation that fixes it. The export half (files, payload, colour space, the script's file names and
  payload keys) is covered by `tests/test_studio_unity.py`; the `.cs` compiles only inside a Unity install and is
  therefore not executed here, which the generated README says.
