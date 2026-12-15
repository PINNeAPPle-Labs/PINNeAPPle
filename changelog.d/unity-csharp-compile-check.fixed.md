The importer `export_unity` writes runs only inside a Unity editor, and this machine's editor is installed but not
activated -- `Unity -batchmode` stops with `No valid Unity Editor license found. Please activate your license.`
(6000.0.85f2, measured). Nothing here can change that.

What the suite can do without a licence is compile what the exporter writes. `tests/test_unity_csharp_compiles.py`
generates the project and hands the generated `PINNeAPPleImporter.cs` to Roslyn, from the .NET SDK's own `csc.dll`,
against `tests/data/unity/UnityStubs.cs` -- stand-ins written from the importer's own call sites. A generator breaks
in ways Python tests cannot see: a brace that lost its doubling in the f-string template, a name that drifted from
the payload, an argument list that no longer lines up. Those now fail a test.

The test says what it does not cover: the stubs are not the Unity API, and an import that would fail at runtime
still compiles. `docs/program/usage/29-blender-and-three-js-integration.md` records the same limit next to the
walkthrough.
