# Compare five CAD engines

Experimental, local, millimetres. From the checkout with Python 3.12 run
`python -m pip install -e '.[cad-compare,mcp]'`. Install the additional executables below
before a full comparison. For the smallest test with only Python dependencies run
`pinneapple cad "flange" --engine cadquery --no-render`.

```bash
pinneapple cad "todos"
pinneapple cad "Gere um radiador" --engine solidcraft
pinneapple cad "feixe" --out ./designs
```

Local is the default. Specify exactly one fixture keyword, without numbers.
This is keyword matching, so extra descriptive text can be ignored. Check report.json.
The model-assisted mode requests JSON containing only the fixture and a uniform scale
from 0.5 to 2. Each backend receives the same numeric parts. There is no generated Python,
no open-ended part generation and no independent design decision per engine.
Use the existing generative CAD guide for pp.generate_part.

| Keyword | Case | Nominal features | STEP solids |
|---|---|---|---|
| feixe | bundle | 19 hollow tubes, two perforated sheets, three alternating baffles | 24 |
| radiador | radiator | three pipes and 17 fins | 20 |
| placas | plates | 12 interior plates, two covers, four ports and four collars | 22 |
| flange | flange | 12 holes and stepped neck | 4 |
| dissipador | sink | drilled base and two rows of 15 fins | 31 |
| todos | all | run the five cases | |

## Engines and outputs

Test environment: Linux, CadQuery 2.7, build123d 0.10, FreeCAD 1.0,
SolidCraft CLI 0.71.0, OpenSCAD and Blender 4.3.2. Put openscad, solidcraft-cli
and blender on PATH. FreeCAD uses FREECAD_PYTHON (default /usr/bin/python3)
and FREECAD_LIB (default /usr/lib/freecad/lib), pointing to a compatible Python
and the directory with FreeCAD.so and Part.so. For other platforms adjust these paths.
CadQuery reads all STEP exports, checks B-rep validity and solid count, then tessellates.
OpenSCAD exports a union mesh directly at 64 segments per circle. Its STL does not
preserve assembly identities. Blender renders the actual STL with the same camera per case.
Colors depend on face position and triangulation, not material assignments.

Each run creates a new directory under runs/ with report.json, per-engine logs,
parts.json, model.stl, optional model.step and native files where applicable.
Without --no-render it also writes individual PNGs and comparison.png sheets.
Missing engines are recorded as failures, not substituted. CLI returns nonzero on partial failure.
Reported times include startup, verification and requested previews. Signed mesh volume
is a diagnostic, not a watertightness test. No collision, fabrication, thermal, pressure
or flow qualification. The bundle is a core only. Plates omit seals and flow channels.

## Optional external models

Use model IDs enabled in your provider account. The aliases astra and opus select
API transports and do not assert which model your account can access.
Configure credentials in the environment, never in the prompt.
Set OPENAI_API_KEY and PINNEAPPLE_ASTRA_MODEL for OpenAI Responses,
or ANTHROPIC_API_KEY and PINNEAPPLE_OPUS_MODEL for Anthropic Messages.
The CLI also accepts --model to override the configured ID. External requests send
the prompt to the provider and can incur charges. No automatic fallback.

```bash
pinneapple cad "Generate a radiator at scale 1.2" --provider astra
pinneapple cad "Generate a radiator at scale 1.2" --provider opus
```

## MCP

Run `PINNEAPPLE_MCP_CAD=1 pinneapple-mcp --workdir ./cad-work` as a trusted local
stdio server. Enable --allow-network only for remote planning. Tool cad_compare takes
prompt, engine (default all), provider (default local), render (default true).
For example ask the host assistant to call cad_compare with
`{"prompt":"flange","engine":"solidcraft","render":false}`.
An MCP host can select the preset itself without separate API credentials.
The opt-in tool runs local binaries synchronously under the server account.
Use a generous client timeout or split into one engine per call.
Prefer the CLI for long sweeps. Network gating applies to the planning request,
not a system-level sandbox for third-party binaries.
