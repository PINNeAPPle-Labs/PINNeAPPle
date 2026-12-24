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

## Generate beyond fixtures

```bash
pinneapple cad generate "tubo 30 x 24 x 100 mm" --engine all --mesh
pinneapple cad generate "placa 100 x 60 x 8 mm" --no-render
pinneapple cad generate "Two stacked concentric washers, OD 40 ID 20 height 5 mm each" --provider opus
pinneapple cad generate "Plate 80 x 50 x 5 mm with one centered 6 mm through hole" --provider astra
pinneapple cad generate --spec assembly.json --set height=7 --mesh
```

Local grammar accepts tubo OD x ID x length, cilindro diameter x height, or
bloco/placa length x width x height in mm. Remote and MCP host designs can combine
up to 64 components and 160 cuts. Each component is an axis-aligned box or Z cylinder
minus boxes and cylinders. No splines, rotations, threads or general constraint solver.
Dimensions are numbers or shared parameter names. Constraints are checked after substitution.
Stack checks nominal Z planes, coaxial checks XY centres and equal checks two parameter values.

Example assembly.json

```json
{
  "parameters":{"height":5,"outer":20,"inner":10},
  "components":[
    {"id":"lower","body":[0,0,0,"height","outer"],"cuts":[[0,0,0,"height","inner"]]},
    {"id":"upper","body":[0,0,"height","height","outer"],"cuts":[[0,0,"height","height","inner"]]}
  ],
  "constraints":[["stack","lower","upper"],["coaxial","lower","upper"]]
}
```

Each run saves revision directories and copies a supplied parent design. Rebuild with
--spec pointing to a prior design.json. This is a declarative history, not native feature trees.
Preflight uses CadQuery to reject ineffective cuts, lost solids and volume overlaps.
The remote generator can request up to two corrections after the first API call.
It sends the prompt, previous design and diagnostic to the configured provider.
A successful build does not certify every requested feature. Review the dimensions.
The MCP cad_generate tool takes a prompt and optionally a local spec object.
For --mesh install the gmsh CLI separately. Meshing runs outside the Python process.
The tetra check covers positive orientation and aggregate volume, not interface conformity
or solver readiness. OpenSCAD contributes its STL only.

## Fixed engineering verification study

Run `pinneapple cad channel` or call cad_channel. Source OpenFOAM with blockMesh,
checkMesh and icoFoam available, and put CalculiX ccx on PATH. Tested with OpenFOAM
1912 and CalculiX 2.20. This experiment does not consume a user STEP.

The 100 mm channel is 20 mm wide with 2 mm plates. A 2D fully developed reference
uses u=G y(h-y)/(2 nu) for kinematic pressure gradient G and gap h. We solve
-u''=f in normalized coordinates with hard zero endpoints using a tanh PINN and
a random-feature branch/trunk operator. Training functions span constant and two
sine modes. Held-out coefficients test interpolation within that span only.
Use the smaller predicted conductance and minimize pumping power plus 0.003 W/m
times gap for 121 gaps between 6 and 12 mm at 1 mL/s. Compare to the analytical
optimum and verify the selected gap with three OpenFOAM resolutions.
The independent 8-element CalculiX wall conduction test uses 300 and 350 K faces
and k=16 W/(m K). It checks Fourier flux and a linear temperature profile.
The two solvers do not exchange fields. VeriPhysics EvidenceLedger records
four checks and requires all four for admission to this numerical study only.
Report and ledger are written even if an external command fails.

## Independent generation matrix

`pinneapple cad arena` can make 50 billable calls with both provider credentials
and model IDs configured. The MCP equivalent cad_arena additionally requires
PINNEAPPLE_MCP_CAD_ARENA=1 and network permission. It is disabled by default.
Each engine gets a fresh request for each of five fixed challenges per provider,
with the target name included. No retries, cross-model reuse or generated code.
The same translator and CadQuery preflight are shared. This tests planning through
a common representation, not native CAD-agent proficiency. The basic screen covers
component count and volume, not placement or general functional equivalence.
Missing credentials produce explicit missing rows and a nonzero CLI exit.

## Curved bodies, STEP screening and partitioned heat transfer

```bash
pinneapple cad generate "loft 40 x 24 x 110 mm @ 35"
pinneapple cad step part.step --axis auto --cold 300 --hot 350 --conductivity 16
pinneapple cad cht
```

For CadQuery only, the local loft takes start and end diameters, axial length
and an optional rotation in degrees about Y. The intermediate ring is offset
by 15% of the length. The closed spline interpolates 16 points per ring.
For custom profiles, supply a body or cut like this in a generate spec.

```json
{"loft":[[[10,0,0],[0,10,0],[-10,0,0],[0,-10,0]],[[6,0,25],[0,6,25],[-6,0,25],[0,-6,25]]],"rotate":[0,35,0],"translate":[1,2,3]}
```

Use 2 to 12 rings of 4 to 64 unique points, with planar ends and consistent
winding. Replace loft with primitive and the numeric primitive array to rotate
a box or cylinder. Rotations are X then Y then Z about world origin before
translation. All dimensions and angles may reference parameters. Stack and
coaxial checks remain limited to untransformed primitive arrays.

The step command (MCP cad_step) reads one local STEP solid. Gmsh meshes the
solid and CalculiX solves steady isotropic conduction with no internal sources.
The default selects the longest projected extent among planar face normals
with triangles at both extremes. The sign is chosen to make the dominant normal
component positive. Minimum projection is cold. All other surfaces are insulated.
Review the normal, media and prescribed temperatures. Prefer an explicit axis
for parts with ambiguous terminals. Default values are a demonstration in SI.
Use trusted local files. Multi-solid contacts, fluid extraction and automatic
inference of service conditions are outside this study. Limits are 100 MB and
400,000 tetrahedra. Check volume error and reaction balance in report.json.
thermal.vtu stores temperature and reaction heat rate with coordinates in metres.

The cht command (MCP cad_cht) is a separate, fixed symmetric channel.
Source OpenFOAM with scalarTransportFoam, icoFoam, checkMesh and blockMesh
plus CalculiX ccx. A 24 by 32 planar mesh supplies frozen laminar velocity.
A steady upwind scalar solve exchanges face temperatures and normal heat
fluxes with a 24 by 1 by 4 solid hexahedral mesh. One wall represents both
by symmetry. Properties are constant. The inlet is 300 K and both outer faces
are 350 K. The fluid energy check includes diffusive inlet leakage. The solid
check estimates heat input from the area-averaged through-thickness drop.
VeriPhysics requires a sub-millikelvin fixed-point residual and relative energy
imbalance below 0.001 within 20 exchanges, plus bounded outlet temperature,
positive transfer and hydraulic checks. These are numerical consistency checks.
Neither experiment establishes mesh independence or industrial validation.

## Rebuild a local multi-assembly project

Install the checkout with Python 3.12 and run from any working directory.

```bash
python -m pip install -e '.[cad-project]'
pinneapple cad project sample.ppcad --out runs --jobs 3
```

Or call the library directly.

```python
from pinneapple_design.cad_project import build_project
result = build_project("sample.ppcad", out="runs", jobs=3)
print(result["archive"], result["viewer"], result["identical"])
```

Use the cad extra and --no-usdz (usdz=False in Python) on systems without
OpenUSD wheels. Rebuilds use CadQuery without a remote provider or Blender.
The command creates a unique folder with group diagnostics, the export directory
and the ZIP. The exported input is private and included in the ZIP. Only share
it with people authorized to receive the design and source specifications.

A .ppcad v1 file is a ZIP with project.json and a trusted viewer.html template.
Optional reference.png and reference.md are copied, not recalculated.
No scripts from the input run during generation. Opening the viewer runs its
embedded JavaScript, so use only trusted projects. The viewer must contain a
single __DATA__ placeholder, replaced with the base64 gzip of the tessellated
parts and scene placements. For an example manifest see tests/test_cad_project.py.

- name, part keys and scene keys use ASCII identifiers.
- parts maps keys to a numeric scale and a spec accepted by cad generate.
- scenes maps names to lists of [part key, x, y, z] instances in mm.
- step maps each assembly selected for solid export to [solid count, X, Y, Z].
  Dimensions are the full axis-aligned spans in mm rounded to two decimals.
- color maps component labels without trailing digits to six-digit RGB hex.
  Optional glass lists translucent labels. mtime is the gzip timestamp in seconds.
- Optional sha256 is the expected final HTML checksum. A mismatch returns CLI
  status 1 and leaves outputs available. Remove or update the baseline after an
  intentional design change. Native CAD and compression library versions can
  change the bytes across platforms.

Every group is rebuilt. STEP assemblies must pass reimport, counts, dimensions
and overlap tests. Bounding boxes are screened at 1e-5 mm and the intersection
volume threshold is 1e-4 cubic mm. Scene-only layouts skip global collisions.
GLB and USDZ are exported in metres. report.json distinguishes viewer byte
identity from CAD checks. Archive, USD and STEP metadata can vary across runs.

## Text to interactive CAD

Install the cad-project extra. Supply a quoted description as one argument.

```bash
pinneapple cad "Crie uma central flash com 6 módulos em 2 fileiras, 16 tubos por módulo e 2 tanques de 8 m³"
pinneapple cad describe "Crie um tubo 30 x 24 x 100 mm" --no-usdz
```

```python
from pinneapple_design.cad_text import from_prompt

result = from_prompt("3 módulos com 18 tubos em 3 camadas e 4 bicos")
print(result["viewer"], result["archive"], result["plan"])
```

Local parsing uses patterns. Include explicit counts in digits. Supported fields include
`plataforma de 14 x 7 m elevada a 5 m`, `vasos de 3 x 2 x 2 m`,
`16 tubos de 25 mm com diâmetro interno de 22 mm e passo de 32 mm`,
`20 placas`, `12 coletores` and `40 painéis`. Unknown qualifiers can be ignored.
Review plan.json for defaults and inferred values in mm and cubic metres.
Fixture prompts retain the comparison route. Use describe to force text generation.

Open Design-3D.html in a WebGL 2 browser with DecompressionStream. Layout uses
simplified module envelopes. Select Evaporator for internal parts. Solar and PV
detail views show one unit each. The overall layout has no STEP audit.
Individual STEP exports are reimported and checked for dimensions, solid counts,
validity and interference. These conceptual models omit process routing and
engineering verification. The generated .ppcad is optional for subsequent replay.

Explicit --provider astra or --provider opus sends text to the configured provider
using the API credentials and model ID described above. The opt-in CAD MCP
tool cad_describe requires network permission for remote planning and defaults
to local execution with USDZ off.
