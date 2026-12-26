# Engineering design preview

Install with Python 3.12 and `python -m pip install ".[cad-project]"` from a checkout.
The existing cad describe tool handles conceptual plant layouts. Use cad design
for a two-vessel water transfer or a parametric solid.

```bash
pinneapple cad design "Conecte 2 vasos com vão de 4 m, vazão de 60 L/min e obstáculo [1500,-200,0,2500,200,2100]" --optimize
pinneapple cad design "loft 40 x 24 x 110 mm @ 35"
pinneapple cad design --source requirements.pdf
pinneapple cad design --replay engineering.json --reference assembly.step
```

```python
from pinneapple_design.cad_engineering import design

result = design("2 tanks span 4 m flow 60 l/min", optimize=True)
print(result["viewer"], result["archive"])
```

Open assembly.html locally. Check engineering.json before using the model.
Version 1 supports water_transfer and assembly. Transfer stores parameters,
provenance, grouping, material assumptions, port connections and the derived route.
Replay rebuilds from parameters and recomputes the route and hierarchy. A transfer
replay also records the earliest reported source checksum and per-field attribution
in `replay_lineage`,
without changing the existing `replay` lock semantics. The top-level
`source_sha256` remains the exact input-manifest checksum. Repeated replays
retain the lineage. `source_kind` is `original` when the original reported
metadata is complete, `legacy-replay` when a prior manifest reports replay
attribution, or `incomplete` when the source metadata is absent or partial.
These are metadata classifications, not independent authentication; absent
values remain null, and malformed lineage is rejected before CAD execution.
An assembly stores a CAD Studio spec with parameters, components and constraints.
Its transformed primitives, spline lofts and cuts use the same bounded resolver.
Generic solids have no assigned physics. bom.json lists solid metrics including
obstacles. report.json records repairs, routing, diameter trials and STEP checks.

Local extraction accepts two tanks or vessels, labelled values (span in mm/cm/m,
bore, wall and clearance in mm/cm, flow in L/min or m³/h, pressure in bar/kPa,
inlet and ambient in C), and obstacle boxes in mm in xmin,ymin,zmin,xmax,ymax,zmax
order. Portuguese labels include vão, diâmetro interno, espessura, folga, vazão,
pressão, entrada, ambiente and obstáculo. Span is the port gap. Unknown text may
be ignored. Documents must be plain text, Markdown, labelled CSV or text PDF.
No OCR or drawing dimension inference. Remote --provider astra or opus sends
the prompt and extracted document text to the configured API. Use --model or
PINNEAPPLE_ASTRA_MODEL / PINNEAPPLE_OPUS_MODEL and the corresponding API key.
Review inferred fields. Tool cad_design is available with PINNEAPPLE_MCP_CAD=1.
MCP requires --allow-network for remote providers and accepts no file paths.

## Model limitations

The local catalog exposes vessel, plate, flange, gasket, pipe and reducer via
cad_network.component(kind, validate({})). Dimensions are conceptual. Routing
tests straight and single-axis rectangular bypasses around expanded boxes.
A failure does not establish that every possible route is blocked.
OpenCascade checks validity, interference and hollow sweep volume. STEP checks
compare solid count, bounds within 0.01 mm and relative total volume within
1e-5. They cannot establish geometric equivalence or reconstruct features from STEP.

The reduced model assumes steady water, constant properties, smooth pipe
Darcy friction, K=1.1 per turn, internal convection, radial wall conduction,
external convection and ideal pressure-only cylinder hoop stress. Consult
correlation_warning and feasible. No CFD, stress concentrations or weld checks.
Optimization minimizes a heuristic mass in kg plus 8 kg/W times hydraulic
power with velocity at most 3 m/s and loss below supplied pressure. A supplied
bore is fixed. This is a screening exercise and requires engineering review.

Run `python -m pytest tests/test_cad_engineering.py` for analytical volume and
laminar pressure checks, mocked providers, replay and negative cases. These
are internal regression tests. Independent industrial validation remains open.
