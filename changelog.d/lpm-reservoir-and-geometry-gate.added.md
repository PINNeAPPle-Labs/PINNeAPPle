- `pinneapple_neural.lpm_real_reservoir`: `pp_reservoir_opm`, a design space whose reference is a **campaign of ours**
  read back from the dataset it wrote — eleven SPE10 Model 1 scenarios solved by OPM Flow 2026.04 (`simr-opm:2026.04`,
  deck `SPE10_MODEL1_CP.DATA`, sha-256 `a321465e…`), 50 report steps each, pressure (MPa) and the two saturations in
  400 of the 2,000 cells of the slice. `specs()` returns 11 × 49 designs (the initial report step is identical in all
  eleven scenarios — 0 Pa of difference — so it teaches nothing about the scenario) with the campaign's own split, `published_split`
  puts the two validation scenarios on the training side (they chose the model, so they cannot be the evidence) and
  keeps the two test scenarios as the held-out, and the three permeability scalars the campaign sampled go into the
  conditioning vector — without them two scenarios would be one design with two different fields. The card says what
  the family does not learn: the grid is identical across scenarios, so the geometry carries nothing and the hidden
  realisation is the floor of the error. `PINNEAPPLE_LPM_RESERVOIR` points at the dataset; without it the family says
  so instead of inventing a field.
- `pinneapple_neural.lpm_stages.validity`: the **gate every design passes before it is written**. Three layers — the
  point cloud (finite, non-degenerate, and an extent that is a plausible fraction of the declared
  `characteristic_length_m`, which catches a millimetre/metre mix-up), the mesh for the families that write one
  (zero-area triangles, non-manifold edges, faces pointing at vertices that do not exist), and the **solver's** own mesh
  (`checkMesh` for OpenFOAM, the CPE4 signed areas and corner quality for CalculiX) — with two severities: a reason
  refuses the design and lands in the manifest's `failed` tagged with the gate that refused it, a note is recorded beside
  the design in `gate_notes` without refusing anything. The dataset manifest gains `design_gate`,
  `n_rejected_by_geometry` and the per-design verdict, and `benchmarks.lpm_audit` runs the same gate over datasets that
  were written before it existed.
- `lpm_meshes.weld` drops the triangles that collapse in the weld. `pp_antenna`'s sphere of directions welds its pole
  rows into a single vertex, which left 32 zero-area triangles, 34 non-manifold edges and 33 shells — the surface the
  report drew was not a sphere. It is one now, and the gate above is what found it.
- `benchmarks.lpm_audit`: `python -m benchmarks.lpm_audit --out <campaign>` walks every `manifest.json` under a campaign,
  asks the family for each design's geometry again and writes `gate_audit.json` beside the manifest — the same gate,
  without re-solving a field, so a campaign that began before the gate existed can still be audited.
