- **aiphysics.org: the Mixing Tank pack, a POD-ROM on it, and a watcher for the published pages** —
  `pinneapple_arena.aiphysics.mixingtank` reads the platform's training export as arrays (`training.csv`,
  `cases/<case>/case_data.vtp`, `case_meta.yml`, cross-checked against each other) and fits a POD-ROM whose
  coefficients are registered on the (proportion, time) grid: shape-preserving cubic across the frames of each
  bracketing proportion, linear across proportion. Two guards run before the field is written, as the instruction file
  requires of a POD-ROM: density is clipped to the physical interval of the two-fluid mixture and the node that is void
  in every training case is restored instead of clipped. The module reports three things the published pages do not:
  that node (index 464, 0 kg/m³ in all 225 cases), that the volume-weighted mean is 5 to 10 kg/m³ above the naive
  `1000 + 150·mu`, and that a natural cubic overshoots below the light fluid between frames where PCHIP does not.
  Leave-one-out over the 163 interior cases: rel-L2 0.192 mean (median 0.153, p95 0.486), Density R² 0.961, against a
  0.133 / 0.989 projection error for the basis alone -- the gap is the registration, not the ROM.
  `pinneapple_arena.aiphysics.watch` re-reads the six published pages, extracts the ids and architecture names they
  carry, and compares them with the registry and with `contract_snapshot.json` (digests recorded on the contract
  date): an id a page gained but the registry lacks, an id no page lists any more, or an architecture name a page
  stopped carrying is drift and `--check` exits 1; a page that changed without changing its ids is reported as a
  change to read, not a failure. `pinneapple_arena.aiphysics` gains `mixingtank` (with those ROM pieces) and `watch`;
  page at `docs/benchmarks/aiphysics.md`. First submission made against the platform with this code:
  `mixingtank-scenario-holdout`, `PINNeAPPle POD-ROM`, archive 1.1 MB packed and checked here before upload.
