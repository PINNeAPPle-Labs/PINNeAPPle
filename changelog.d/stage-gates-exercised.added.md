The eleven stage gates of `pinneapple_veriphysics.stage_gates` are now exercised, not only resolved:
`tests/test_stage_gates_end_to_end.py` runs one real case per stage, and its last test fails when a stage in the
table has no case in the file — so the table cannot grow a promise nobody keeps.

Each case is the cheapest that still produces evidence: a STEP round trip of a `10×20×30` box (geometry); a view with
its error map built from the validation-lab example that carries a reference (mesh); a shipped preset that is clean
and the same preset with `dim=3` over two coordinates and an empty axis, which reports `dim-vs-coords` and
`empty-domain-bound` (problem); a trust card on the harmonic field `u = x + 2y` (solver); `run_gates` accepting a real
bundle with `integrity` passed (dataset); `run_surrogate_gates` over the same bundle (surrogate); a pin-fin
identifiability study turned into `fisher_rank` and per-parameter check records (inverse); a conformal uncertainty
framework assessed and gated into `uq.coverage` (uncertainty); `System.check()/order()` and one deliberate wiring
error (multiphysics); `Twin.validate()` answering inside and outside the calibrated envelope with `r2 = 1.0` (twin);
and a Darcy solver validated at `quick` level, producing checks and a decision (deployment).

Two things this pass found, both now asserted rather than assumed: a mesh view needs a **reference** — the field
alone produces no view, because the view is the error map a verdict is read from — and `Twin.validate` answers
`{"inside": ..., "outside": {input: [bool]}, "validation": {...}}`, which is what a caller has to read instead of a
bare boolean.
