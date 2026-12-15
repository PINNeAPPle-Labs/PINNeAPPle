- The copyleft/Noether boundary is checked instead of asserted. `docs/licensing.md` corrects two claims: Gmsh's
  Python bindings load `libgmsh` in-process (the "separate program" wording was wrong; the reason the core stays
  Apache-2.0 is that no Gmsh code is copied or redistributed and it is a lazy, user-installed optional extra), and
  JAX-Fluids is imported in-process at call time rather than run as a separate executable (same reasoning; the
  extra is pinned to `b9774a1`). `commercial_profile.json` therefore marks Gmsh and JAX-Fluids **conditional** —
  never bundled or installed by a commercial artifact — and blocks `emmiai-noether` (ENPL), the AB-UPT weights
  (CC-BY-NC-4.0), research-only datasets and the proprietary Ansys/MATLAB executables. The profile gate verifies the
  Noether research-only guards and version pin, the JAX-Fluids git pin, the absence of any module-level `gmsh`,
  `jaxfluids` or `noether` import, and that `PINNEAPPLE_COMMERCIAL_MODE=1` refuses before importing.
- `scripts/mesh_generation_gallery.py` imports Gmsh inside `build_bracket()` instead of at module level, so the
  isolation check has no exception. `CONTRIBUTING.md` states the acceptance criteria (own work or compatible
  licence, NOTICE and ledger entry for adapted material, a tested floor and recorded licence for a new dependency,
  provenance for a new scientific implementation, `make compliance` green).
- `scripts/licensing/supply_chain.py` no longer counts the package's own self-references (`pinneapple[...]` in the
  extras) as dependencies, accepts a direct git requirement's commit as its tested "floor" (`git:<ref>`), and
  `--record` merges a new observation into the committed licence record instead of replacing it with a smaller
  environment's snapshot. The dependency records and `docs/licensing.md` table were re-recorded: 50 of 108 declared
  dependencies now have a licence observed, 58 remain unobserved and are named as such.
