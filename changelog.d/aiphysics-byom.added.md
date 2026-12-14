- **External benchmark: aiphysics.org** — `pinneapple_arena.aiphysics` holds the platform's contract as data and checks a
  submission archive before an upload costs one. `BENCHMARKS` carries every accepted `benchmarkId` (36 across the 11
  problems) with the design inputs, the nodal fields (written to the mesh as `<name>_pred`) and the scalars each one
  scores, transcribed from the platform's published instruction file, submission guide, training-data page and FAQ on
  2026-12-14 — including the outputs the two pages spell differently, kept side by side as `alternatives` instead of
  resolved by guessing. `check_archive` reads a `.tar.gz`/`.tgz`/`.zip` without extracting it and reports what the
  platform would refuse: a `benchmarkId` that is not accepted (`airfrans-full`, `airfoil-2d`, `plate-with-hole`,
  `drivaerml-decimated`) or disagrees with the caller, a `schemaVersion` other than 1, an archive over the 1 GB
  compressed limit, the wrong layout (neither a `plugin/__init__.py` exposing exactly one `AIPhysicsModel` subclass with
  `describe_parameters`/`describe_outputs`/`run_inference`, nor an exported job with `modelMetadata.yaml`,
  `versions/<v>/versionMetadata.yaml`, `statistics/` and a checkpoint), an architecture name the export layout does not
  accept, and the directories the guide says to exclude (`logs/`, `evaluation/`, `cached_data/`, `wandb/`, `.hydra/`,
  training cases). `write_scaffold` writes `submission.json` and a runnable plugin with that benchmark's names already
  in place, leaving only the loader to the submitter, and `pack_directory` writes a deterministic `.tar.gz` (sorted
  members, fixed mtime and owner) so two packs of one tree have one digest. Command line:
  `python -m pinneapple_arena.aiphysics list | show | check | pack | scaffold`. What it does not do is score a model or
  promise acceptance: the Submit wizard is the authority, and the tests run the generated plugin against a stand-in for
  the platform's `aiphysics_eval` package so the scaffold is exercised rather than only parsed.
