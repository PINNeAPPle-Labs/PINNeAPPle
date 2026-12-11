- **Engineering automation** (#1837): `pinneapple_industrial.automation` runs a CAD → mesh → solve → dataset → model
  → report job end to end and says exactly what it did. The steps are the library's own — the heat-sink geometry
  template through `pinneapple_autolab.factory.interfaces.TemplateGeometry` (its validity limits, exact volume and
  smallest feature, with the solid built only when the optional `cadquery` extra is there), the mesh a
  grid-convergence study allows (`pinneapple_autolab.study.mesh_study.choose_mesh`, observed order and GCI reported),
  the campaign (`campaign.run_campaign`, every design timed), the dataset with a leakage-safe split
  (`dataset.build_dataset` + `region_split`), the surrogate families at equal data (`benchmark`) and the report. What
  the module adds is the production machinery around them: **idempotency with a precise meaning** — a step's key is
  the SHA-256 of its name, the run's inputs, the keys it depends on and `PIPELINE_VERSION`, so a second run into the
  same folder recomputes nothing (each step `cached`, its solver-call counter zero), and `report.json`/`report.md` are
  byte-identical while wall times, timestamps and retries live in `journal.jsonl`/`timings.json`, outside the
  identity; **determinism**, verified by running the same inputs into a fresh folder and comparing the report bytes
  and the dataset digest; **retries that are bounded and named**, with only `TransientFailure` retried and the attempt
  count on the record; **failures recorded with their reason** — a refused geometry ends the run `failed`, names the
  limit it broke and marks every later step `skipped`; **role-aware approval points**, where the report step does not
  run until an `approver` signed it (`approve`/`refuse` in `approvals.json`), a viewer may not start a run, a
  signature from the wrong role is rejected, and a cancelled run keeps what it finished and resumes from the store.
  `label="MVP"`, `validated=False`, six limitations, and the Engineering API / remote cancellation / Studio pages are
  named as remaining rather than claimed. `python -m pinneapple_industrial.automation`.
