- `pinneapple_data.case_provenance`: the join that was missing. `Provenance.solver_version` was written in one place in
  the whole repository and `Provenance.config` was never written at all, while the parsers that can fill both already
  existed. `provenance_from_case(case_dir)` reads an OpenFOAM case or a CalculiX deck through
  `simulation_metadata.extract`, and returns the manifest's `Provenance` with the parsed case in `config`, one
  `FileRef` with the full SHA-256 per file the parser used, the solver named (`openfoam-icoFoam`, `calculix-ccx`) and
  the version read from `WM_PROJECT_VERSION`/`CCX_VERSION` -- or left **empty** when the environment does not know it,
  because an invented version cannot be caught later and an absent one can. The mesh counts and the hash of the
  polyMesh file ride in `attributes["mesh"]`, which is what the minimal provenance record asks a meshed solver for.
- `pinneapple_data.dataindex`: the three questions a collection of datasets raises, answered. `DataIndex.scan(root)`
  opens every container through `FieldStore` and reports duplicates (the same **arrays** under two manifests, by
  content digest), identical files, broken containers with their problems -- reported, never repaired -- declared
  versions, licence problems and a coverage count. `duplicates()` is the one that matters: the same 539 fields under
  two titles were counted twice in a campaign report. `near_duplicates(tol)` is a different question, and says so.
- Dataset versions, which did not exist: `dataset_version`/`with_dataset_version`/`bump_version`/`compare_versions`
  over `MAJOR.MINOR.PATCH`, stored at `metadata["dataset.version"]`. Deliberately **not** a new manifest field: the
  digest is computed over the canonical manifest, so a new field would change the digest of every bundle already on
  disk -- the 89 LPM model cards among them -- and a dataset that stops verifying because the library grew a field is
  a worse failure than a version one level deeper.
- A licence is checked against the identifiers the collection can tell apart (`spdx_problem`): `"cc-by-4.0"` and
  `"MIT OR Apache-2.0"` pass, `"CC BY 4.0"` is reported with the identifier it should have been, `"unknown"` is
  reported as blocking distribution, and `LicenseRef-*` is accepted for the proprietary cases.
- The two `Provenance` in this package are no longer two vocabularies: `provenance.from_manifest(rich)` derives the
  minimal reproducible record from the schema's rich one and refuses to invent the hash it cannot derive.
