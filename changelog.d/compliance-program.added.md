- The compliance program (F0–F9) is now infrastructure, not a document. `docs/compliance/POLICY.md` states the
  licence classes, the commercial boundary, the provenance requirements and the acceptance criteria; the scripts in
  `scripts/compliance/` are the machine-checkable half and each phase writes a record the next one reads:
  `inventory.py` (repository, direct and transitive dependencies, solvers, models, datasets), `scan_report.py`
  (ScanCode detections normalised into findings, with bare-word matches counted apart and an explicit triage file),
  `provenance.py` (the 53-project harvest ledger + NOTICE + the new curated `scientific_implementations.json`),
  `commercial_profile.py` (isolation AST checks, Noether guards and pin, JAX-Fluids git pin, per-extra verdicts, a
  runtime commercial-mode probe), `sbom.py` (SPDX 2.3 and CycloneDX 1.5 for the resolved set), `third_party.py` (the
  registry of every external component) and `release_gate.py` (the release blocker, with expiring exceptions in
  `docs/compliance/exceptions.json`). `make compliance` runs the gate; `make compliance-records` regenerates the
  records; `make compliance-audit` walks the sibling repositories. The gate is also a CI job
  (`.github/workflows/compliance.yml`) and a step of `make gates`.
- The records themselves are committed: `docs/compliance/inventory.json`, `license_scan.json`, `scan_triage.json`,
  `provenance_registry.json`, `commercial_profile.json`, `remediation.json`, `sbom/pinneapple-1.0.2.*`,
  `THIRD_PARTY_REGISTRY.{json,md}` and `audit/ECOSYSTEM_AUDIT.md`. The ecosystem audit covers 40 checkouts (core,
  products, domain repositories, the untracked `saas/` directory and the compliance worktree), classifies each as
  compliant / gaps / high-risk and names the 23 without a licence file, without inventing one for them.
- Veriphysics gained the **License & Provenance Gate** (`veriphysics/orchestrator/license_gate.py`,
  `POST /v1/license-gate`, `GET /v1/license-gate/policy`, plus a proprietary `LICENSE` and
  `THIRD_PARTY_NOTICES.md`): a component is eligible only when its licence class permits the usage **and** its
  provenance is complete; missing fields come back as `unknown`, which is blocked.
