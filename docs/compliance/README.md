# Compliance records

The machine-checkable half of the compliance program (F0–F9). The policy is [`POLICY.md`](POLICY.md); everything
else here is a record the gate reads or writes.

| file | phase | what it is |
|---|---|---|
| [`POLICY.md`](POLICY.md) | F5 | the formal policy: licence classes, commercial boundary, provenance rules, acceptance criteria |
| [`inventory.json`](inventory.json) | F0 | repository, direct/transitive dependencies, solvers, models, datasets |
| [`SCAN.md`](SCAN.md) | F1 | how the ScanCode run was made and how findings are filtered |
| [`license_scan.json`](license_scan.json) | F1 | ScanCode results normalised into findings and a verdict |
| [`scan_triage.json`](scan_triage.json) | F1 | the findings the repository explicitly accepts, with a reason and an approver |
| [`scientific_implementations.json`](scientific_implementations.json) | F2 | the curated provenance record (source, commit, copyright, licence, attribution) |
| [`provenance_registry.json`](provenance_registry.json) | F2 | ledger + NOTICE + curated record, with the checks that must hold |
| [`commercial_profile.json`](commercial_profile.json) | F3 | what may ship in a commercial artifact, what is conditional and what is blocked |
| [`remediation.json`](remediation.json) | F3 | isolation, guards, pins, extras and solver interfaces, as measured |
| [`sbom/`](sbom/) | F4 | SPDX 2.3 and CycloneDX 1.5 documents for the release |
| [`THIRD_PARTY_REGISTRY.json`](THIRD_PARTY_REGISTRY.json) and [`.md`](THIRD_PARTY_REGISTRY.md) | F5 | every external component, its licence and its verdict |
| [`exceptions.json`](exceptions.json) | F6 | narrow, expiring exceptions a release may rely on (empty by default) |
| [`audit/`](audit/) | F8 | the ecosystem audit across the sibling repositories |

Commands (all offline against the committed records):

```bash
make compliance                      # the gate: supply chain, scan, provenance, profile, SBOM, registry
make compliance-commercial EXTRAS=gmsh # the stricter profile before a commercial release (research-only extra)
make compliance-release                # refuse a release with a blocker
make compliance-records INVENTORY_PYTHON=...   # regenerate the records
make compliance-scan SCANCODE_INPUT=...        # normalise a ScanCode run
make compliance-audit                  # the ecosystem audit
```

The commercial boundary in one line: **no GPL/AGPL component is bundled or installed by a commercial artifact;
Noether (ENPL) and the AB-UPT weights (CC-BY-NC) are research-only and blocked in commercial mode; a component
whose licence or provenance is not proven stays blocked.** The decisions of 2026-12-15 for Gmsh, TOST/OpenUSD and
Noether/AB-UPT are in [`LEGAL_DECISIONS.md`](LEGAL_DECISIONS.md); the Gmsh boundary is
[`ADR-0001`](../adr/ADR-0001-gmsh-license-boundary.md). Legal approval of anything not covered there remains a human
step recorded in `exceptions.json`, not something a script assumes.
