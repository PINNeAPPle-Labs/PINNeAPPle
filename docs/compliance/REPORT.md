# Compliance audit — executive report

Date: **2026-12-15**. Branch: `feat/compliance-program` (core), `feat/license-provenance-gate` (Veriphysics),
`feat/compliance-gate` (Studio / Engineering API). Scope: the PINNeAPPle core library and every repository in the
workspace, including the Studio/Engineering API, Veriphysics, the SaaS products and the domain repositories.

The policy is [`POLICY.md`](POLICY.md). The records this report summarises are in this directory, and every number
below is reproducible with the commands in [`README.md`](README.md).

## 1. What was built

| phase | deliverable | state |
|---|---|---|
| F0 inventory | `inventory.json` + `scripts/compliance/inventory.py`: repository, 108 declared dependencies across 64 extras, resolved transitive set, 10 solver backends, 118 solver modules, 22 models, 18 datasets | done |
| F1 licence scan | ScanCode 33.0.0 over 7,221 source files + `license_scan.json` + `scan_triage.json` + `scan_report.py` | done |
| F2 provenance | `provenance_registry.json`: 53 harvest sources, 4 NOTICE blocks, 26 curated scientific implementations | done |
| F3 remediation | `commercial_profile.json` + `remediation.json`: Noether isolated and blocked, Gmsh and JAX-Fluids reviewed, solver interfaces checked | done |
| F4 SBOM | SPDX 2.3 and CycloneDX 1.5 for the resolved set (`sbom/`), validated with the official validators | done |
| F5 governance | `POLICY.md`, `THIRD_PARTY_REGISTRY.{json,md}`, `NOTICE` correction, `CONTRIBUTING.md` acceptance criteria, `exceptions.json` | done |
| F6 automation | `gate.py`, `release_gate.py`, `make compliance*`, `.github/workflows/compliance.yml`; the gate is also a step of `make gates` | done |
| F7 VeriPhysics | `veriphysics/orchestrator/license_gate.py`, `POST /v1/license-gate`, `GET /v1/license-gate/policy`, 32 tests, proprietary `LICENSE` and `THIRD_PARTY_NOTICES.md` | done |
| F8 ecosystem | `audit/ecosystem_audit.json` + `audit/ECOSYSTEM_AUDIT.md` over 42 checkouts | done |
| F9 validation | gate PASS, SBOMs validated, tests run, this report | done, with the open items in §5 |

## 2. Results of the automated audit

### 2.1 Licence scan (F1)

ScanCode read 7,221 files in packages, scripts, tools, apps, benchmarks, tests and CI configuration.

- **164 substantive findings**: 143 allowed (permissive/public-domain), **0 blocked**, 21 waived with a written
  reason. 735 keyword-only matches (the word "GPL" in a policy docstring, a licence id in a test) were counted
  apart, not as findings.
- The 21 waived findings are documentation, captured solver logs (CalculiX's own banner), catalogue metadata,
  licence-detection regular expressions and test fixtures — **no copyleft source code** was found in the tree.
  Each waiver names the file, the reason, the approver and the date in `scan_triage.json`; a stale waiver fails
  the gate.

### 2.2 Provenance (F2)

- **14 of 26** curated scientific implementations are `verified` (source URL, commit hash, copyright,
  attribution); **12 are `documented`** (a PyPI release, a model or a separate executable whose "commit" is a
  version or an explicit note) and **none is `unverified`**.
- The curated record covers the adapted code in `NOTICE` (stable-fluids: WebGL-Fluid-Simulation MIT + jax-cfd
  Apache-2.0; ETDRK4: VisualPDE MIT; field metrics: PDEBench MIT + The Well BSD-2; FMI headers: BSD-2) and the
  bridges (JAX-Fluids, Noether/AB-UPT, Gmsh, OpenFOAM, CalculiX, SU2, FEniCSx, Elmer, MOOSE, MBDyn, Ansys, MATLAB,
  OpenUSD, PhysicsNeMo, PhysicsNeMo-CFD, Earth2Studio).
- NOTICE, ledger and curated records agree with the tree; the gate fails if a NOTICE file disappears or an
  `adapted` ledger finding loses its attribution.
- **12 records are `documented`, not `verified`**, and **5 scientific components are blocked for commercial
  distribution** (Noether, AB-UPT weights, Ansys, MATLAB, and the TOST/OpenUSD review item). They stay blocked
  until the evidence or the legal decision is recorded.

### 2.3 Commercial profile (F3)

12 components: **5 blocked, 6 conditional, 1 allowed** (the core's own Apache-2.0 code).

| component | licence | verdict | boundary |
|---|---|---|---|
| `emmiai-noether` | ENPL (`LicenseRef-ENPL`) | **blocked** | research-only guard in bridge and trainer; `PINNEAPPLE_COMMERCIAL_MODE=1` raises before import; pinned 2026.4.0 |
| AB-UPT weights | CC-BY-NC-4.0 | **blocked** | never used to train or deliver client models |
| research datasets/models | non-commercial / unverified | **blocked** | `pinneapple_catalog.resources.require_allowed` refuses in commercial mode |
| Ansys Fluent, MATLAB | proprietary | **blocked** | runtime only on a machine where the user holds a licence; never distributed |
| `gmsh` | GPL-2.0-or-later | conditional | reviewed: bindings load `libgmsh` in-process; no code copied; lazy import; **never installed or bundled in a commercial artifact** |
| `jaxfluids` | GPL-3.0-only | conditional | git pin `b9774a1`; lazy import; no code copied; user-installed separately |
| `asyncua` | LGPL-3.0-or-later | conditional | unmodified, replaceable dependency |
| OpenCascade (transitive of `cadquery`) | LGPL-2.1 | conditional | optional geometry extra only |
| OpenFOAM, CalculiX | GPL-3.0 / GPL-2.0 | conditional | separate executables; decks/results are data |

Isolation checks: **zero module-level imports** of `gmsh`, `jaxfluids` or `noether` in any package or script
(the mesh-gallery script was corrected to import Gmsh inside its function). The commercial-mode probe passes.

Extras: 18 commercial-ready, 2 conditional (`geom`, `jaxfluids`), **1 blocked (`noether`)**, 43 in review because
one of their dependencies has no licence on record. A commercial release installs only the 18 ready extras —
`release_gate.py --commercial --extras cfd` refuses `cfd` (gmsh and unobserved dependencies), which is the
intended behaviour.

### 2.4 SBOM (F4)

SPDX 2.3 and CycloneDX 1.5 documents for `pinneapple 1.0.2`: 73 packages (root + 72 resolved dependencies, direct
and transitive) and 252 dependency relationships; the CycloneDX document has 72 components with purls and a
dependency graph. Both validate against `spdx-tools` (0 messages) and `cyclonedx-python-lib` (no errors). The 58
declared dependencies the recording environment did not have are named in the completeness block, not invented.
The Studio's inventory now emits SPDX as well as CycloneDX; its SPDX document validates with 0 messages.

### 2.5 Ecosystem (F8)

42 checkouts audited: **25 high-risk, 17 gaps, 0 compliant** (a repository with no licence file cannot be
compliant).

- **23 repositories have no licence file at the root**: `FURIO`, `PINNeAPPle-CFD`, `PINNeAPPle-Labs.github.io`,
  `PINNeAPPle-OS`, `PINNeAPPle-Research`, `PINNeAPPle-Simr`, `PINNeAPPle-SplashCFD`, `PINNeAPPle-Talk`,
  `PINNeAPPle-apps`, `PINNeAPPle-arena`, `PINNeAPPle-casos-de-sucesso`, `PINNeAPPle-creator`, `helm`, `liminal`,
  `physcurator`, `physicsnemo-notes`, `pinneapple-labs-site`, `pinneapple-lead-engine`, `real-physics-challenge`,
  `reality2physics`, `tempest-nn`, `veriphysics` (fixed on its branch, not yet merged) and `PINNeAPPle/saas`.
- **Studio / Engineering API**: proprietary licence and notices exist, the CycloneDX SBOM is committed, but its
  current resolved environment contains **GPL components (`gmsh`, `resdata`) and unreadable metadata**; the
  inventory gate classifies them as `refuse`/`unknown`. The product declares `gmsh` in its `mesh` extra. This is
  a real boundary finding: the released image must not install Gmsh in-process. The committed snapshot was left
  untouched rather than replaced with a failing one; the finding is recorded here and in the ecosystem audit.
- **Veriphysics**: now has a proprietary `LICENSE`, `THIRD_PARTY_NOTICES.md`, `docs/COMPLIANCE.md` and the
  License & Provenance Gate on its branch; it still has no committed SBOM.
- **SaaS (`PINNeAPPle/saas`)**: deliberately untracked in the core checkout, no licence, no notices, no SBOM —
  high-risk until it is versioned and licensed.
- **`forkes/`**: 5 external clones (PICT, hypy, ras2fim, DMOD, bespokebpv7) are out of scope and were not
  audited; they are third-party work, not PINNeAPPle code.
- The core's own branch (`wt-compliance-core`) has the full record set and no audit problem; its only gaps are the
  uncommitted work in this branch and the restricted optional extras, which are covered by the profile.

### 2.6 Gates (F6/F7)

- `gate.py --check`: **PASS** on all seven steps (supply chain, scan, provenance, commercial profile, SBOM,
  third-party registry, governance).
- `release_gate.py` (library): **no blocker**. `release_gate.py --commercial --extras cfd`: **refused** with the
  named reasons. `release_gate.py --commercial --extras viz` (a ready extra) would pass; the exception list is
  empty, as it should be by default.
- Tests: 71 core compliance/licensing tests pass; 32 Veriphysics gate and HTTP tests pass; 20 Studio licence
  tests pass. The pre-existing `tests/test_jaxfluids_bridge.py` cannot run in the recording environment because
  JAX is not installed there — an environment gap, not a change in this branch.
- `supply_chain.py --check` now passes after fixing two real defects: the package's own `pinneapple[...]` extra
  references were counted as dependencies, and a direct git requirement (`jaxfluids @ ...@b9774a1`) had no tested
  floor. The licence record was merged rather than overwritten: 50 of 108 declared dependencies observed, 58
  named as unobserved.

## 3. Findings that changed the tree

1. **Gmsh is not a separate program.** The Python bindings load `libgmsh` into the process; the wording in
   `docs/licensing.md` was corrected. The core stays Apache-2.0 because Gmsh is never copied or redistributed and
   is an optional, lazy, user-installed extra; **no commercial artifact may install it**.
2. **JAX-Fluids is imported in-process at call time**, not run as a separate executable; same reasoning, with the
   git pin recorded and checked. It is never bundled.
3. **Noether/AB-UPT are research-only** (ENPL + CC-BY-NC-4.0). The guard, the version pin and the commercial-mode
   refusal are now machine-checked, not only documented.
4. **`scripts/mesh_generation_gallery.py` imported Gmsh at module level**; it now imports it inside
   `build_bracket()`, so the isolation rule has no exception.
5. **The dependency records were stale** (missing xgboost/lightgbm/catboost floors, self-references counted,
   git pin without a floor); the record was corrected and merged, and the gate that reads it is green.
6. **The licence scan turns up 0 copyleft code findings**; the 21 matches that remain are waived with a reason.
   The scan is now a gate, not a report nobody reads.

## 4. Evidence

| evidence | path |
|---|---|
| policy | `docs/compliance/POLICY.md` |
| inventory | `docs/compliance/inventory.json` |
| scan method + triage | `docs/compliance/SCAN.md`, `license_scan.json`, `scan_triage.json` |
| provenance | `docs/compliance/provenance_registry.json`, `scientific_implementations.json` |
| commercial profile + remediation | `docs/compliance/commercial_profile.json`, `remediation.json` |
| SBOM (SPDX + CycloneDX) | `docs/compliance/sbom/` |
| third-party registry | `docs/compliance/THIRD_PARTY_REGISTRY.{json,md}` |
| exceptions | `docs/compliance/exceptions.json` (empty) |
| ecosystem audit | `docs/compliance/audit/ecosystem_audit.json`, `ECOSYSTEM_AUDIT.md` |
| gate and release commands | `scripts/compliance/`, `Makefile` (`make compliance*`), `.github/workflows/compliance.yml` |
| Veriphysics gate | `veriphysics/orchestrator/license_gate.py`, `tests/test_license_gate*.py`, `docs/LICENSE_PROVENANCE_GATE.md` |

## 5. Open items and the ressalva

These are **not** closed by this pass, and each one blocks a commercial distribution until it is:

1. **Legal approval** of the copyleft boundary (Gmsh in-process, JAX-Fluids as an optional dependency, OpenFOAM/
   CalculiX as separate executables), of the TOST/OpenUSD name use, and of the Noether/AB-UPT terms. The policy
   records them as conditional/blocked; counsel's decision is a human step.
2. **Manual proof of origin** for the 12 `documented` scientific implementations (a commit hash or a signed
   statement) — they stay out of a commercial release until `verified`.
3. **58 declared dependencies with no licence on record.** They are named as unobserved, not assumed permissive;
   the extras that contain them are in review and cannot enter a commercial artifact.
4. **Studio / Engineering API**: the `gmsh`/`resdata`/unreadable components in the resolved environment must be
   resolved (remove from the image, isolate as a separate tool, or record an approved exception) before a
   commercial release; the committed SBOM must be regenerated from the cleared environment.
5. **This branch's records are not merged yet.** The core's `PINNeAPPle` checkout shows "no committed SBOM" and
   the Veriphysics and Studio main branches still show the pre-branch state until the branches merge.
6. **23 repositories without a licence file, the untracked SaaS directory, and the absence of SBOMs in all but
   the Studio and this branch.** The policy now names them; choosing a licence is the rights holder's decision,
   not a script's.
7. **No legal opinion is implied by any of these documents.** The scan, the SBOMs and the gates are evidence and
   enforcement of what is machine-checkable; they do not certify compliance.

**Ressalva enforced:** a component whose licence or provenance is not proven stays **blocked for commercial
distribution**. That is why the commercial profile has 5 blocked components and 43 extras in review, and why the
release gate refuses `--commercial --extras cfd` today.
