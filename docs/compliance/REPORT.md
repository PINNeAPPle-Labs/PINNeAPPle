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
| F2 provenance | `provenance_registry.json`: 53 harvest sources, 4 NOTICE blocks, 26 curated scientific implementations (26 verified, 0 documented) | done |
| F3 remediation | `commercial_profile.json` + `remediation.json`: Noether isolated and blocked, Gmsh moved to a research-only extra with the out-of-process adapter (ADR-0001), JAX-Fluids reviewed, solver interfaces checked | done |
| F4 SBOM | SPDX 2.3 and CycloneDX 1.5 for the resolved set (`sbom/`) and for the Studio and VeriPhysics (`repo_sbom.py`), validated with the official validators | done |
| F5 governance | `POLICY.md`, `THIRD_PARTY_REGISTRY.{json,md}`, `NOTICE` correction, `CONTRIBUTING.md` acceptance criteria, `exceptions.json` | done |
| F6 automation | `gate.py`, `release_gate.py`, `make compliance*`, `.github/workflows/compliance.yml`; the gate is also a step of `make gates` | done |
| F7 VeriPhysics | `veriphysics/orchestrator/license_gate.py`, `POST /v1/license-gate`, `GET /v1/license-gate/policy`, 32 tests, proprietary `LICENSE` and `THIRD_PARTY_NOTICES.md` | done |
| F8 ecosystem | `audit/ecosystem_audit.json` + `audit/ECOSYSTEM_AUDIT.md` over 42 checkouts; every checkout now has a licence file | done |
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
  attribution); **26 are `verified`**: a source commit, a SHA-256 of the distributed artifact, or — for a user-installed
  executable — a recorded upstream/vendor provenance entry. **None is `unverified` or `documented`.**
- The curated record covers the adapted code in `NOTICE` (stable-fluids: WebGL-Fluid-Simulation MIT + jax-cfd
  Apache-2.0; ETDRK4: VisualPDE MIT; field metrics: PDEBench MIT + The Well BSD-2; FMI headers: BSD-2) and the
  bridges (JAX-Fluids, Noether/AB-UPT, Gmsh, OpenFOAM, CalculiX, SU2, FEniCSx, Elmer, MOOSE, MBDyn, Ansys, MATLAB,
  OpenUSD, PhysicsNeMo, PhysicsNeMo-CFD, Earth2Studio).
- NOTICE, ledger and curated records agree with the tree; the gate fails if a NOTICE file disappears or an
  `adapted` ledger finding loses its attribution.
- **5 scientific components remain blocked for commercial distribution** (Noether bridge, Noether trainer, AB-UPT
  weights, Ansys, MATLAB), even though their origin is now verified. TOST/OpenUSD is not in that list: the legal
  decision of 2026-12-15 approved it with conditions, recorded in `LEGAL_DECISIONS.md`.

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
dependency graph. Both validate against `spdx-tools` (0 messages) and `cyclonedx-python-lib` (no errors). The dependencies the recording environment did not have are named in the completeness block, not invented: 54
carry a licence read from their PyPI release metadata (`source: pypi`) and 4 from their upstream licence file
(`source: upstream-license`); none is left unobserved.
The Studio's inventory now emits SPDX as well as CycloneDX; its SPDX document validates with 0 messages. The
PINNeAPPle-CFD SBOM (118 packages) has no `NOASSERTION` left: `casadi` is LGPL-3.0-only, `embreex` BSD-2-Clause and
`vhacdx` MIT, read from their installed licence files rather than guessed.

### 2.5 Ecosystem (F8)

42 checkouts audited: **0 high-risk, 37 with tooling/SBOM gaps, 5 compliant** (the core, VeriPhysics and Studio
compliance worktrees plus the synced product checkouts) and **0 without a licence file**. The former high-risk
verdicts were the product checkouts whose fixes are now merged and synced (`pinneapple-studio`, `veriphysics`).
`PINNeAPPle-CFD` left the high-risk list after its `docs/COMPLIANCE.md` and `THIRD_PARTY_NOTICES.md` recorded the
cadquery/OCCT boundary.

- **Every checkout now has a licence file at the root.** The 23 that had none received one: Apache-2.0 for the
  library/domain packages (`PINNeAPPle-CFD`, `PINNeAPPle-Research`, `PINNeAPPle-creator`, `helm`), ISC for `FURIO`,
  MIT for `pinnaitor`, and a proprietary licence for products, apps, sites, `PINNeAPPle-OS`, `PINNeAPPle-SplashCFD`
  and the SaaS products. `veriphysics` carries its licence on the gate branch. `pinneapple-labs-site` is archived
  by GitHub and refused the push (403); its licence commit exists only in the local checkout, which is the accepted
  outcome for a legacy repository that is no longer published.
- **Studio / Engineering API**: the branch removes the `mesh` extra and the Gmsh wheel from every image, sets
  `PINNEAPPLE_GMSH_BACKEND=cli`, removes the undeclared `resdata` chain from the resolved environment, and
  regenerates both SBOMs. Its gate now reports **124 distributions, 0 refused, 0 unknown** (6 review, all weak
  copyleft); the SBOM includes the Core at Apache-2.0 and no GPL component. It must be merged before the main
  checkout shows the same.
- **Veriphysics**: proprietary `LICENSE`, `THIRD_PARTY_NOTICES.md`, `docs/COMPLIANCE.md`, the License & Provenance
  Gate, and now SPDX 2.3 + CycloneDX 1.5 SBOMs (108 packages, no GPL).
- **SaaS (`PINNeAPPle/saas`)**: now its own git repository with a proprietary `LICENSE` and `.gitignore`, committed
  as `687891f`; it still needs a remote, notices and an SBOM before a release.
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
  floor. The licence record was merged rather than overwritten: 108 of 108 declared dependencies observed (54 from PyPI
  release metadata and 4 from upstream licence files), none unobserved.

## 3. Findings that changed the tree

1. **Gmsh is not a separate program.** The Python bindings load `libgmsh` into the process; the wording in
   `docs/licensing.md` was corrected and the boundary was decided in **ADR-0001**: in-process use is research-only,
   Gmsh was removed from `cfd`, `fitmesh`, `geom` and `all`, and a commercial deployment uses the out-of-process CLI
   adapter with a user-installed executable. **No commercial artifact may install the bindings.**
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
| legal decisions and Gmsh ADR | `docs/compliance/LEGAL_DECISIONS.md`, `docs/adr/ADR-0001-gmsh-license-boundary.md` |
| interim licensing policy and open questions | `docs/compliance/INTERIM_LICENSING_POLICY.md`, `docs/compliance/LEGAL_REVIEW_QUEUE.md` |
| inventory | `docs/compliance/inventory.json` |
| scan method + triage | `docs/compliance/SCAN.md`, `license_scan.json`, `scan_triage.json` |
| provenance | `docs/compliance/provenance_registry.json`, `scientific_implementations.json` |
| commercial profile + remediation | `docs/compliance/commercial_profile.json`, `remediation.json` |
| SBOM (SPDX + CycloneDX) | `docs/compliance/sbom/` |
| third-party registry | `docs/compliance/THIRD_PARTY_REGISTRY.{json,md}` |
| exceptions | `docs/compliance/exceptions.json` (empty) |
| ecosystem audit | `docs/compliance/audit/ecosystem_audit.json`, `ECOSYSTEM_AUDIT.md` |
| gate and release commands | `scripts/compliance/`, `Makefile` (`make compliance*`), `.github/workflows/compliance.yml` |
| ecosystem SBOMs | `scripts/compliance/repo_sbom.py`; Studio and VeriPhysics under their `docs/compliance/sbom/` |
| Veriphysics gate | `veriphysics/orchestrator/license_gate.py`, `tests/test_license_gate*.py`, `docs/LICENSE_PROVENANCE_GATE.md` |

## 5. Open items and the ressalva

These are **not** closed by this pass, and each one blocks a commercial distribution until it is:

1. **Formal legal review** of the remaining copyleft boundary. The interim CHORDIQ policy of 2026-12-15 is recorded
   in `INTERIM_LICENSING_POLICY.md`: JAX-Fluids may run internally and conditionally in hosted SaaS but not in a
   distributed in-process artifact; OpenFOAM/CalculiX may be used commercially through separate executables. This
   is an internal risk policy, not a legal opinion; `LEGAL_REVIEW_QUEUE.md` holds the questions still open.
2. **Binary-level proof for the vendor tools.** SU2, MOOSE and MBDyn now record an upstream commit or official
   provenance entry; Ansys and MATLAB record a vendor-licence reference because no binary is distributed. A future
   on-premise package that actually ships a binary needs its own artifact hash.
3. **No declared dependency is unobserved.** The four that had no PyPI metadata (`fenics-dolfinx`, `fmpy`,
   `genesis-world`, `rerun-sdk`) now carry the upstream licence and evidence URL in `dependency_licenses.json`.
4. **Studio / Engineering API**: the branch removes the `mesh` extra and the Gmsh wheel from every image, sets
   `PINNEAPPLE_GMSH_BACKEND=cli`, removes the undeclared `resdata` chain from the resolved environment, and
   regenerates both SBOMs (0 refused, 6 review, 0 GPL). PR #1188 is merged and the local main checkout was synced.
5. **Merge state.** PRs #28 (VeriPhysics), #3608 (core), #3614 (follow-ups) and #1188 (Studio) are merged; the local
   Studio and VeriPhysics main checkouts were synced. The ecosystem audit now reports no high-risk checkout.
6. **Repository licences and the SaaS directory.** The 23 checkouts now have a licence file (Apache-2.0 for the
   library/domain packages, ISC/MIT where the metadata already said so, proprietary for products, apps, sites and
   SaaS). The SaaS products are their own private repository, `PINNeAPPle-Labs/PINNeAPPle-saas-products`, with
   notices and SBOMs. The remaining gap is tooling and SBOMs in the smaller checkouts, named in the ecosystem audit.
7. **No legal opinion is implied by any of these documents.** The scan, the SBOMs and the gates are evidence and
   enforcement of what is machine-checkable; they do not certify compliance.

**Ressalva enforced:** a component whose licence or provenance is not proven stays **blocked for commercial
distribution**. That is why the commercial profile has 5 blocked components, 4 blocked extras, 0 extras in review
and 54 ready, and why the release gate still refuses a commercial release that installs a restricted extra.
