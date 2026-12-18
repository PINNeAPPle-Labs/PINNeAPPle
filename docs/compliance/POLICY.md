# PINNeAPPle compliance policy

Status: **in force** (2026-12-15), version 1.0. This is the formal policy behind the automated checks in
`scripts/compliance/` and the notices in [`NOTICE`](../../NOTICE), [`docs/licensing.md`](../licensing.md) and
[`THIRD_PARTY_REGISTRY.json`](THIRD_PARTY_REGISTRY.json).

## 1. Scope and principles

The policy covers every repository of the PINNeAPPle ecosystem — the Apache-2.0 core library (PINNeAPPle), the
proprietary products (Studio / Engineering API, Veriphysics, SaaS), and the application, benchmark and research
repositories. It governs source code, dependencies (direct and transitive), external solvers, model weights and
datasets.

1. **Permission is proven, not assumed.** A component whose licence was not read or whose provenance is not
   recorded is **blocked for commercial distribution** until it is. Missing metadata is not "probably fine".
2. **Copyleft is a decision, not an accident.** GPL, AGPL and LGPL code is never copied into the core. A copyleft
   dependency is accepted only after it is written down in `docs/licensing.md` (or this policy) with the reason.
3. **Ideas are free, expression is not.** A method or formula may be reimplemented from a paper or from another
   program; source code may not be copied. Adapted code carries an entry in `NOTICE` naming the source, its commit,
   copyright and licence.
4. **The boundary is the distribution.** A GPL executable invoked as a separate process, or an optional GPL
   component the user installs separately and never receives from us, is treated differently from code bundled in
   an artifact. The commercial profile records the boundary per component.
5. **Evidence is machine-checkable.** Every obligation that can be checked by a script has one, and the gate that
   runs it is the same one that runs in CI and locally.

## 2. Licence classes

Licences are classified by `scripts/compliance/policy.py` (one table for the scan, the SBOM, the profile and the
VeriPhysics gate):

| Class | Examples | Bundled in commercial artifact | As separate process / user-installed optional | Provenance required |
|---|---|---|---|---|
| public-domain | CC0-1.0, Unlicense, 0BSD | allowed | allowed | no |
| permissive | MIT, BSD, Apache-2.0, ISC, PSF-2.0, Zlib, CC-BY-4.0, LicenseRef-TOST-1.0 (with conditions) | allowed (notice obligations) | allowed | yes for adapted code |
| weak-copyleft | LGPL-2.1/3.0, MPL-2.0, EPL, CDDL, EUPL, CC-BY-SA-4.0 | conditional (unmodified, replaceable library only) | conditional | yes |
| strong-copyleft | GPL-2.0, GPL-3.0 | **blocked** | conditional (never bundled; unmodified, separate) | yes |
| network-copyleft | AGPL-3.0 | **blocked** | conditional (separate, unmodified program only) | yes |
| commercial-restriction | BUSL-1.1, SSPL, Elastic-2.0, Commons Clause | **blocked** | **blocked** | legal review |
| non-commercial | LicenseRef-ENPL, LicenseRef-MNPL, CC-BY-NC-* | **blocked** | **blocked** | licence + record |
| proprietary | vendor EULA, commercial licensed software | **blocked** | blocked from distribution; runtime only if the user holds a licence | yes |
| unknown | unreadable metadata, custom licence not classified | **blocked** | **blocked** | named by a person first |

`LicenseRef-TOST-1.0` (OpenUSD's modified Apache-2.0 licence) was approved for commercial use with conditions on
2026-12-15: preserve LICENSE/NOTICE and attributions, use technical schema identifiers only for interoperability, do
not misuse third-party marks, do not imply Pixar/OpenUSD certification or endorsement, and verify assets, extensions
and additional dependencies separately. See [`LEGAL_DECISIONS.md`](LEGAL_DECISIONS.md).

A compound expression is evaluated per alternative: an `AND` set is as restrictive as its most restrictive member;
an `OR` set is as permissive as its most permissive alternative. A `WITH` exception added to a licence only adds
permissions and does not change its class.

## 3. Commercial profile (F3)

[`commercial_profile.json`](commercial_profile.json) is the list of components that may ship in a commercial
PINNeAPPle artifact, with the verdict for each:

* **allowed** — may be bundled (permissive or own code), with attribution/NOTICE obligations;
* **conditional** — may exist only under the stated isolation (separate process, or user-installed optional extra
  that is never in an artifact); **never** commercial-ready for a release artifact;
* **blocked** — must not be distributed in any form.

The automated profile (`scripts/compliance/commercial_profile.py --check`) verifies:

* every component's verdict recomputed by the policy from its licence and usage;
* **isolation**: no module-level `import gmsh`, `import jaxfluids` or `import noether` in any package or script —
  the imports live inside functions, behind the optional extras;
* **Noether (ENPL, non-commercial)**: research-only guard (`require_research_use`) in the bridge and trainer,
  `PINNEAPPLE_COMMERCIAL_MODE=1` raising before the package is imported, pinned version 2026.4.0 recorded in
  `pinneapple_neural/_licencas.py`, tests `test_noether_research_only.py` and `test_noether_pin.py`;
* **Gmsh (GPL-2.0-or-later)**: research-only optional extra (`pinneapple[gmsh]`), lazy import, never bundled —
  the bindings load `libgmsh` in-process, so no commercial artifact may install it; commercial deployments use the
  out-of-process CLI adapter (`PINNEAPPLE_GMSH_BACKEND=cli`) with a separately installed executable
  ([ADR-0001](../adr/ADR-0001-gmsh-license-boundary.md));
* **JAX-Fluids (GPL-3.0-only)**: optional separate research install pinned to `b9774a1` in `constraints/jaxfluids-research.txt`, lazy import, no code copied, never
  bundled;
* **extras**: every optional extra is classified commercial-ready, conditional, review (a dependency whose licence
  was never observed) or blocked (pulls Noether, JAX-Fluids or a non-commercial component). Only
  `commercial_ready` extras may be installed in a commercial artifact;
* **solver interfaces**: each `ExternalSolver` backend declares a licence requirement and invokes its solver
  across a process boundary; adapters not yet registered in the contract are named rather than assumed.

## 4. Provenance (F2)

Every scientific implementation must record, in [`provenance_registry.json`](provenance_registry.json) and
[`scientific_implementations.json`](scientific_implementations.json):

* **source project** and **source URL**;
* **source commit** (a git hash for code read from a repository; a package version when the component is a
  distribution; an explicit note when it is a model, a separate executable or a repository whose HEAD was not read);
* **licence** and the **copyright** line;
* **attribution**: where the notice lives (NOTICE, module docstring, `docs/licensing.md`);
* **usage mode** (modified / bundled / optional-dependency / separate-process / model-weights / dataset / own) and
  the resulting commercial verdict.

`ledger.json` (the 53 projects studied in the 2026 harvest) remains the backing record. Checks:

* every file named in `NOTICE` exists, and its block carries a source, a licence and a copyright line;
* every ledger finding with status `adapted` points at existing files and its project is named in `NOTICE`;
* no source with `policy: adapt` and a strong/network copyleft or non-commercial licence has code-level findings;
* a commercial-restriction licence with code-level findings is a **review**; OpenUSD/TOST-1.0 is the recorded
  exception, approved with conditions on 2026-12-15 (see [`LEGAL_DECISIONS.md`](LEGAL_DECISIONS.md));
* curated implementations missing a field, a path or a commit hash are reported; **only `verified` records are
  accepted for commercial distribution**, everything else stays blocked (the program's ressalva).

Manual proof of origin and legal approval of every scientific implementation can take longer than this
automated pass. That does not relax the rule: **a component whose compliance cannot be proven today remains
blocked for commercial distribution**.

## 5. Third-party material and contributions

**Inbound = outbound, no CLA, no required DCO sign-off.** A contribution is accepted under Apache-2.0 (for the
core) or under the repository's own licence (proprietary products receive contributions only under a written
agreement). Acceptance criteria:

1. the contribution is the author's own work or is compatible with the repository licence (permissive or a
   copyleft decision already written in `docs/licensing.md`); GPL/AGPL code is never copied;
2. any adapted material names the source, URL, commit, copyright and licence and gets a `NOTICE` entry and a
   ledger entry;
3. a new dependency has a tested minimum floor, a licence recorded in `docs/dev/dependency_licenses.json`, and a
   commercial profile verdict; an unobserved or unknown licence cannot enter a commercial-ready extra;
4. new scientific code states its source (paper/repository/commit) in the PR description; a reimplementation says
   so explicitly and is recorded in the provenance registry;
5. tests and a changelog fragment accompany a user-visible change; the compliance gate (`make compliance`) passes.

## 6. Automated controls (F0, F1, F4, F6, F7, F8)

| Phase | Script / gate | Output |
|---|---|---|
| F0 inventory | `scripts/compliance/inventory.py` | `docs/compliance/inventory.json` |
| F1 licence scan | ScanCode (external) + `scripts/compliance/scan_report.py` | `docs/compliance/license_scan.json`, `scan_triage.json` |
| F2 provenance | `scripts/compliance/provenance.py` | `docs/compliance/provenance_registry.json` |
| F3 profile | `scripts/compliance/commercial_profile.py` | `docs/compliance/remediation.json` |
| F4 SBOM | `scripts/compliance/sbom.py` | `docs/compliance/sbom/pinneapple-<ver>.spdx.json` and `.cdx.json` |
| F5 governance | this page, `NOTICE`, `THIRD_PARTY_REGISTRY.json`, `CONTRIBUTING.md` | committed |
| F6 automation | `scripts/compliance/gate.py`, `release_gate.py`; `make compliance` | CI workflow `.github/workflows/compliance.yml` |
| F7 VeriPhysics | `veriphysics/orchestrator/license_gate.py` + `POST /v1/license-gate` | tests in Veriphysics |
| F8 ecosystem | `scripts/compliance/audit_ecosystem.py` | `docs/compliance/audit/ecosystem_audit.json` |

### Scan policy (F1)

ScanCode runs over the repository's source (packages, scripts, tools, apps, benchmarks, tests). A detection is
**substantive** when it is an actual licence text, header or SPDX tag (rule relevance >= 80 and matched length
>= 10, or an explicit licence tag rule); bare-word matches such as the word "GPL" in a docstring or a test
fixture are counted apart. Allowed: public-domain and permissive. Weak copyleft: review. Strong/network
copyleft, non-commercial, commercial-restriction, proprietary and unknown: **blocked** unless a triage entry in
`scan_triage.json` records why it is not a finding (with approver and date). A stale triage entry fails the gate.

### Local gate (F6)

`python scripts/compliance/gate.py --check` runs all of the above offline against committed records;
`--commercial` adds the release-profile checks. `python scripts/compliance/release_gate.py` refuses a release
when a blocked component is in a commercial artifact, an SBOM is missing or mismatched, the scan has an
untriaged blocked finding, or the dependency/licence records are stale. `make compliance` wraps both.

## 7. Exceptions, review and ownership

* An exception (a blocked component accepted for a specific release) is written in
  `docs/compliance/exceptions.json` with component, justification, approver, expiry and scope — never just a
  triage comment in a PR. Until approved and listed there, the gate blocks.
* The licence record and the profile are reviewed when a dependency is added (`--record`, profile entry), at each
  release (`release_gate.py`), and on a quarterly cadence; the Noether pin fails the suite after one year
  (`test_noether_pin.py`).
* **Legal approval is a human step.** This policy and its scripts produce evidence and enforce what is
  machine-checkable; they do not substitute for counsel's decision on copyleft boundaries, trademark use or
  proprietary terms. Where this policy says **blocked pending legal review**, the component stays out of a
  commercial distribution until that decision is recorded.
