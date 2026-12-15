# Legal decisions recorded for the compliance program

These are decisions of the copyright holder, recorded so that the automated gates have an explicit basis. They do
not replace advice from counsel; they state the position the project applies until counsel or a signed agreement
changes it.

## 1. Gmsh — 2026-12-15

- PINNeAPPle core remains Apache-2.0; no Gmsh code is copied or redistributed.
- In-process use of the Python bindings is not automatically compliant. It is restricted to research and
  development under GPL-2.0-or-later.
- Gmsh is removed from extras intended for commercial distribution until there is legal certainty.
- The preferred integration is out-of-process: a separately installed `gmsh` executable, invoked as a subprocess,
  exchanging standard files.
- No commercial artifact may install, bundle or load Gmsh in-process without a new formal review.
- Recorded in [`ADR-0001`](../adr/ADR-0001-gmsh-license-boundary.md).

## 2. TOST-1.0 / OpenUSD — 2026-12-15

- Commercial use is authorised under the TOST conditions.
- Using technical schema identifiers such as `UsdPhysics` solely for interoperability does not require an additional
  commercial licence, provided there is no trademark misuse.
- Redistribution must preserve the LICENSE, NOTICE and attributions.
- No third-party logo or trademark may be used without authorisation.
- Nothing may imply Pixar/OpenUSD certification, partnership or endorsement.
- Assets, extensions and additional dependencies must be verified separately.
- PINNeAPPle original code remains Apache-2.0.

The compliance policy classifies `LicenseRef-TOST-1.0` as permissive for this project's own interoperability code.
The conditions above remain obligations and are recorded in the curated provenance entry for `UsdPhysics`.

## 3. Noether and AB-UPT — 2026-12-15

- Commercial use remains blocked until a formal commercial contract with Emmi AI is proven.
- No internal change may convert, relicense or circumvent ENPL or CC-BY-NC-4.0.
- The block covers commercial products, SaaS, production APIs, client deliveries and commercial PoCs, even when
  offered free of charge.
- Research and benchmarking are allowed only within the limits of the applicable licences.
- The approved alternative is a clean-room implementation of the architectures described in the papers, without
  reusing restricted code, weights or other artifacts, subject to an independent IP evaluation.

The runtime guard (`PINNEAPPLE_COMMERCIAL_MODE=1`) and the commercial profile keep both components blocked. A
recorded commit or model revision proves origin; it does not grant commercial rights.

## 4. General rule

No dependency with a commercial restriction may enter a CHORDIQ commercial artifact without formal authorisation
and documentation of the applicable permissions. A component whose compliance cannot be proven remains blocked for
commercial distribution.
