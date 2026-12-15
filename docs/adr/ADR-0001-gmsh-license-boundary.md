# ADR-0001 — Gmsh licence boundary

- **Status:** accepted
- **Date:** 2026-12-15
- **Decision owner:** copyright holder of PINNeAPPle and CHORDIQ
- **Supersedes:** the earlier wording that treated the Gmsh Python bindings as a separate program

## Context

Gmsh is distributed under GPL-2.0-or-later. Its Python bindings are not a separate program: `gmsh.initialize()`
loads `libgmsh` into the same process as the caller. Calling the bindings from PINNeAPPle therefore creates a
combined program whose licensing has to be analysed, even though no Gmsh source is copied or redistributed in this
repository or its wheel.

The previous compliance review had already corrected the "separate program" wording, excluded Gmsh from the
commercial profile and kept the import lazy. It had not yet separated the in-process use from the commercial
distribution artifacts, nor provided a path that does not load Gmsh in-process.

## Decision

1. The PINNeAPPle core remains Apache-2.0. Gmsh is not vendored, copied or redistributed by PINNeAPPle.
2. In-process use of the Python bindings is **not automatically compliant**. It is restricted to research and
   development, under the GPL-2.0-or-later terms the user accepts when installing Gmsh.
3. Gmsh is removed from every extra intended for commercial distribution. The core exposes it only through an
   explicit research-only extra (`pinneapple[gmsh]`), and the commercial profile treats every extra that pulls it
   as not commercial-ready.
4. The preferred integration is **out-of-process**: run a separately installed `gmsh` executable as a subprocess and
   exchange standard files (`.geo` input, `.msh` output). The adapter in
   `pinneapple_design/geometry/mesh/gmsh_cli.py` implements that path; it never imports `gmsh` and never loads
   `libgmsh`.
5. Commercial artifacts (CHORDIQ products, SaaS, production APIs, client deliveries and commercial PoCs) must not
   install, bundle or load Gmsh in-process until a formal legal position authorises it. They may invoke a
   user-installed executable out-of-process.
6. This decision must be recorded in the commercial profile, the provenance registry and the release gate. A future
   change to the in-process boundary requires a new ADR and a new legal review.

## Consequences

- `pyproject.toml` no longer lists Gmsh in `cfd`, `fitmesh`, `geom` or `all`; the research-only `gmsh` extra keeps
  the dependency available to developers.
- Mesh generation through the Python API still works for research installations that request the extra. In a
  commercial deployment the mesh step uses the CLI adapter with a Gmsh binary installed by the customer, or the
  feature is unavailable with an explicit error.
- The Apache-2.0 licence of PINNeAPPle is unchanged; the GPL obligations attach to the user's Gmsh installation and
  to the combined program only where the in-process path is used.
- `scripts/compliance/commercial_profile.py` fails the gate if a commercial extra pulls Gmsh or if a module imports
  it at top level.

## References

- Gmsh licence: <https://gitlab.onelab.info/gmsh/gmsh/-/blob/master/LICENSE.txt>
- Gmsh 4.15.2 source tag: `657c8e915f60405e6cad0c8ec7faf812bfff1a60`
- Wheel recorded for provenance: `gmsh-4.15.2-py2.py3-none-macosx_12_0_arm64.whl`, SHA-256
  `f6649b3e59f49272e7ee8ab282ecb4d1a6e0d627e86cf3e3b1a83fd07417e4f8`
- [`docs/compliance/LEGAL_DECISIONS.md`](../compliance/LEGAL_DECISIONS.md)
