PINNeAPPle 1.1.0 Beta — 678 commits since v1.0.2. Version 1.1.0 keeps the Beta classifier: no claim of production qualification or improved competition scores.

## Highlights since v1.0.2

- Native high-level LPM training, custom problem/case workflows and optional PhysicsNeMo interfaces.
- Unified architecture/hyperparameter campaigns across AutoSurrogate, Arena and FieldBench; static PTv3-inspired structural field regression through existing APIs.
- 506 native Agent Skills plus install/catalog infrastructure; source layout and onboarding/docs reorganized.
- Expanded verification, UQ, solver/dataset/engineering workflows and benchmark tooling; licensing restrictions remain in force.

## Release preparation

- 566 pending changelog fragments folded into a dated CHANGELOG entry, compare links updated, `pyproject.toml`, `CITATION.cff` and `pinneapple.__version__` aligned to 1.1.0.
- PyPI rejects direct-URL metadata requirements even inside extras: the pinned JAX-Fluids research install moved to `constraints/jaxfluids-research.txt`, the empty compatibility extra kept and the conditional commercial profile retained. The rejection is now part of the release preflight, with a regression test.
- `release_preflight` and the validation-page generator fixed for the `src` layout; the validation page was regenerated from the committed 2026-11-20 evidence snapshot, not from a new scientific scan.

## Verification performed on this commit

- Changelog fold/check (567 fragments, 0 remaining), version gate, release preflight, package manifest.
- Actual sdist and wheel built from the tag tree; `twine check --strict` passes.
- `check_dist.py`: 49 packages and 12 runtime data files, both from the unpacked distributions and installed from the sdist; all 49 import.
- Clean virtualenv install: `pinneapple.__version__ == "1.1.0"`, `pinneapple card` and `pinneapple recommend` run, `pinneapple[mcp]` serves 19 MCP tools over stdio.

Not run here: the full test suite, cross-platform (Linux/Windows) checks, hosted CI (Actions is unavailable) and a fresh compliance regeneration. Historical compliance snapshots are not new legal or validation evidence.

## Install

```bash
pip install --upgrade "pinneapple==1.1.0"
pip install "pinneapple[mcp]==1.1.0"   # MCP server: pinneapple-mcp
```

Full notes: [CHANGELOG.md](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/v1.1.0/CHANGELOG.md)
