PINNeAPPle 1.1.1 Beta — patch release. No public API changes.

## What it fixes

The 1.1.0 artifacts shipped a defect. The prose repair in `787d68145` rewrote the bundled `lpm_shift_wing` model card without updating `zoo/manifest.json`, so the package carried a 10290-byte card hashed `1b9a510d…` against a manifest entry of 10124 bytes hashed `9d6bbccb…`. In 1.1.0 as published:

- reading the card offline (`pinneapple_hub.zoo.info('lpm_shift_wing', offline=True)`) raises `ChecksumMismatchError`;
- `pinneapple_data.registry` lists the model with an empty licence, because the registry turns that exception into blank strings;
- `tests/test_data_registry.py` fails on the repository's own tree.

The manifest now records the size and SHA-256 of the bytes that actually ship. A sweep of all 62 files in the zoo finds no other divergence; `weights.pt` and `config.json` were already correct. The same digest is verifiable inside the wheel and the sdist, not only in the source tree.

## Also in this release

- `docs/dev/releases/v1.1.0/` carries the 1.1.0 release notes, the artifact digests and the torch-enabled suite evidence, so the record of that release lives in the repository.

## Verification performed on this commit

- `scripts/release_preflight.py 1.1.1`, `scripts/check_release_version.py v1.1.1`, `scripts/changelog.py check` (0 fragments).
- `python -m build` from the release tree; `twine check --strict` passes on both artifacts.
- `scripts/check_dist.py`: 49 packages and 12 runtime data files.
- Manifest and card read back out of both the wheel and the sdist hash to `1b9a510d…` at 10290 bytes.
- Torch-enabled suite around surrogate campaigns, structural integration, Arena NAS, FieldBench and the registries (macOS/arm64, Python 3.11.16, torch 2.16.0, optuna 5.1.0): 162 passed, 5 skipped.

Not run: the full repository suite, a clean install of the built artifacts with dependencies, Linux/Windows, GPU and any compliance regeneration. Hosted CI remains unavailable.

## Install

```bash
pip install --upgrade "pinneapple==1.1.1"
pip install "pinneapple[mcp]==1.1.1"   # MCP server: pinneapple-mcp
```

Full notes: [CHANGELOG.md](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/v1.1.1/CHANGELOG.md)
