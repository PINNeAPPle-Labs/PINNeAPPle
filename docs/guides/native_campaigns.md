# Native research campaign models and artifacts

These are actual previously trained checkpoints, not a new training run. All current campaign entries are **experimental**. The card and original locked VeriPhysics report retain the REJECT or REVIEW decision. A verified file hash or reproduced error is not physical certification.

```python
import pinneapple as pp

names = pp.zoo.list(group="native research campaigns", tier="experimental")
name = "campaign_reservoir_history_match_fv"
card = pp.zoo.info(name)
model = pp.zoo.load(name, offline=True)
dataset = card.data_lineage["dataset"]
locked = pp.datasets.load(dataset, split="locked", offline=True)
label = str(locked["label"][0])
inputs = pp.datasets.design(dataset, label, split="locked", offline=True)
prediction = model.predict(inputs)  # original physical-unit outputs; spread is uncalibrated
native = pp.datasets.native_case(dataset, label, offline=True)
print(native["geometry"]["hex_cells"].shape)  # true native cell connectivity
obj = pp.datasets.native_file(dataset, label, "surface.obj", offline=True)
print(pp.zoo.evaluate(model, offline=True))
print(pp.zoo.validate(model, offline=True).decisao)
```

Normalized design input arrays are exact originals; the raw native geometry may differ from the sampled geometry used by the neural architecture. A numerical interval is not CAD, and a surface envelope is not a simulated volume mesh. If no particular file was generated, its accessor raises rather than synthesizing it. See `pp.datasets.artifacts(dataset)` and `pp.datasets.artifact(dataset, "evidence.json")` for checksummed original file membership, archive locations, and explicit omissions of runtime-local metadata.

## Reconciliation and larger artifacts

See [campaign inventory](native_campaign_inventory.md). A PR's evidence does not by itself mean that its model or dataset is downloadable. Small bundles are included in the package; large bundles use the existing official PINNeAPPle-Labs Hub namespace only after verification. The import script verifies source checkpoint, original dataset manifest, original native file hashes and grouped splits; use its staging mode for large bundles. The offline publication plan verifies all staged SHA-256s but **does not** register them.

```sh
python scripts/zoo/import_campaign.py model.zip raw.zip --pr PR_NUMBER \
  --source FULL_SOURCE_COMMIT --checkpoint-sha256 ORIGINAL_CHECKPOINT_SHA \
  --library-version VERIFIED_SOURCE_VERSION --stage-only-dir /path/to/staging
python scripts/zoo/publish_campaign_stage.py /path/to/staging
```

Only with explicit publication authorization and the official organization's configured `HF_TOKEN` should a maintainer use `--publish`. The command refuses runtime-local evidence requiring redaction review, and writes a verified fragment only after every file has been anonymously re-downloaded and matched to its original hash. Review the fragment before integrating it into the public manifest. No fake Hugging Face URLs, private artifact links, or production approval are created.

For an otherwise valid source file that contains a private runtime locator, preserve the original in restricted staging, produce an explicitly redacted public derivative with a separate SHA-256 and transformation record, and retain the original source digest. Never claim that the redacted derivative matches the original native-manifest hash. The public upload remains blocked until that review is complete.

## Fixed archived geometry access

```python
pp.geometries.archived_list()
pp.geometries.info("archived_furnace_lining")
obj = pp.geometries.load("archived_furnace_lining", format="obj")
mesh = pp.geometries.load("archived_furnace_lining", format="npz")
```

The original procedural geometry list and builders are unchanged. Use `list(include_archived=True)` to include fixed artifacts. The archived exchanger only contains generated blockMesh inputs, not a completed native mesh or field prediction. No missing STL/STEP or finer-resolution geometry is fabricated.

For large numerical results, the official repository artifact branch stores immutable SHA-pinned raw parts. The Cavity OpenFOAM example is accessible online through `pp.zoo.load("campaign_civil_cavity_openfoam")`; every part and assembled artifact was anonymously downloaded and checksum-verified. Once cached, `offline=True` works. The recorded solver log derivatives have separate original and redacted SHA-256s, not false claims of original bytes.

The second verified repository batch contains oil reservoir smoke/expanded, furnace wall smoke/expanded and drill-pipe smoke models, plus native educational numerical trajectories. Each model is experimental REJECT. The source logs and generated card metadata with runtime-local locators were redacted into separately hashed public derivatives; original data and numerical labels remain unchanged.

## Compact publication of oversized native studies

The full source stage remains private and immutable; a compact public subset includes all normalized train/validation/locked arrays, original weights, scientific source manifests and selected exact native geometry, configuration, fields or solver-native meshes within a deterministic byte budget. Every omitted original name, SHA and size is explicitly indexed; `pp.datasets.info(name).native_evidence_scope` reports the scope, and `pp.datasets.native_case(name, label)` returns omitted/missing member metadata without synthesizing missing fields. Use `pp.datasets.design` for original normalized arrays.

### Archived CAD research and native geometry

The archived channel PINN and fixed-feature branch/trunk operator load with
`pp.zoo.load("cad_channel_archived_pinn")` and
`pp.zoo.load("cad_channel_archived_operator")`. `pp.zoo.evaluate` reproduces
original numerical metrics on deterministic analytic reference arrays regenerated
from the original source; these are not archived measured labels. The original
checkpoints and original source reports are preserved byte-for-byte. Both remain
experimental REVIEW, not an independent physical/production qualification.

The 37 additional generic CAD variants and 79 original format files are exposed
through `pp.geometries.archived_list()` and `pp.geometries.info(name)["files"]`.
`pp.geometries.load(name, format="step")` (where listed) retrieves the exact
archived member from a verified immutable repository commit. These records are
CAD/mesh/visual artifacts, not procedural definitions or proof of completed
simulations. The associated native-only dataset identifies each format and
original SHA-256. The four archive inventories can be loaded via `pp.datasets`.
