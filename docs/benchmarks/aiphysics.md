# aiphysics.org submissions

[AIPhysics.org](https://aiphysics.org) is the NAFEMS-led benchmark platform for AI models of engineering simulation.
The training data is public, the holdout cases are not, and the score comes from an automatic job on the platform's
own hardware -- one node with 1x the GPU vendor A10G (24 GB), 32 GB RAM, 4 vCPU, with a 1 GB ceiling on the compressed
archive. The 11 problems cover structural mechanics (NAFEMS plate with hole), external aerodynamics (AirfRANS,
DrivAerML, HiLiftAeroML, AhmedML, WindsorML, BlendedNet, Mixing Tank), turbomachinery (VKI-LS59, Rotor 37) and crash
(OpenRadioss Car).

`pinneapple_arena.aiphysics` holds the platform's contract as data and checks a submission before an upload costs one.
It does **not** score anything and it does **not** promise the platform will accept an archive: the Submit wizard is
the authority, and the numbers that matter are the ones it publishes.

## The two layouts

| Layout | What it is | Files |
|---|---|---|
| `job-export` | an exported training job, unchanged | `<name>/modelMetadata.yaml`, `versions/<v>/params/config.yaml`, `versions/<v>/versionMetadata.yaml`, `versions/<v>/statistics/`, `versions/<v>/models/checkpoints/<checkpoint>.pt` |
| `byom` | bring your own model, for anything that is not an exported job (the platform names POD and DeepONet) | `plugin/__init__.py` with exactly one `AIPhysicsModel` subclass, `plugin/model/`, optional `requirements.txt` |

Both carry one `submission.json` at the archive root (`schemaVersion: 1`, `benchmarkId`, `displayName`,
`architecture`, and optionally `trainingTimeSeconds`, `trainingHardwareSummary`, `trainingHardwareDetails`,
`hyperparameters`). The export layout only accepts the architecture names `TwoStreamTransformer`, `DoMINO`,
`MeshGraphNet`, `Transolver` and `GeoTransolver`; the plugin layout accepts any name the wizard does.

## The plugin the runner calls

```python
from aiphysics_eval.byom_contract import AIPhysicsModel, CustomInferenceResult, OutputSpec, ParameterSpec

class MyModel(AIPhysicsModel):
    requires_mesh = True

    def __init__(self, artifacts_dir): ...                  # load what you shipped under plugin/model/
    def describe_parameters(self): ...                       # [ParameterSpec(name=..., default=...)]
    def describe_outputs(self): ...                          # OutputSpec(point_fields=[...], global_outputs=[...])
    def run_inference(self, mesh, parameters): ...           # mesh["<field>_pred"] = array; return CustomInferenceResult
```

Nodal fields are attached as `mesh["<name>_pred"]` with one value per holdout node; scalars go in `global_outputs`.
The pluggable entries list is in `pinneapple_arena.aiphysics.problems.BENCHMARKS` -- 36 accepted `benchmarkId`s
across the 11 problems, each with its inputs, its fields, its scalars and the metric it is ranked on.

## Workflow

```bash
# what the platform scores, and under which names
python -m pinneapple_arena.aiphysics list
python -m pinneapple_arena.aiphysics show airfrans-scarce

# write submission.json and a plugin with this benchmark's names already in place
python -m pinneapple_arena.aiphysics scaffold airfrans-scarce submission/ \
    --display-name mgn-airfrans-v1 --architecture MeshGraphNet

# implement load() in submission/plugin/model_loader.py, put the weights in submission/plugin/model/,
# then pack and check -- exit 1 means the platform would refuse it
python -m pinneapple_arena.aiphysics pack submission/ -o submission.tar.gz
python -m pinneapple_arena.aiphysics check submission.tar.gz --json-out report.json
```

From Python:

```python
from pinneapple_arena.aiphysics import check_archive, pack_directory, write_scaffold

scaffold = write_scaffold("submission/", "mixingtank-scenario-holdout",
                          display_name="pod-mixingtank-v1", architecture="POD-ROM")
report = check_archive("submission.tar.gz")
report.ok, report.errors, report.warnings        # warnings: what to look at, errors: what refuses
pack_directory("submission/", "submission.tar.gz")   # deterministic: sorted members, fixed mtime and owner
```

## What the check refuses, and what it only flags

Refused (an error): a `benchmarkId` that is not accepted (`airfrans-full`, `airfoil-2d`, `plate-with-hole`,
`drivaerml-decimated` are the four the instruction file names) or that disagrees with the one the caller asked for; a
`schemaVersion` other than `1`; an archive over the compressed limit; neither layout, or both at once without a
decision; a plugin without exactly one `AIPhysicsModel` subclass, or missing `describe_parameters`, `describe_outputs`
or `run_inference`; an export whose `versionMetadata.yaml` names an architecture outside the accepted list, or that has
no `statistics/` or no checkpoint; and the directories the guide says to exclude (`logs/`, `evaluation/`,
`cached_data/`, `wandb/`, `.hydra/`, training cases).

Flagged (a warning): the scaffolder's placeholder loader is still in place; a mesh file is inside the archive; more than
one checkpoint or more than one exported version; the plugin's source names none of the outputs its benchmark scores;
and the outputs the two published pages spell differently (the VKI-LS59 scalars are `Qpower, Pr, Tret, h_is, angle_out`
in the submission guide and `Q, power, Pr, Tr, eth_is, angle_out` in the instruction file -- the registry keeps both in
`Benchmark.alternatives` rather than choosing).

## Sources

Read on 2026-12-14; the registry states the same date as `CONTRACT_DATE`, and a page that changes after it makes the
registry stale rather than wrong-by-guess:

- <https://aiphysics.org/llm/aiphysics-submission.md> -- ids, per-benchmark field and scalar names, final checklist
- <https://aiphysics.org/docs/submission-guide> -- archive layout, plugin contract, size limit
- <https://aiphysics.org/docs/training-data> -- training archive layout, case counts, sizes
- <https://aiphysics.org/docs/faq> -- evaluation, metrics per problem, reference hardware
- <https://aiphysics.org/governance> -- steering committee, benchmark contribution, partnership
- <https://aiphysics.org/about#contact> -- the contact form (no published email address)

## Reading a pack, and the first submission

`pinneapple_arena.aiphysics.mixingtank` reads the published training export of the one problem the platform routes
through the plugin layout, fits a POD-ROM on it and scores it the way `/docs/evaluation-protocol` does:

```python
from pinneapple_arena.aiphysics.mixingtank import read_pack, MixingTankROM, score

pack = read_pack("mixingtank-scenario-holdout-train-v1")     # 225 cases, 4,096 shared nodes, mu and t per case
rom = MixingTankROM.fit(pack)                                 # 30 modes, 99 % of the variance, 0.7 s
field = rom.predict(mu=0.45, t=7.0)                           # registered and guarded
print(rom.leave_one_out(pack))                                # rel-L2 and Density R2, case withheld
```

Two facts the data settles and the published pages do not: node 464 of the shared sample is **0 kg/m³ in all 225
cases** (a void node, not a fluid one), and the volume-weighted mean is **not** `1000 + 150·mu` — it runs 5 to 10 kg/m³
above it. The guard therefore clips the fluid nodes to the physical interval and restores the void node, instead of
imposing an equal-mean law the data does not satisfy; both are reported rather than smoothed away.

Measured on the training split, leave-one-out over the 163 interior cases (the case's own grid node withheld):

| quantity | rel-L2 mean | median | p95 | Density R² |
|---|---|---|---|---|
| registration (what a new case sees) | 0.192 | 0.153 | 0.486 | 0.961 |
| projection of the basis alone | 0.133 | 0.107 | 0.353 | 0.989 |

The gap between the two rows is the registration, not the ROM: with frames two seconds apart in an unsteady mixing
tank, interpolating between them costs more than the basis does. A cubic spline rather than PCHIP overshoots below
1000 kg/m³ at hundreds of nodes between frames, which is why the shape-preserving interpolator is the one kept.

## Watching the pages

The registry is a transcription, so it can go stale. `pinneapple_arena.aiphysics.watch` re-reads the six published
pages, extracts the ids and architecture names they carry, and compares them with the registry and with
`pinneapple_arena/aiphysics/contract_snapshot.json` (the digests recorded on `CONTRACT_DATE`):

```bash
python -m pinneapple_arena.aiphysics.watch --check    # exit 1 when an id appeared, disappeared or moved page
python -m pinneapple_arena.aiphysics.watch --record   # rewrite the snapshot once a change has been handled
```

An id that a page gained but the registry lacks, an id the registry still accepts that no page lists any more, or an
architecture name a page stopped carrying is **drift** and fails the check. A page whose digest moved without changing
its ids is reported as a **change** to read, not a failure — the registry is still right, but someone should look.
A whole new problem family appears as a changed page rather than a named id, because the extraction is limited to the
families the platform publishes today.

## First submission

`mixingtank-scenario-holdout`, model `PINNeAPPle POD-ROM`, organization CHORDIQ, Apache-2.0, code at
<https://github.com/PINNeAPPle-Labs/PINNeAPPle>, archive `mixingtank-v1.tar.gz` (1.1 MB, 10 entries, sha256
`fce5f3b1…`), packed by `pinneapple_arena.aiphysics.pack_directory` and checked by `check_archive` before upload.
