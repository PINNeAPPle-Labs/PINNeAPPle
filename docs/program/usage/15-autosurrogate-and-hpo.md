# 15 — Unified surrogate experiments and HPO

Use `pp.surrogate.auto` to choose architectures, dimensions and training settings together rather than hand-tuning one MLP. It uses existing registry, Arena and FieldBench model builders, trainers and metrics. The same campaign result records attempts, failures and runtime. Search uses validation, not the competition test score.

## Field benchmarks (existing FieldDataset or OpenDatasetSpec)

```python
import pinneapple as pp
from pinneapple_arena.fieldbench import FieldDataset

data = FieldDataset.load("my_fields.npz")
result = pp.surrogate.auto(
    data,
    architectures=["pointnet", "transolver", "geo_transolver", "deeponet"],
    space={
        "pointnet": {"dim": [64, 128, 256], "depth": [2, 4, 6],
                     "dropout": [0.0, 0.1]},
        "transolver": {"dim": [64, 128, 256], "depth": [3, 5, 7],
                       "heads": [4, 8], "slices": [16, 32]},
        "geo_transolver": {"dim": [64, 128], "depth": [3, 5],
                          "heads": [4, 8], "slices": [16, 32]},
        "deeponet": {"hidden": [64, 128, 256], "depth": [2, 3, 4],
                     "modes": [32, 64, 128]},
    },
    training_space={"lr": [3e-4, 1e-3, 3e-3],
                    "weight_decay": [0.0, 1e-5, 1e-4],
                    "batch_size": [1], "grad_clip": [0.5, 1.0]},
    budget=pp.surrogate.budget(max_trials=48, rungs=(10, 40, 150),
                               reduction_factor=3, max_seconds=7200),
    seeds=(0, 1, 2),
    device="cuda",
)
print(result.describe())
result.save_report("reports/search.json")
if result.best is not None:
    print(result.best.settings, result.best.training)
    print(result.metadata["baseline_train_mean"])
    # Freeze selection and evaluate the untouched test ONCE for reporting.
    print(result.evaluate(data))
```

This is a configuration example, not an accuracy claim. Choose `device="cpu"` for a
small study. Set `metric="relative_l2"` to match FieldBench's competition headline;
the default normalized RMSE balances channels and geometries using training-only RMS
scales. Report both metrics and compare the training-mean baseline. A winner that
fails the baseline is not a useful model.

- An initial configuration is a combination of one architecture's model settings
  and shared training settings; families are visited round-robin. The first row
  of each grid is deterministic and exploration thereafter is seeded.
- Each successive-halving stage retrains survivors **from scratch** at the stated
  epoch budget. A promotion requires complete, finite results across all seeds.
  The winner is ranked at the highest stage with a completed candidate, not against
  scores from shorter stages. The kept model is the first declared seed, not
  a post-hoc choice of the luckiest seed. `Result.evaluate(data)` reports that seed's test score.
- `max_trials` caps distinct initial configurations, not promotions or seed
  repeats; `max_seconds` is a **soft** total limit at fit/epoch boundaries,
  not a hard interrupt. Arena PDE training checks time between whole fits.
- FieldDataset requires nonempty disjoint train/val/test IDs and defaults to
  holding whole geometries out, checking declared geometry IDs and rounded point
  fingerprints. Provide true geometry group IDs when available; remeshed or
  transformed copies cannot always be identified from points. For a planned
  fixed-geometry interpolation study only, use `split_by="case"`.
- Field targets and extra input normalization are fitted only on training cases.
  Do not globally normalize a corpus before splitting. Ragged clouds currently
  require batch size one in the campaign because some existing rows ignore masks.
  Equal-size clouds may sweep batch size. Optional `validation_gate(validation,
  predictions)` must return True; it sees only validation cases. No gate provided
  means physics is not verified.
- External/reference rows are subject to existing availability and license policy;
  their model options cannot be overridden until their adapter supports them.

`pp.surrogate.benchmark(data, architectures=[...], workflow={"epochs": 60})`
uses the same campaign with a fixed default model configuration per family and
one training setting per parameter. Its ranking is validation-only. Existing
direct `fieldbench.run_experiment` remains an explicit legacy fixed-comparison
protocol; do not tune from its test leaderboard.

## Conditional random and Bayesian search

Choose the sampler within the same campaign budget rather than invoking a
different trainer:

```python
result = pp.surrogate.auto(
    data,
    architectures=["pointnet", "transolver"],
    space={
        "pointnet": {"dim": [64, 128, 256], "depth": ("int", (2, 6))},
        "transolver": {"dim": [64, 128, 256], "depth": ("int", (2, 6)),
                       "heads": [4, 8]},
    },
    training_space={
        "lr": ("float", (1e-5, 5e-3, "log")),
        "weight_decay": ("float", (1e-7, 1e-3, "log")),
        "batch_size": [1],
    },
    budget=pp.surrogate.budget(max_trials=48, rungs=(10, 40, 150), sampler="tpe"),
    seeds=(0, 1, 2),
)
print(result.metadata["sampler_used"])
```

`sampler="grid"` preserves explicit finite grids; `"random"` and `"tpe"`
accept the existing adaptive-sweep ParamSpec format: `("int", (lo, hi))`,
`("float", (lo, hi, "log"))`, and categorical choices. TPE requires the
optional `tuning` extra; otherwise the runner explicitly records a seeded
random fallback. Each architecture has its own study with round-robin coverage,
and feedback is the mean validation loss at the initial, matched epoch budget.
Duplicate proposals are not trained again. The shared successive-halving stage
still promotes only completed candidates at matched fidelity; no Optuna
pruning is applied within a fit. No test score reaches the sampler.
Arena PDE ranges use the same adaptive source (seeded random with the default
grid budget setting, or explicit TPE).

## Measured verification gates

A field validation hook may return an existing VeriPhysics `CheckReport`
rather than a boolean. Supply `required_checks=("boundary", "residual")`
(or the actual declared check names) alongside `validation_gate=your_hook`.
The campaign rejects missing, duplicate, failed, warning, not-run or nonfinite
check evidence and records the underlying report in the rejected trial. With
a named policy, a boolean cannot substitute for the required records.

For the frozen model, `result.evaluate(data, verification_gate=your_hook,
required_checks=("boundary", "residual"))` explicitly evaluates the test
partition. The callback only receives test cases for this step; its evidence
cannot change selection. A result may state CHECKS_PASSED, REJECTED or
NOT_ASSESSED. Passing these configured checks is not a complete qualification
decision: independent reference, applicability, uncertainty and expert review
must still be supplied to the VeriPhysics validation case. Passing synthetic
test fixtures is not engineering validation.

## Registry batches, including PINNs and grid operators

```python
rep = pp.surrogate.representation("2d", "structured_grid", ("u",))
result = pp.surrogate.auto(
    rep, train_batches, validation_batches,
    architectures=["fno2d"],
    model_kwargs={"fno2d": {"in_channels": 2, "out_channels": 1, "modes1": 4, "modes2": 4}},
    space={"fno2d": {"width": [16, 32, 64]}},
    training_space={"lr": [1e-4, 1e-3], "weight_decay": [0.0, 1e-5]},
    budget=pp.surrogate.budget(max_trials=6, rungs=(10, 50)),
    seeds=(0, 1),
)
# Existing Surrogate checkpoint format:
if result.best_model is not None:
    result.best_model.save("winner.pt")
```

Pass real data dimensions explicitly in `model_kwargs`. Legacy input-kind grids
and probe constructor defaults remain for compatibility, not for dimension inference.
An explicit architecture grid fails on unsupported constructor options rather than
silently ignoring them. Registry batches are caller-prepared (including split,
normalization and device placement); tune batch size when assembling the batches.

### Pause and resume one registry fit on CPU

For a single Adam fit, pass an `epoch_control` object to
`pinneapple_neural.auto_surrogate.search` or `Surrogate.train`. With `search`, use
`Budget(max_trials=1, epochs_per_trial=12)`, a single seed, no rungs and no time limit.
The epoch count is the **total target**. Restoring five losses leaves seven epochs to run.

The [runnable FNO2D example](../../../tests/test_surrogate_epoch_control.py) uses two
synthetic training batches and a separate validation batch. Run it from a checkout
with the development dependencies installed.

```bash
python -m pytest -q tests/test_surrogate_epoch_control.py::test_resume_matches_uninterrupted_fno
```

The example saves a checkpoint after epoch 5, restores it into a fresh model and
optimizer, and checks epochs 6–12 against an uninterrupted fit. Dropout exercises
the CPU random number generator. Both runs must match in loss history, validation
score and predictions.

Implement the two synchronous methods of `EpochControl` in
`pinneapple_neural.surrogate_interface` to connect your own storage or worker.

1. `restore(model, optimizer)` runs once after seeding and Adam construction.
   Restore the objects in place and return one finite mean loss per completed
   epoch, or `[]` for a new fit. A history at the target skips training. A longer
   history raises `EpochControlError`.
2. `after_epoch(history)` receives an immutable tuple after each new epoch,
   including the last. Its length counts all completed epochs, including restored
   ones. To stop, finish saving and raise `TrainingCancelled`. The exception
   propagates from either callback before validation and ranking.

The controller owns checkpoint identity, storage, scheduler state and any RNG or
sampler state needed for replay. Reuse the same configuration, seed and batch order.
A complete history still allows validation. Cache completed results separately if
repeated requests should also skip scoring.

Fit-only models such as DMD, frozen models and losses disconnected from model
parameters raise `EpochControlError` when control is requested. Omitting the hook
keeps the existing training paths. This example needs no queue, Redis or GPU.

### Queue a fit with GPU Utilizer

The optional [GPU Utilizer](https://github.com/AndreyKhoroshilovV/gpu-utilizer)
adapter runs one registry fit per job. To try it from this checkout on Linux,
use Python 3.11+ and put `redis-server` on your PATH.

```bash
python -m pip install -e ".[gpu-utilizer]" pytest
PINNEAPPLE_TEST_GPU_UTILIZER=1 python -m pytest -q tests/test_surrogate_gpu_utilizer_redis.py
```

The [integration test](../../../tests/test_surrogate_gpu_utilizer_redis.py)
starts a temporary loopback Redis, an HTTP API and two workers. For each of
three seeds it cancels an FNO2D fit after epoch 5, runs epochs 6–12 on the
other worker and compares predictions and training state with an uninterrupted
fit. The [worker recipe](../../../tests/_surrogate_gpu_worker.py) uses synthetic
CPU tensors. The check measures replay on one host. It makes no claim about
physical accuracy, CUDA replay or cross-host recovery.

For your own queue, define a task in `fit_tasks.py` and make this module
available to the client and workers. The decorator registers the task at
import time. The worker calls the function with the seed when training is
needed. Your synchronous function returns keyword arguments for registry
`search`, including `representation`, `train`, `validate` and a single fixed model
configuration. The adapter supplies the seed, budget and epoch control.
Only the ID, seed and epoch count travel in the request.

```python
from pinneapple_neural.gpu_utilizer_adapter import surrogate_task
from my_study import prepare


@surrogate_task(
    "study.fit",
    checkpoint_dir="/srv/study/checkpoints",
    recipe="fno-grid-v1",
    max_epochs=12,
    timeout=1800,
)
def fit(seed):
    return prepare(seed)
```

Set `HANDLER_MODULES='["fit_tasks"]'` on workers. Give each worker a dedicated
process, the same private local checkpoint directory and a cancellation grace
period long enough to finish one epoch and its write. The test uses
`CANCELLATION_GRACE_PERIOD=30`. Configure `GPU_UTIL_URL` and `API_KEY` for the
client. With workers listening on queues `alpha` and `beta`, submit a job with

```python
from fit_tasks import fit

spec = {"id": "trial-42", "seed": 42, "epochs": 12}
job = fit.delay(spec, queue="alpha")
print(job.info()["status"])
```

If your application registers tasks programmatically, use
`SurrogateFit(checkpoint_dir, recipe, prepare, max_epochs=12).register("study.fit", timeout=1800)`
from the same adapter module. Both forms use the same checkpoint format and
return a GPU Utilizer handler. Register each task name once per process.

Each progress update follows an atomic checkpoint write. To interrupt, call
`job.cancel()`. The original job stays cancelled. Once the first worker releases
the trial lock, submit the same specification with
`fit.delay(spec, queue="beta").get(timeout=1900)`. The test shows how to wait
for release during the grace period. A concurrent writer gets `BlockingIOError`.
The result contains `score`, `epochs_run` and `cached`. A completed duplicate
returns the stored score with zero new epochs and leaves the file unchanged.

Keep the directory writable only by trusted workers. Each `<id>.pt` stores the
model, Adam state, loss history, Python and CPU Torch RNG states and, when
supplied, a `scheduler(optimizer)` stepped once per epoch. Keep data order fixed.
Use a new recipe version and ID when the dataset, split, model, loss or schedule
changes. The adapter checks the recipe, specification and job owner on reuse
of an existing checkpoint. An ID is bound only when its first complete
checkpoint is published; a failure or cancellation before that point leaves
the ID unbound. This local checkpoint directory is not a permanent job-ID
reservation or authorization store. It relies on your version label for data
identity.

Exact replay is supported for deterministic CPU recipes with matching runtime
and data order. All stochastic operations during training and validation must
use the captured Python and CPU Torch global RNGs, or have their mutable state
included in the saved model, Adam or scheduler state. Recipe-local RNGs (e.g.,
NumPy generators or independent Torch generators) and other mutable state
that advances across epochs are not checkpointed. A recipe may still use
an explicitly seeded local generator in `prepare` to construct identical,
fixed batches at each invocation. For other stochastic recipes the adapter can
resume the saved weights and training history, but exact replay is not assured.

## Arena analytical PDE problems

```python
problem = pp.arena.get_problem("burgers_1d")  # use any compatible registered ArenaProblem
result = pp.surrogate.auto(
    problem,
    architectures=["vanilla_pinn", "modified_mlp", "siren"],
    training_space={"optimizer": ["adam", "adamw"], "weight_decay": [0.0, 1e-5]},
    budget=pp.surrogate.budget(max_trials=18, rungs=(100, 400, 1000)),
    arena_options={"physics_aware": True, "lam": 0.1, "grid_n": 32},
    seeds=(0, 1, 2),
)
print(result.describe())
```

Arena reuses its existing conditional `ArchitectureSearchSpace` sampler and
PINN trainer. The fixed evaluation grid is validation, not an independent final
test. Legacy `pp.arena.search_architecture` retains its Optuna interface;
the unified campaign uses round-robin seeded sampling and halving rather than TPE.
Evaluate an explicitly independent reference grid after selection:
```python
test_metrics = result.evaluate(
    {"points": independent_points, "reference": independent_values,
     "field_names": ["u"], "reference_origin": "declared reference source"},
    report_path="reports/frozen-evaluation.json",
)
```
The common `report_path` option attaches frozen-winner metrics to the
campaign's JSON report without changing its selected configuration. Exact
reuse of the Arena collocation, boundary or selection grid (even in another
row order) is refused. The caller still must substantiate independent
reference provenance and avoid partial overlap; physical tests and uncertainty
calibration remain required for a verified engineering claim.

## Where it lives

- `pinneapple.surrogate.auto` — public dispatch.
- `pinneapple_neural.auto_surrogate` — shared Budget, Trial, Result and campaign scheduler.
- `pinneapple_arena.nas` — Arena candidate adapter and existing trainer.
- `pinneapple_arena.fieldbench.tuning` — FieldBench candidate adapter; existing trainers and metrics.
- `tests/test_surrogate_campaign.py` and `tests/test_surrogate_campaign_training.py`.
