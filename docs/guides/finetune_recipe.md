# Fine-tuning on 5 % of the data: the recipe and the claim it allows

A shipped zoo model plus a handful of new rows is the situation most users arrive in: a handful of runs of their own,
no budget for a campaign, and one question — *is fine-tuning worth it, or should I have trained from scratch?* This
page is one call that answers it with three numbers instead of one:

```python
import pinneapple as pp

res = pp.zoo.finetune_recipe("airfoil_cst_rans_mlp")
print(res.table())     # pretrained | fine-tuned | from scratch, each on the untouched test split, against the target
print(res.summary())
res.claim()            # raises FinetuneClaimError when the defined error was not reached
```

`res.model` is the fine-tuned copy (`res.save("my_airfoil")`, reload with `pp.zoo.load_dir`), and `recipe.json` travels
next to it carrying the recipe, the rows, the three measurements and the verdict.

## The protocol

A number from a small-data fine-tune means nothing without the split it was measured on, so the recipe states it once:

1. **The split is leakage-safe.** The rows come from the model's own dataset. The held-out `test` split is read once,
   at the end, and is never passed to either fit. The fine-tuning rows are drawn from the `train` split (after the
   model's own `replay_mask`, so an unsteady run the model was not fitted on is not used here either), and the
   validation slice that early stopping watches is drawn from the rows the fine-tune does *not* see. A row present in
   both the fine-tuning set and the test split stops the run with a `ZooError` instead of being averaged away.
2. **The budget is the fraction of the data and nothing else.** `fraction` of the train rows, with `trainable`, `lr`,
   `epochs`, `batch`, `weight_decay`, `patience` and `min_delta` stated as `Recipe` fields with their defaults. The
   same recipe — same rows, same seed, same optimiser, same early-stopping rule — is what the baseline runs.
3. **Three numbers, not one.** The model *as shipped*, the *fine-tuned* model, and the *same architecture trained from
   scratch* on the same small set, all measured on the untouched test split. Without the third there is a claim about
   training, not about pretraining; without the first there is no way to see what the fine-tune cost.
4. **The error is defined before the run.** The targets default to the model's own acceptance limits on the test split
   (`spec["acceptance"]` in `manifest.json`, the gate the zoo publishes the model against), and the caller can pass
   `targets={"test/Cl_mae": 0.005}` instead. `res.claim()` raises when a target is missed, so a run cannot be reported
   as a success the numbers do not support. Nothing here changes a tolerance to make one hold, and nothing here calls
   the result *validated*: that word belongs to `pinneapple_catalog`.

This is not `pp.zoo.finetune`. That older call answers a different question ("does fine-tuning on my new cases keep the
model good on the cases it already knew") and mixes the original training split back in (`replay=True`). The recipe
deliberately does not replay: the point is what 5 % buys on its own.

## The parameters

| Field | Default | What it does |
|---|---|---|
| `fraction` | `0.05` | Share of the train split the fine-tune sees. |
| `trainable` | `"readout"` | `"readout"` freezes the trunk and trains the output layers (`ZooModel.readout()`, one per ensemble head — 1 455 of the airfoil ensemble's 98 895 parameters); `"all"` trains every weight. |
| `lr` | `3e-4` | Adam learning rate, the same for the from-scratch baseline. |
| `epochs` | `300` | Cap on the epochs; early stopping usually ends first. |
| `batch` | `64` | Mini-batch size (clipped to the number of rows). |
| `weight_decay` | `0.0` | Adam's L2, on the model's own normalised targets. |
| `patience` | `30` | Epochs without a validation improvement before stopping; the weights of the best epoch are restored. `0` disables early stopping. |
| `min_delta` | `0.0` | Absolute improvement on the validation loss that counts as progress. |
| `validation_fraction` | `0.2` | Share of the rows the fine-tune does not take that early stopping watches. |
| `seed` | `0` | Draw of the fine-tuning rows, of the validation rows, of the batch order, and of the from-scratch initialisation. |

## What it measures, on two shipped models

Both runs are the defaults: 5 % of the train split, seed 0, readout only, targets = the model's own acceptance limits.
Reproduce with `python -m pytest tests/test_zoo_finetune_recipe.py`.

`airfoil_cst_rans_mlp` — 16 of 314 train rows, 60-row validation slice, 60 held-out cases:

| Metric | Pretrained (as shipped) | Fine-tuned (5 % = 16 rows) | From scratch (5 % = 16 rows) | Target | Fine-tune met |
|---|---|---|---|---|---|
| `test/Cl_mae` | 0.0028477 | 0.0028798 | 0.02423 | 0.01 | yes |
| `test/Cd_mape_pct` | 0.54475 | 0.54651 | 3.5423 | 2 | yes |
| `test/Cm_mae` | 0.00045394 | 0.00045394 | 0.023913 | 0.002 | yes |

`heatsink_forced_mlp` — 195 of 3 900 train rows, 741-row validation slice, 900 held-out designs:

| Metric | Pretrained (as shipped) | Fine-tuned (5 % = 195 rows) | From scratch (5 % = 195 rows) | Target | Fine-tune met |
|---|---|---|---|---|---|
| `test/R_mean_abs_pct` | 0.71155 | 0.66057 | 8.5033 | 2 | yes |
| `test/R_p95_abs_pct` | 2.0861 | 1.8265 | 22.809 | 5 | yes |
| `test/dP_mean_abs_pct` | 1.0407 | 0.84977 | 9.1143 | 3 | yes |

Read the three columns together.

- **The defined error is reached by the fine-tune on both models, and by the from-scratch baseline on neither.** On the
  airfoil the gap is 6.5× to 53× less error; on the heat sink 10.7× to 12.9×. This is the claim the recipe makes, and it
  is the one the third column is there to support.
- **On the airfoil the fine-tune is nearly a no-op, and it says so.** Early stopping restored the best epoch, which was
  epoch 0: with 16 rows and a frozen trunk the validation loss never improved on the shipped weights, so the fine-tuned
  metrics sit within 1 % of the pretrained ones. That is the honest result — 16 rows did not teach the ensemble
  anything — and it is visible in `res.history["finetuned"]["best_epoch"] == 0`,
  `res.history["finetuned"]["stopped_early"] == True`.
- **On the heat sink it improves on the shipped model** (R 0.712 → 0.661 %, ΔP 1.04 → 0.85 %), from 195 rows, in 81
  epochs before early stopping.
- **The claim is about keeping the gate, not about beating the shipped model.** Both cards already met their limits
  before the run; `res.claim()` says so in the same sentence ("the shipped model already met them; this run is what the
  fine-tune kept"). A fine-tune on 5 % is not expected to improve a model that was fitted on 100 %.

## What it does not say

- **Not "validated".** A recipe result is a measurement, not a validation status. `pp.zoo.validate(name)` and
  `pinneapple_catalog` remain the only sources for that word, and a fine-tuned copy carries no stored trust report
  (`card.trust_report` is cleared: it described the shipped weights, not these).
- **The from-scratch baseline gets the same epochs, not the same convergence.** Equal epochs is the fair protocol (same
  rows, same optimiser, same schedule, only the initialisation differs), but it is worth knowing whether the baseline
  would have caught up with more training. Measured: it does not — at 3 000 epochs and lr 3e-4 the from-scratch
  heat-sink model is still at R 6.2 % (target 2 %) and ΔP 7.0 % (target 3 %), and the from-scratch airfoil is at
  Cl 0.013 (target 0.01) and Cd 2.4 % (target 2 %). The failure is the amount of data, not the budget.
- **One seed.** The rows are drawn with the recipe's seed, so the numbers move a little if you change it; there is no
  bootstrap interval over the draw. Run `Recipe(seed=s)` for `s` in a few values before treating a margin of a few
  percent as real.
- **Design-space models are refused.** The LPM families take a design with its own point cloud, not a row of a table;
  `pp.zoo.finetune(name, designs, freeze_geometry=...)` is the entry point for those, and `finetune_recipe` says so
  instead of pretending a row-wise split would mean anything.

## Refusing the claim

```python
res = pp.zoo.finetune_recipe("airfoil_cst_rans_mlp", targets={"test/Cl_mae": 1e-9})
res.meets          # False
res.met            # {'test/Cl_mae': False}
res.claim()        # FinetuneClaimError: ... does not reach the defined error (test/Cl_mae 0.00288 > 1e-09)
```

`res.summary()` prints `RESULT: the defined error is NOT reached (...)` in that case, and `res.table()` marks the target
`**no**`. `res.save(directory)` still writes the model — an artifact whose card says what it is remains useful — but no
caller can turn the run into a success sentence.

## Where to go next

- `pp.zoo.evaluate(name)` / `pp.zoo.validate(name)` — the shipped model against its own stored reference.
- `pp.zoo.benchmark(name)` — the shipped model against a from-scratch retrain under a *wall-clock* budget, with
  `pp.benchmark`'s gates and report (the other axis: here the budget is data, there it is seconds).
- `docs/guides/model_library.md` — tiers, groups, and the fine-tune guard of `pp.zoo.finetune`.
