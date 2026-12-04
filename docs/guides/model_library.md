# The model library: every released model behind one call

`pp.zoo` is the library. It answers the same five calls for every model it ships — `list`, `info`, `load`,
`evaluate`, `validate`, `finetune` — and it groups what it has by the problem a caller arrives with, so a person who
has a heat sink, a nozzle or a wheel does not have to know which file of which example produced the weights:

```python
import pinneapple as pp

pp.zoo.groups()                    # {'aerodynamics': [...], 'heat transfer': [...], 'propulsion': [...], ...}
pp.zoo.tiers()                     # {'verified': [...], 'experimental': [...]}
pp.zoo.list(group="heat transfer")             # ['heatsink_forced_mlp', 'heatsink_natural_mlp']
pp.zoo.list(tier="verified")                   # only what passed the gate
card = pp.zoo.info("lpm_nozzle")               # what it predicts, its range, its metrics, its limits, its verdict
m = pp.zoo.load("lpm_nozzle")                  # weights checked against the manifest's SHA-256
```

Nothing is downloaded unless it is missing, every file is checked against its SHA-256, and every card carries the
number the model was measured at, next to the reference it was measured against.

## Two tiers, and why the distinction is the point

| Tier | Means | How it is enforced |
|---|---|---|
| **verified** | The card metrics reproduce on an independent reference and the trust report is `APPROVED`. | `scripts/zoo/build_assets.py` refuses to write a model that is not `APPROVED` or that breaks its acceptance limits. |
| **experimental** | A reproducible base — weights, card, held-out sample and a working `finetune` hook — whose own gate is **not met or not yet reviewed by anyone outside this repository**. The card prints the measured number, the baseline it is measured against and the verdict, verbatim. | `scripts/zoo/build_lpm.py` computes the metrics itself; the card records an override naming the tier as the reason it is published. |

An experimental model is not a smaller verified model. It is a model whose accuracy claim has a number attached and no
independent reviewer yet, and the library says so on the card, in the catalogue and in `pp.zoo.tiers()`. Using one in a
decision without reading its card is exactly the mistake the tier exists to prevent.

## What is in the library

### Verified

| Model | Group | Predicts | Held-out error against the reference |
|---|---|---|---|
| `airfoil_cst_rans_mlp` | aerodynamics | Cl, Cd, Cm of a CST airfoil at α −2…14°, Re 4·10⁶ | Cd 0.55 %, Cl ±0.003 on 15 unseen shapes (OpenFOAM RANS); Cd 2.8 % against XFOIL |
| `heatsink_forced_mlp` | heat transfer | Plate-fin heat-sink resistance, pressure drop, 95 % upper bound | R 0.71 %, ΔP 1.0 % on 900 designs (verified physics engine) |
| `heatsink_natural_mlp` | heat transfer | The same in natural convection | R 0.47 % mean, 1.5 % p95 on 750 designs |
| `rover_contact_grc1_viper` | terramechanics | Drawbar pull, normal load, torque of a rover wheel on lunar regolith | Fx 0.22 N, Fz 0.47 N RMSE on 2000 held-out states (Wong–Reece) |

### Industrial studies (issue #3150)

| Model | Group | Predicts | Measured | Tier |
|---|---|---|---|---|
| `zhu_solidification_1d` | manufacturing | temperature along the similarity coordinate of a 1-D melting front | RMSE 0.0032 K against the independent root-found solution, front within 1e-4 (recomputed by the zoo) | verified |
| `coldplate_pod_nn` | heat transfer | 11 110 mid-plane temperatures of a dual-chip cold plate from six operating conditions | MAE 1.45 K, RMSE 1.97 K, R² 0.998 on 400 published CFD cases (the study's numbers; archive external) | experimental |
| `windfarm_fno` | wind energy | 50×50 steady velocity plane from turbine layout and upstream speed | wake-u RMSE 0.68 m/s against the training mean's 1.24 m/s, 16 held-out layouts (the study's numbers; archive external) | experimental |

### Experimental — the Large Physics Model design spaces

Seven design spaces from the LPM campaign (`docs/campaign/modelos-verificados.md`). Each one takes the geometry of a
body and an operating point and returns a **field on that body's surface** — not a table row — and each one was fitted
on a design space the family's own reference generated.

| Model | Group | Predicts | Held-out relative L2 | Constant-field baseline | Family tolerance | Verdict |
|---|---|---|---:|---:|---:|---|
| `lpm_airfoil` | aerodynamics | Cp on a Joukowski airfoil, 120 surface points | **0.108** (900 designs) | 0.977 | 0.13 | REVIEW |
| `lpm_car` | aerodynamics | Cp on the Ahmed body, 1751 points | **0.130** (10) | 0.882 | 0.14 | REVIEW |
| `lpm_cavity_ghia` | fluid dynamics | u and v on the Ghia cavity centrelines, 128 points | **0.087** (80) | 0.979 | 0.10 | REVIEW |
| `lpm_nozzle` | propulsion | Wall Mach and p/p_chamber of a converging-diverging nozzle, 100 points | 0.042 (400) | 0.666 | 0.02 | REJECT |
| `lpm_reservoir_opm` | porous media | Pressure and saturations of SPE10 Model 1 under OPM Flow, 400 points | 0.157 (98) | 0.535 | 0.10 | REJECT |
| `lpm_fin` | heat transfer | Fin temperature of an extruded-fin heat sink, 47–71 points | 0.204 (300) | 0.585 | 0.05 | REJECT |
| `lpm_shift_wing` | aerodynamics | Cp on the NASA CRM from the SHIFT-Wing corpus, 2048 points | 0.347 (14) | 0.911 | 0.15 | REJECT |

Read the last three columns together. Every model is **5–11× better than the constant-field baseline**, which is what
makes it usable at all as a screening surrogate. Three of them (`lpm_airfoil`, `lpm_car`, `lpm_cavity_ghia`) also meet
the tolerance their family declared — those are the ones to start from for an industrial triage. The other four do not,
and their cards say it: the number is published, the gate is recorded as failed, and no tier label hides it.

The bundled numbers are recomputed on a **held-out sample** (up to 150 designs) that ships with the release; the
campaign's full-set number travels beside it under `campaign/` with the count of designs it was measured on. The two
agree to well under 10 % on every family that has more than 14 held-out designs.

## Design-space models

A field model does not fit the tabular `predict` of the verified surrogates: its input is a design — a body, drawn by
the family, plus an operating point — and its output is the field on that body's surface.

```python
m = pp.zoo.load("lpm_nozzle")
out = m.predict(area_ratio_exit=8.0, chamber_ratio=5.0, throat_radius_m=0.05, half_angle_deg=20.0,
                gamma=1.2, r_gas_j_kg_k=330.0)
out["mach"].shape                     # (1, 202): one design in, 202 surface points out

rich = m.predict_design(...)          # adds "std" (ensemble spread) and "report" (OOD score and why)
rich["report"][0]                     # {'ood': False, 'ood_score': 0.19, 'reasons': [], 'extrapolates': False}
```

`m.in_range(...)` and the validity range in the card are the family's declared geometry and operating bounds; a design
outside them warns (`pp.zoo.OutOfRangeWarning`) and its prediction is an extrapolation. The OOD report measures the
design against the bodies the model actually trained on, so "outside the declared box" and "far from what was fitted"
are two different answers, and both are given.

## Fine-tuning on a base model

Every model in the library is a base that can be fine-tuned on new data, with a guard that refuses to make it worse:

```python
res = pp.zoo.finetune("lpm_nozzle", new_designs, epochs=200, lr=2e-4, freeze_geometry=True)
print(res.summary())                  # lpm_nozzle: heldout/relative_l2 0.0431 -> ...
if res.accepted:
    res.save("my_nozzle")             # a directory reloadable with pp.zoo.load_dir
else:
    res.save("my_nozzle", force=True) # the card records the regression
```

- For the tabular models `new_data` is `(inputs, outputs)`, a dataset split or a mapping of columns, and `replay=True`
  mixes the original training split back in.
- For a design-space model `new_data` is a set of designs: the same mapping the bundled held-out samples use
  (`params`, `conditioning`, `points`, `normals`, `target`, `local`, `offsets`), a path to such an `.npz`, or a list of
  `pinneapple_neural.lpm.Design`. `freeze_geometry=True` (the default) trains the readout on the bodies the model
  already knows; `False` lets the geometry encoder move too, which is what a genuinely new body needs.
- Replay is not available for a design-space model: the release ships the held-out sample, never the training designs,
  and replaying the held-out set would contaminate the guard. `finetune` warns instead of pretending.

The guard is the model's own grouped relative L2 on the original held-out sample: a fine-tune that makes it worse by
more than `tolerance` (2 % by default) is refused unless `force=True`, and the card of the saved copy records before,
after, the tolerance and whether it was forced.

## Fine-tuning on a small fraction of the data

`pp.zoo.finetune` answers "does my new data make it worse". The other question a user arrives with — *I have 5 % of a
dataset and no budget for the rest: is fine-tuning the shipped model worth it?* — has its own call, with a protocol
stated once and three measurements instead of one:

```python
import pinneapple as pp

res = pp.zoo.finetune_recipe("airfoil_cst_rans_mlp")   # 5 % of the train split, its own gate as the target
print(res.table())          # pretrained | fine-tuned | from scratch, all on the untouched test split
res.claim()                 # FinetuneClaimError when the defined error was not reached
```

The split is leakage-safe (a train row that is also a test row raises instead of being averaged in), the recipe is a
`Recipe` of stated parameters (fraction, frozen trunk or not, lr, epochs, early stopping), and the third column — the
same architecture trained from scratch on the same rows — is what makes a claim about pretraining meaningful. Measured
on the airfoil model: fine-tuned on 16 rows it reaches Cd 0.55 % (target 2 %), the from-scratch baseline 3.5 %.
[Guide](finetune_recipe.md).

## Datasets: the runs behind the numbers

`pp.datasets` is the same registry for data, and the simulation evidence on this machine ships through it rather than
as weights — a solver run is not a model, and pretending otherwise would put a case directory behind `pp.zoo.load`.

```python
pp.datasets.list()                                  # 27 names, models' training sets and solver runs alike
info = pp.datasets.info("sim_openfoam_ahmed_body")   # solver, mesh, convergence, provenance, what it verifies
split = pp.datasets.load("sim_openfoam_ahmed_body", split="blocks")   # one block per processor
split["cell_xyz_m"], split["p"], split["U"]
```

A simulation dataset's split is its block dimension: the meshes of a grid ladder, the processors of a decomposed run,
the regions of a `chtMultiRegionFoam` case, the cases of a parametric study, the report steps of a reservoir run.
`offsets` says where each block starts in the flattened arrays, and the split's description names the blocks. The
tabular training sets (`airfoil_rans_cst_re4e6`, `heatsink_forced_convection`, …) keep the usual
`train/val/cal/test` split a surrogate is fitted and scored on.

`docs/MODELS_AND_DATASETS.md` is one page per model and per dataset — what it does, the numbers, how it was made, and
the command that calls it — generated from the manifest and the cards by `scripts/zoo/build_report.py`; the same page
is committed as [MODELS_AND_DATASETS.pdf](../MODELS_AND_DATASETS.pdf).

## What is in the library, and what is not

The library ships what passed a quality gate, plus — as experimental — what is reproducible and honestly measured.
Everything else stays out, with the reason:

| Candidate | Why it is not in the library |
|---|---|
| The other ~40 LPM design spaces of `pinneapple_neural.lpm_pipeline.families()` | No fitted model was audited for them: the campaign fitted and verified seven. Fitting one is `python -m benchmarks.lpm_campaign --families <name> --out <dir>`, then `scripts/zoo/build_lpm.py`. |
| `airfoil_cst_rans_gnn` | Rejected during the zoo's own build: the graph model did not beat the MLP at equal budget. See `docs/dev/model_dataset_inventory.md`. |
| ~~The industrial studies of issue #3150~~ | **Now shipped**: `zhu_solidification_1d` (verified — its reference is the root-found similarity solution, bundled), `coldplate_pod_nn` and `windfarm_fno` (experimental — their reference archives are external, so the zoo publishes the studies' numbers and records that it did not recompute them). |
| The OpenFOAM, CalculiX, SU2 and OPM runs kept on this machine | **Shipped, as datasets rather than as weights**: seven entries, one per solver run — `sim_su2_naca0012_euler`, `sim_calculix_pipe_param`, `sim_openfoam_naca0012_rans_ladder`, `sim_openfoam_ahmed_body`, `sim_openfoam_cht_heat_exchanger`, `sim_openfoam_channel_jet`, `sim_opm_spe10_model1`. `scripts/zoo/build_simdata.py` reads each case's own files (ASCII or binary, whatever the solver wrote) and `pp.datasets.load` reads them back. The full case directories stay where they ran; the manifest records the path. |

## Adding a model

1. Produce it and record what it is: weights as a plain `state_dict`, a `config.json`, and the reference cases it is
   measured on.
2. Write the adapter: subclass `pinneapple_hub.zoo.ZooModel` (tabular, `_build`/`_forward`/`metrics`/`physics_checks`)
   or reuse `pinneapple_hub.zoo._lpm.LPMFamilyModel` for a design space.
3. Build it with `scripts/zoo/build_assets.py` (tabular) or `scripts/zoo/build_lpm.py` (design spaces): both rewrite
   `manifest.json` with SHA-256 per file, compute the card metrics with the zoo's own `evaluate`, run `validate` and
   refuse to write a release whose gate the model does not meet — unless the tier is `experimental` and the override
   records why.
4. Regenerate the catalogue: `python -c "import pinneapple as pp; print(pp.zoo.catalogue())" > docs/guides/zoo_catalogue.md`.
5. Run `tests/test_model_zoo.py` and, for a design space, `tests/test_zoo_lpm.py`.
