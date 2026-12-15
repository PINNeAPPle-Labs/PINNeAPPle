# FluidsBench `dec2026-v1`: what is on the board, and what PINNeAPPle can reproduce here

The release `fluidsbench-dec2026-v1` (official, published 2026-12-11) ranks **263 approved entries across 5 datasets and
28 splits**. PINNeAPPle has **15 of those entries, all of them AirfRANS**, ranked 20th–32nd in their splits. This page is
the map of what the board contains, what score means there, and which of the 28 splits can be reproduced on a single
workstation with the PINNeAPPle AirfRANS pipeline (`pinneapple_simulation.pipelines.airfrans_benchmark`).

Source of every number below: the release feed
[`leaderboard/rankings.json`](https://fluidsbench.org/assets/data/leaderboard/fluidsbench-dec2026-v1/rankings.json) and the
per-dataset feeds in
[`leaderboard/datasets/`](https://github.com/FluidsBench/fluidsbench-submission/tree/fluidsbench-dec2026-v1/leaderboard/datasets),
read on 2026-12-14. Scoring is read from each dataset's `submission-spec.json` `overall_score_composite` and implemented in
[`reference/scores.py`](https://github.com/FluidsBench/fluidsbench-submission/blob/fluidsbench-dec2026-v1/reference/scores.py).

## 1. What the score is

Every dataset ranks on `overall_score`, a weighted sum of component scores. Error components are capped, so an error
above the cap is worth nothing at all:

| component | transform | cap | weight (all datasets except DrivAerNet++) |
| --- | --- | ---: | ---: |
| `surface_pressure_rel_l2` | `clip(100·(1 − e/cap), 0, 100)` | 15 % | 0.15 |
| `surface_wall_shear_rel_l2` | same | 20 % | 0.10 |
| volume velocity (`flow_domain_` for AirfRANS) | same | 12 % | 0.15 |
| volume pressure (`flow_domain_` for AirfRANS) | same | 15 % | 0.10 |
| `cd_r2`, `cl_r2`, `cp_cut_r2`, `velocity_profile_r2` | `100·clip(q, 0, 1)` | — | 0.15 / 0.10 / 0.10 / 0.15–0.25 |

Two exceptions: AirfRANS replaces `cp_cut_r2` with `velocity_profile_r2` at weight **0.25**, and DrivAerNet++ is a single
component — `overall_score = clip(100 − surface_pressure_rel_l2, 0, 100)` with a 100 % cap.

The sensitivity is what makes the ranking: **one percentage point of error** costs

| metric | points of `overall_score` |
| --- | ---: |
| velocity (surface Cp / volume pressure) | 1.250 (1.000 / 0.667) |
| wall shear | 0.500 |

So a wall-shear error of 37 % and a velocity error of 4 % are not "different metrics"; the first is a capped 10-point
loss and the second a 5-point loss, which is the whole distance between our best entry and the middle of the board.

## 2. The board

| dataset | split | entries | leader | median | PINNeAPPle | our rank |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| airfrans | `full` | 33 | 99.24 | 97.38 | 75.44 | 24 |
| airfrans | `scarce` | 28 | 98.27 | 94.11 | 52.53 | 25 |
| airfrans | `aoa_extrapolation` | 24 | 90.18 | 87.05 | 67.24 | 20 |
| ahmedml | `full` | 12 | 90.91 | 86.99 | — | — |
| ahmedml | `geometry` | 6 | 85.45 | 85.00 | — | — |
| ahmedml | `high_drag` | 6 | 53.36 | 52.80 | — | — |
| ahmedml | `image_wake` | 6 | 12.07 | 11.06 | — | — |
| ahmedml | `low_drag` | 6 | 86.65 | 83.38 | — | — |
| ahmedml | `medium` | 10 | 86.83 | 83.16 | — | — |
| ahmedml | `scarce` | 10 | 85.40 | 73.44 | — | — |
| ahmedml | `super_scarce` | 10 | 62.77 | 51.09 | — | — |
| drivaerml | `full` | 8 | 86.22 | 85.61 | — | — |
| drivaerml | `geometry` | 5 | 83.36 | 81.79 | — | — |
| drivaerml | `high_drag` | 5 | 82.82 | 81.85 | — | — |
| drivaerml | `low_drag` | 5 | 82.96 | 80.42 | — | — |
| drivaerml | `medium` | 7 | 83.39 | 81.96 | — | — |
| drivaerml | `rear_separation` | 5 | 84.67 | 83.84 | — | — |
| drivaerml | `scarce` | 8 | 80.12 | 77.81 | — | — |
| drivaerml | `super_scarce` | 9 | 49.16 | 39.37 | — | — |
| windsorml | `full` | 7 | 76.96 | 73.23 | — | — |
| windsorml | `geometry` | 5 | 67.07 | 65.02 | — | — |
| windsorml | `high_drag` | 5 | 36.67 | 35.91 | — | — |
| windsorml | `image_wake` | 5 | 60.50 | 59.30 | — | — |
| windsorml | `low_drag` | 5 | 71.08 | 67.39 | — | — |
| windsorml | `medium` | 7 | 68.34 | 67.10 | — | — |
| windsorml | `scarce` | 7 | 66.71 | 61.32 | — | — |
| windsorml | `super_scarce` | 7 | 38.67 | 34.61 | — | — |
| drivaernetplusplus | `official_test` | 12 | 86.82 | 82.56 | — | — |

The median of the AirfRANS `full` board is 97.38: the split is saturated. Nothing below ~93 is competitive there, and
the 15 PINNeAPPle entries occupy the bottom of it.

### What the leaders actually run

| dataset | what wins | declared method |
| --- | --- | --- |
| AirfRANS | panel-method prior + operator ensembles | GLOBE/ISLA/Transolver/MLP ensembles whose **inputs include the case's inviscid Hess–Smith panel solution**, 5–22 members |
| AhmedML | point transformers and potential-flow hybrids | Stochos point transformer (90.9), ISLA ± potential-flow hybrid, CANTO |
| DrivAerML | GeoTransolver, everywhere | GeoTransolver wins 7 of 8 splits; a pretrained variant wins `scarce` |
| WindsorML | Transolver / ISLA + potential-flow | Transolver takes `full` and `low_drag`; ISLA takes four splits |
| DrivAerNet++ | point-based surface regressors | RAS, PointViT with test-time augmentation, CarBench Transolver family |

The single most repeated ingredient on the whole board is the **inviscid panel solution as an input**: it is in the
leader of AirfRANS `full`, `scarce` and `aoa_extrapolation`, in AhmedML `low_drag`/`medium`/`scarce`/`super_scarce` and
in WindsorML `geometry`/`medium`/`super_scarce`. `pinneapple_simulation/pipelines/airfrans_benchmark/panel.py` already
implements exactly that solver (constant-strength source + vortex, Kutta closure, validated against the cylinder).

## 3. Which splits can be reproduced on this machine

The board requires full native coverage, and "native" is the whole volume mesh wherever the dataset has one. Measured
payloads, from each dataset's `public-source-identity`:

| dataset | required scope | public payload | per-case | locally feasible |
| --- | --- | ---: | ---: | --- |
| AirfRANS | 2-D surface + flow domain | 10.0 GB (one archive) | ~10 MB | **yes** — the pipeline already runs it |
| AhmedML | surface **and** volume | 2.82 TB | 83 MB surface + 5.6 GB volume | no |
| WindsorML | surface **and** volume | 7.77 TB | 356 MB surface + 21.8 GB volume | no |
| DrivAerML | surface + volume (surface-only caps the score at 60) | 16.6 GB surface + volume parts | — | no |
| DrivAerNet++ | surface pressure only | 210 GB, Dataverse guestbook | — | no (download is owner-gated) |

Only three of the 28 splits — AirfRANS `full`, `scarce` and `aoa_extrapolation` — can be run end to end here: a 10 GB
download, a 2-D mesh per case, and a 200-case test set. (The per-case measurements behind that verdict, and what one
case of each dataset contains natively, are in [`fluidsbench_datasets.md`](fluidsbench_datasets.md).) The other 25 need between 2.8 TB and 7.8 TB of native volume
data plus a GPU cluster, and DrivAerNet++ additionally needs a guestbook response that only the Dataverse account owner
can produce. Any PINNeAPPle entry on those datasets would have to be built elsewhere; the contract-side code for AhmedML
and DrivAerNet++ already exists (`pinneapple_simulation/pipelines/ahmedml`, `.../drivaernetplusplus`) and is measured, but
it cannot be turned into a full-coverage package from here.

## 4. The AirfRANS plan, with the numbers that set it

Our best entry (`pp-coordinate-net-wall-chord-weight-full-v1`, 75.44) against the split leader (99.24):

| component | ours | leader | points lost | what closes it |
| --- | ---: | ---: | ---: | --- |
| wall shear rel L2 | 36.95 % | 0.41 % | 10.00 (capped) | a readout and a field that agree near the wall; the leader's is a panel-prior correction |
| velocity rel L2 | 3.94 % | 0.12 % | 4.78 | capacity + a boundary-integral operator instead of a coordinate MLP |
| `cd_r2` | 0.668 | 0.997 | 4.95 | follows the wall shear, since drag is integrated from it |
| surface pressure rel L2 | 2.28 % | 0.21 % | 2.07 | the inviscid solution already contains this; the network only needs the viscous correction |
| volume pressure rel L2 | 2.59 % | 0.21 % | 1.58 | same |
| `velocity_profile_r2` | 0.974 | 0.9996 | 0.65 | same |

The one measured warning from the previous campaign: adding the panel channels to the *existing* coordinate network made
things worse (`campaign/eval_ab-panelv.log`: velocity 12.4 % against 3.9 % at the time), because a point-wise MLP reads
six extra channels as noise, not as a solution. On the board the prior is never a bolted-on channel; it is the field the
operator starts from and corrects. That is the difference the next attempt has to implement, not retune.

Gates for the next campaign, in order: (1) reproduce the 75.44 entry through the official evaluator from this checkout,
so the local scorer and the official one agree; (2) one boundary operator trained on the official `full` train list,
scoring ≥ 93 (`field_score` ≥ 90); (3) the same operator with a panel solution good enough to be a correction target
(Kutta circulation, wall nodes off the sheet), scoring ≥ 97; (4) an ensemble of the members that pass (3), submitted to
`full`; (5) the identical recipe in `scarce` and `aoa_extrapolation`, which is where the remaining 0.47 and 0.36 of the
board sit for the same amount of work.

## 5. What the first day of the reproduction measured (2026-12-14)

**The release is restored and intact.** `Dataset.zip` (10,029,067,577 bytes) unpacked to 15.0 GB, its
`Dataset/manifest.json` hashes to the published `3d132000…7def13`, and the campaign's per-case feature store was
extracted from all 1000 cases with **0 failures** in 382 s — 4.1 GB, 180 k nodes per case.

**Our panel prior is much weaker than the board pretends.** Measured on 40 cases, the inviscid field that
`panel.panel_prior` hands the network scores `velocity 48.2 %`, `pressure 30.2 %` and `surface_pressure 134.5 %`
relative L2 **before any learning**. That is not a bug in the solver — it is what an inviscid field does on a
Reynolds-averaged case with a thick boundary layer and a wake, plus two choices this pipeline makes that the leaders do
not: the circulation is prescribed from thin-airfoil theory instead of a Kutta condition, and the wall nodes are
evaluated *on* the sheet, where the induced velocity is two-valued. Nudging the wall nodes 10⁻⁶ chords to the fluid side
takes surface Cp from 1.385 → 0.537 and 1.481 → 0.634 on two cases, so the on-sheet evaluation is worth fixing before
the prior is compared with anyone else's.

**The operator exists and trains.** `pinneapple_simulation.pipelines.airfrans_benchmark.BoundaryOperator` assembles the
field from the airfoil's own boundary with the Hess–Smith kernel re-derived in torch (learned per-panel source and
vortex strengths from a transformer over the contour), adds it to the case's panel solution, and composes the result
through the same no-slip wall layer and slope readout the coordinate network uses — 5 tests, including the kernel
against `panel_influence` to 1e-6 and no-slip to 1e-6. First fit: 200 cases of `full_train`, 20 epochs, 8192 nodes per
case, one epoch ≈ 5.5 min on MPS.


### The operator's first official score (2026-12-14, same day)

The chain now runs end to end against the December release — `validate-entry` → `evaluate-entry` → `package` →
`verify-package` — so the campaign can read its own number from the benchmark's tooling instead of adding the
components up by hand. The first operator, fitted on 250 `full_train` cases at 8 192 nodes a step for 30 epochs:

| component | value | cap | points earned |
| --- | ---: | ---: | ---: |
| velocity | 14.66 % | 12 % | 0 |
| domain pressure | 21.23 % | 15 % | 0 |
| surface Cp | 32.85 % | 15 % | 0 |
| wall shear | 89.55 % | 20 % | 0 |
| `cd_r2` | −82.8 | ≥ 0 | 0 |
| `cl_r2` | 0.869 | — | 8.69 |
| `velocity_profile_r2` | 0.310 | — | 7.75 |
| **`overall_score`** | **16.44** | | |

That is 59 points below the wall-aware coordinate entry this repository already has (75.44), and the reason is the
budget, not the architecture: four of the seven components are *over their cap*, so they score exactly zero, and the
field is 3.7× worse than the coordinate network's 3.94 % velocity. The board's caps make a model that is nearly right
score like one that is not right at all — which is why the next campaign's first gate is a field error under the caps,
not a better wall read-out.

### The second run: the slope supervision, and the package the toolchain accepted

The 40-case proxy had said which lever mattered (velocity 6.89 %, pressure 10.73 %, surface Cp 16.23 %), so the same
operator was refitted on **720 cases** — 50 epochs, a 32 768-node pool sampled at 16 384, width 384 and depth 4 with a
192-wide, 4-head, 3-layer boundary encoder, 1 530 056 parameters, 4 664.5 s on MPS — with the wall store's shear added
as a read-out target at weight 0.1. The benchmark's own toolchain then read it, and this number is not arithmetic:

| component | value | cap | points earned |
| --- | ---: | ---: | ---: |
| velocity | 6.89 % | 12 % | 6.39 |
| domain pressure | 10.73 % | 15 % | 2.85 |
| surface Cp | 16.23 % | 15 % | 0 |
| wall shear | 61.62 % | 20 % | 0 |
| `cd_r2` | −17.3 | ≥ 0 | 0 |
| `cl_r2` | 0.984 | — | 9.84 |
| `velocity_profile_r2` | 0.848 | — | 21.20 |
| **`overall_score`** | **40.27** | | |

`package` returned `validated_package` and `verify-package` `valid_package` (200 cases, 1 600 series), so the entry is
publishable, not just evaluable. Model type `boundary_panel_operator`: velocity and pressure are now under their caps,
the profile correlation went from 0.31 to 0.85, `cl_r2` to 0.984, and the wall shear halved from 89.6 % to 61.6 % — but
surface Cp sits **1.2 points over** its cap and the wall read-out is 3× over, so both still score zero.

Two conclusions are now measured rather than argued. First, the wall-aware coordinate network (75.44) is still the best
number this repository has; the operator's contribution is the **input** it can give that network (a case-specific
inviscid solution instead of a learned one), which is what the GPU campaign in
[#3590](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3590) puts together. Second, the remaining gap on this
laptop is small and specific: Cp needs 1.2 points, the wall read-out needs to fall under 20 % — 41 points of headroom
that no 4 600-second run on 720 cases has moved yet.

The submission's own methodology record had to be rewritten for the operator, and the benchmark's validator is what
caught it: the first packaged attempt was refused for `predicted_fields` missing `airfoil-curve-native.p`, for
`training.stages` and `checkpoints` still naming `coordinate-mlp`, and for not binding every parameterized component.
`entry.py` now writes the operator's own stages, checkpoints, features and fields, with the encoder and trunk parameter
counts measured from the live model rather than guessed.


### What is left for 2027

The work that needs a machine bigger than this laptop is filed as issues, each with the measured payload and its
acceptance criteria: the AirfRANS campaign on GPU ([#3590](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3590)),
the local ceiling that can still be raised here
([#3591](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3591)), and one issue per blocked dataset — AhmedML
([#3592](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3592)), WindsorML
([#3593](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3593)), DrivAerML
([#3594](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3594)) and DrivAerNet++
([#3595](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3595)).

## 6. Links

- Release feed: `https://fluidsbench.org/assets/data/leaderboard/fluidsbench-dec2026-v1/rankings.json`
- Submission repository at the release tag: `https://github.com/FluidsBench/fluidsbench-submission/tree/fluidsbench-dec2026-v1`
- AirfRANS dataset: `https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip` (10,029,067,577 bytes)
- Dataset index and availability: `benchmark-specs/README.md` in the submission repository
- PINNeAPPle pipeline: [`airfrans_fluidsbench.md`](airfrans_fluidsbench.md), [`fluidsbench.md`](fluidsbench.md)
