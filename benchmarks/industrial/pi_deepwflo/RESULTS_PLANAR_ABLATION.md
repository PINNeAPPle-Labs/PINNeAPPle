# PI-DeepWFLO: paired FNO planar-difference ablation

[Published study](https://doi.org/10.1016/j.egyai.2025.100553) ·
[Public CFD data, CC BY 4.0](https://doi.org/10.5281/zenodo.15809637) ·
[Base architecture and inference](MODEL_CARD.md)

![Paired held-out metrics and error difference for a predetermined layout](figures/pi-deepwflo-planar-ablation.png)

## Method

This is an ablation of the PINNeAPPle FNO, not a recreation of the authors'
hierarchical encoder–decoder or physics losses. Both arms use the frozen
96/16/16 grouped layout split, 50×50 grid, architecture, normalization,
training budget (32 epochs, batch size 8, AdamW 0.002), and validation-only
checkpoint selection. Train matched initializations/seeds 42, 43, and 44.
The control uses velocity error alone. The experimental arm additionally
penalizes the difference between the **predicted and CFD horizontal**
centered-difference sum D ≈ ∂u/∂x + ∂v/∂y. Normalize D by the RMS of the
training CFD D, and add its squared error at a fixed weight of 0.5.
The stencil omits constant grid spacing in both arms and excludes outer
cells. The training reference is **CFD D, not zero**: a horizontal slice
does not provide the vertical derivative or the full momentum balance.
No tests informed the arm or baseline hyperparameters.

## Held-out results

Median of three paired seeds on the 16 layouts:

| Metric | Supervised FNO | FNO + planar target |
|---|---:|---:|
| Wake-only streamwise RMSE (m/s) | 0.6844 | 0.6697 |
| Global streamwise RMSE (m/s) | 0.3087 | 0.3021 |
| Global crosswind RMSE (m/s) | 0.2017 | 0.2003 |
| Planar difference MAE (undivided m/s) | 0.1027 | 0.0958 |
| Normalized rotor-strip power proxy Spearman | 0.903 | 0.918 |

Wake RMSE improved in every pair: **yes**.
The plot shows paired seeds separately and the change in streamwise
absolute error in layout 10, chosen by minimum held-out ID before scoring
(blue means improvement). The derivative comparison validates agreement
with the archived cropped CFD only. The rotor strip proxy still is not
annual energy production. Three matched runs are a limited robustness
check, not a statistical claim for other datasets or farms.

## Model artifacts

[Per-seed weights and SHA-256 manifest](planar_ablation_manifest.json)
lists all six checkpoints, including the already archived Seed 42 control.
Five new pickle-free NPZ state dictionaries are stored next to it under
`models/`. Reload preserved every new prediction exactly on the 16 test
layouts. Use `model_artifact.load_weights` for either arm: inference inputs
and outputs are unchanged. The planar target is only used in training.
See [full per-run metrics, split and VeriPhysics checks](planar_ablation_results.json).
Three stencil/gradient regression tests passed. No original weights were
found, and none of these artifacts is a reproduction of the authors' full
architecture or AEP optimization.

```bash
OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. python benchmarks/industrial/pi_deepwflo/ablate_planar.py /tmp/pi-deepwflo --out /tmp/pi-deepwflo-planar
PYTHONPATH=. python benchmarks/industrial/pi_deepwflo/test_planar_ablation.py
```
