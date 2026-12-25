# DrivAerML metadata and auxiliary road-car scalar evaluation (#101)

**Scope**: civilian passenger road-car scalar coefficients only; no full-field prediction, CFD execution, official force integration, optimization or submission. Previous FieldBench and FluidsBench contracts/scoring untouched. The official full-field release is large: source API reports example run_1 boundary VTP 659,606,189 B and two native volume parts 26,843,545,600 and 22,208,751,243 B; no field assets acquired. The official FluidsBench repository at revision `052c2a959df093ada80a1a0deb46701ae1a43a4a` declares dataset/evaluator `drivaerml-native-v3-candidate` / `drivaerml-evaluator-v3-candidate`; do not interpret this auxiliary result as official scoring or verified submission eligibility. 

Primary original source: https://huggingface.co/datasets/neashton/drivaerml at pinned revision `5d448b209bf654503c64ce7261c34fa125f46392`, CC BY-SA 4.0 (original LICENSE.txt, hash below). Credit Ashton, Mockett, Fuchs, Fliessbach, Hetmann, Knacke, Schonwald, Skaperdas, Fotiadis, Walle, Hupertz and Maddix (2024), [DrivAerML: High-Fidelity Computational Fluid Dynamics Dataset for Road-Car External Aerodynamics](https://arxiv.org/abs/2408.11969). Source split docs https://huggingface.co/datasets/neashton/drivaerml/blob/main/splits/README.md and benchmark guide https://fluidsbench.org/datasets/drivaerml/. No raw third-party source, per-case predictions, geometry vectors or model weights committed. Private evidence retains licence and attribution.

Actual small aggregate tables acquired:
- `geo_parameters_all.csv` 77,574 B, SHA256 `2d4e8b3f166d1facab2a38821af2c3cc1dbba47cfbb7bf0814e3e0bf1fe3e829`;
- `force_mom_constref_all.csv` 33,947 B, SHA256 `4e9e003da38ccdcacad359451079888361eae221d3c8dad7fd5682250d257865`;
- source `splits/manifest.json` 54,856 B, SHA256 `032a2e9f88926d9218a1943b51e650135cc78683cad6b0a38f3cf4f9dfba647d`;
- `LICENSE.txt` SHA256 `28a9529c7d0bb4dc51f4bf5c116a3d16ef247a052f7591466768ddf563fd1cf5`;
- official submission spec SHA256 `e078ebf3e1444c30390c374765098018151224c3617a101716f3c2f09a802008`.

Actual source contains 500 geometry rows, 484 force-label rows. Sixteen held-back geometry-only rows excluded completely; all 484 released geometry vectors distinct. Source full partition 400/34/50, medium 133/34/50, scarce 67/34/50, super-scarce 11/34/50; geometry/high-drag/low-drag/rear-separation each 339/48/97. All eight immutable source test sets matched benchmark JSON case indexes by unique case membership, with published digest checks. No synthetic labels. Source geometry features are the 16 original geometric descriptors (allowlist from source header), not case identifiers, output-derived diagnostics, split roles, flow images or forces. Outputs Cd and Cl from *constant-reference* force CSV, dimensionless. Not actual simulation fields or recomputed forces.

Auxiliary measured source `037bc865fa68523e513aba218452d1195a4e0259`, actual Torch CPU 2.16.0, deterministic seed 9231, 80 fixed AdamW epochs, 16→64→64→2 GELU MLP (5,378 parameters), 400 train/34 development/50 locked. Training-only geometry and scalar normalization, fixed final checkpoint, no locked selection. Fixed train-only mean and ridge (lambda 1) baselines. Five unit tests passed for explicit allowlist, train-only normalization, exact source test membership/hash/leakage refusal, and per-output metrics. Later lint changes are style/set-equivalent only; no retraining with locked data.

| Locked dimensionless scalar | MLP RMSE | Mean baseline RMSE | Ridge baseline RMSE | MLP relative L2 | MLP R² |
|---|---:|---:|---:|---:|---:|
| Cd | .004551753 | .031402957 | .006292391 | .015750906 | .976961694 |
| Cl | .009554678 | .062164389 | .011773462 | .123849557 | .971936808 |

Actual auxiliary model outperforms both baselines on 50 source-locked cases. Separate illustrative scalar accuracy threshold .10: Cd passes; Cl fails, despite high R². VeriPhysics auxiliary report **REJECT** (3 passed, 1 failed, 5 not run). Full native field conservation, boundary conditions, PDE residual, force integration and official support coverage explicitly *not run*. No field score, official rank, physical verification or industry qualification.

Private checkpoint SHA256 `0c9aea0a29e69bff76d961823a0acfd3ed792f14cd571728db9b2290493adf61`, scalar dataset `c1281b82b0044174443a072d691efb6bf11dd0e092b56a5132869afe9219076c`, locked prediction file `b24a6e25a6f072148b2bb962c3fc52da8726bcfed9151611e2414d28f8c5d54f`, summary/report `f8af84bd644c2142493c9a8c364abfa4542b2ed1dea32edb3f32bd4c312d989d`. Model, data, original licensed source, split/index hashes, and genuine private parity/loss figures separately preserved. No raw source/derived weights in the public repository and no release, merge or submission.
