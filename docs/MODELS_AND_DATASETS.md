![ChordIQ](assets/brand/chordiq-logo-light.png)

# Models and datasets

Every pre-trained model and every dataset the PINNeAPPle library ships, with what each one does, the numbers it
was measured at, how it was generated or trained, and the command that calls it. This page is generated from
the zoo by `scripts/zoo/build_report.py` -- the manifest, the model cards and the dataset cards -- so it cannot
drift from what `pp.zoo.load` and `pp.datasets.load` actually return. The usage guide is
[the model library](guides/model_library.md); the one-line catalogue is [the zoo catalogue]
(guides/zoo_catalogue.md). A PDF of this page is [MODELS_AND_DATASETS.pdf](MODELS_AND_DATASETS.pdf).

**Two tiers.** *verified* means the card metrics reproduce on an independent reference and the trust report is
APPROVED. *experimental* means a reproducible base -- weights, card, held-out sample, fine-tuning hook -- whose
own gate is not met or not yet reviewed outside this repository; its card prints the measured number and the
verdict verbatim.

## How to use this, step by step

```python
import pinneapple as pp

# 1. What is there? A group is the problem you arrive with, a tier is how far the model has been checked.
pp.zoo.groups()                       # {'aerodynamics': [...], 'heat transfer': [...], ...}
pp.zoo.tiers()                        # {'verified': [...], 'experimental': [...]}
pp.zoo.list(group="heat transfer")    # the models for a heat sink

# 2. Read the card before you use the number: what it predicts, on what range, measured how.
card = pp.zoo.info("heatsink_forced_mlp")
print(card.to_markdown())

# 3. Load it (files checked against the manifest's SHA-256) and predict.
model = pp.zoo.load("heatsink_forced_mlp")
out = model.predict({"fin_height_mm": 25.0, "fin_thickness_mm": 1.2, "pitch_mm": 3.0, "length_mm": 60.0,
                     "width_mm": 60.0, "velocity_m_s": 3.0})

# 4. Ask whether the point is one the model was fitted for: the declared box and the distance to the training
#    bodies are two different answers, and both are given.
model.in_range({...})                 # inside the card's validity_range?
model.predict_design(**design)        # adds the OOD score and the reasons, for a design-space model

# 5. Measure it again on your own cases, or run the repository's own gate over it.
pp.zoo.evaluate(model)                # the card's metrics, recomputed on the held-out sample
pp.zoo.validate(model).resumo()       # the trust report: APPROVED / REVIEW / REJECT, check by check

# 6. Fine-tune it on your data; the guard refuses a fine-tune that makes the held-out error worse.
res = pp.zoo.finetune("heatsink_forced_mlp", (X_new, y_new), epochs=200, lr=1e-4, replay=True)
print(res.summary())

# 7. Keep it: a directory with weights, config and card, reloadable anywhere.
res.save("my_heatsink")
model = pp.zoo.load_dir("my_heatsink")

# 8. Datasets load the same way, split by split.
test = pp.datasets.load("airfoil_rans_cst_re4e6", split="test")
X, Y = test.xy(["T0", "T1", "T2", "M0", "M1", "M2", "alpha_deg"], ["Cl", "Cd", "Cm"])
```

Every command below is generated from the item it belongs to, and each model's call was executed while this
page was built.

## Models at a glance

| Model | Tier | Group | What it does | Headline metric | Verdict |
|---|---|---|---|---|---|
| [`airfoil_cst_rans_mlp`](#airfoil-cst-rans-mlp) | verified | aerodynamics | Airfoil aerodynamic coefficients (Cl, Cd, Cm) from shape and angle of attack, 2-D steady RANS | test/Cl_mae = 0.002848; test/Cd_mape_pct = 0.5447; test/Cm_mae = 0.0004539 | APPROVED |
| [`coldplate_pod_nn`](#coldplate-pod-nn) | experimental | heat transfer | Dual-chip cold plate: mid-plane temperature field from six operating conditions | published/mae_k = 1.448 | REVIEW |
| [`heatsink_forced_mlp`](#heatsink-forced-mlp) | verified | heat transfer | Plate-fin heat sink in ducted forced convection: base-to-air thermal resistance and pressure drop | test/R_mean_abs_pct = 0.7115; test/dP_mean_abs_pct = 1.041 | APPROVED |
| [`heatsink_natural_mlp`](#heatsink-natural-mlp) | verified | heat transfer | Plate-fin heat sink in natural convection (vertical fins, free air): base-to-air thermal resistance | test/R_mean_abs_pct = 0.4687 | APPROVED |
| [`lpm_airfoil`](#lpm-airfoil) | experimental | aerodynamics | Cambered Joukowski airfoil: surface Cp over camber, thickness and incidence | heldout/relative_l2 = 0.1029 | REVIEW |
| [`lpm_car`](#lpm-car) | experimental | aerodynamics | Ahmed body at Re 7.7e4 to 2.3e5: surface Cp over a published OpenFOAM RANS campaign | heldout/relative_l2 = 0.1303 | REVIEW |
| [`lpm_cavity_ghia`](#lpm-cavity-ghia) | experimental | fluid dynamics | Cavidade de Ghia (1982): u e v nas linhas centrais, do OpenFOAM e contra a tabela medida | heldout/relative_l2 = 0.08728 | REVIEW |
| [`lpm_fin`](#lpm-fin) | experimental | heat transfer | Extruded-fin heat sink: fin temperature over the design space | heldout/relative_l2 = 0.2223 | REJECT |
| [`lpm_nozzle`](#lpm-nozzle) | experimental | propulsion | Converging-diverging nozzle: wall Mach and pressure across the design space | heldout/relative_l2 = 0.04313 | REJECT |
| [`lpm_reservoir_opm`](#lpm-reservoir-opm) | experimental | porous media | SPE10 Model 1 no OPM Flow: pressão e saturações ao longo de cinco anos de injeção | heldout/relative_l2 = 0.1568 | REJECT |
| [`lpm_shift_wing`](#lpm-shift-wing) | experimental | aerodynamics | CRM da NASA no SHIFT-Wing: Cp de superfície em oitenta e dois variantes resolvidos fora daqui | heldout/relative_l2 = 0.3474 | REJECT |
| [`rover_contact_grc1_viper`](#rover-contact-grc1-viper) | verified | terramechanics | Wheel-soil contact forces of a rigid grousered wheel on lunar regolith simulant (terramechanics) | test/Fx_rmse_N = 0.2201; test/Fz_rmse_N = 0.4697; test/My_rmse_Nm = 0.07066 | APPROVED |
| [`windfarm_fno`](#windfarm-fno) | experimental | wind energy | Wind farm: steady velocity plane from the turbine layout and the upstream speed | published/wake_u_rmse_m_s = 0.6825 | REVIEW |
| [`zhu_solidification_1d`](#zhu-solidification-1d) | verified | manufacturing | 1-D sharp-interface solidification: temperature against the similarity coordinate | heldout/rmse_k = 0.003234 | APPROVED |

## Datasets at a glance

| Dataset | What it contains | Where it came from | Splits |
|---|---|---|---|
| [`airfoil_rans_cst_re4e6`](#airfoil-rans-cst-re4e6) | Airfoil RANS campaign, CST shapes, Re 4e6 (OpenFOAM, k-omega SST) | examples/handoff_cases/airfoil_ld/results (campaign_runs.csv | train 340, test 60, naca_reference 36, xfoil_naca2412 9, grid_study 3 |
| [`airfoil_rans_cst_re4e6_fields`](#airfoil-rans-cst-re4e6-fields) | Airfoil RANS flow fields, CST shapes, Re 4e6 (436 OpenFOAM runs, 20064-cell O-grid) | pinneapple_design.aero.dataset.plan(100, 4) (seed 7) run wit | train 340, test 60, naca_reference 36 |
| [`blackhole_riaf_density_256`](#blackhole-riaf-density-256) | Accretion onto a Schwarzschild black hole: 2.5-D viscous hydro density frames (256 x 128) | examples/black_hole_weather/simulate.py --nr 256 --ntheta 12 | convergence 12, grid_r 192, grid_theta 96, ood_alpha0.3 401, test 401, train 1604, val 401 |
| [`burgers_1d_li2021`](#burgers-1d-li2021) | 1-D viscous Burgers, Li et al. (2021) operator-learning benchmark (1200 trajectories, 1024 points) | python scripts/zoo/operator_data.py generate --out DIR (inpu | train 1000, test 200 |
| [`cylinder_wake_lbm`](#cylinder-wake-lbm) | Confined cylinder wake, lattice-Boltzmann, Re 20-100 (9 runs, 720 vorticity snapshots, 240 x 100) | python scripts/zoo/cylinder_data.py generate --out DIR; pinn | train 480, test 240 |
| [`darcy_2d_li2021`](#darcy-2d-li2021) | 2-D Darcy flow, Li et al. (2021) operator-learning benchmark (1200 coefficient / pressure pairs, 128 x 128) | python scripts/zoo/operator_data.py generate --out DIR (inpu | train 1000, test 200 |
| [`heatsink_forced_convection`](#heatsink-forced-convection) | Plate-fin heat sinks in ducted forced convection (6000 physics-engine solves) | apps/heatsink_sizer/artifacts/dataset_forced.json.gz (python | test 900, cal 600, val 600, train 3900 |
| [`heatsink_natural_convection`](#heatsink-natural-convection) | Plate-fin heat sinks in natural convection (5000 physics-engine solves) | apps/heatsink_sizer/artifacts/dataset_natural.json.gz (seed  | test 750, cal 500, val 500, train 3250 |
| [`lpm_airfoil_heldout`](#lpm-airfoil-heldout) | Held-out sample of Cambered Joukowski airfoil: surface Cp over camber, thickness and incidence | LPM campaign (/Users/yanbarros/lpm-campaign) | heldout 150 |
| [`lpm_car_heldout`](#lpm-car-heldout) | Held-out sample of Ahmed body at Re 7.7e4 to 2.3e5: surface Cp over a published OpenFOAM RANS campaign | LPM campaign (/Users/yanbarros/lpm-campaign) | heldout 10 |
| [`lpm_cavity_ghia_heldout`](#lpm-cavity-ghia-heldout) | Held-out sample of Cavidade de Ghia (1982): u e v nas linhas centrais, do OpenFOAM e contra a tabela medida | LPM campaign (/Users/yanbarros/lpm-campaign) | heldout 80 |
| [`lpm_fin_heldout`](#lpm-fin-heldout) | Held-out sample of Extruded-fin heat sink: fin temperature over the design space | LPM campaign (/Users/yanbarros/lpm-campaign) | heldout 150 |
| [`lpm_nozzle_heldout`](#lpm-nozzle-heldout) | Held-out sample of Converging-diverging nozzle: wall Mach and pressure across the design space | LPM campaign (/Users/yanbarros/lpm-campaign) | heldout 150 |
| [`lpm_reservoir_opm_heldout`](#lpm-reservoir-opm-heldout) | Held-out sample of SPE10 Model 1 no OPM Flow: pressão e saturações ao longo de cinco anos de injeção | LPM campaign (/Users/yanbarros/lpm-campaign) | heldout 98 |
| [`lpm_shift_wing_heldout`](#lpm-shift-wing-heldout) | Held-out sample of CRM da NASA no SHIFT-Wing: Cp de superfície em oitenta e dois variantes resolvidos fora daqui | LPM campaign (/Users/yanbarros/lpm-campaign) | heldout 14 |
| [`navier_stokes_2d_li2021_nu1e-3`](#navier-stokes-2d-li2021-nu1e-3) | 2-D incompressible Navier-Stokes (vorticity), nu = 1e-3, Li et al. (2021) benchmark (1200 runs, 64 x 64, t 0-50) | python scripts/zoo/operator_data.py generate --out DIR (inpu | train 1000, test 200 |
| [`rover_contact_grc1_viper`](#rover-contact-grc1-viper) | Wong-Reece wheel-soil contact forces, GRC-1 simulant, VIPER wheel | pinneapple_simulation.terramechanics.WongReeceModel (scripts | train 3600, test 2000 |
| [`sim_calculix_pipe_param`](#sim-calculix-pipe-param) | Plate with a hole: a parametric CalculiX study (six cases) | calculix | nodes 1512, cases 6 |
| [`sim_openfoam_ahmed_body`](#sim-openfoam-ahmed-body) | Ahmed body at 25 m/s: a decomposed OpenFOAM run, merged | openfoam | blocks 32000 |
| [`sim_openfoam_channel_jet`](#sim-openfoam-channel-jet) | Channel jet: an interFoam run of liquid into a channel | openfoam | blocks 32000 |
| [`sim_openfoam_cht_heat_exchanger`](#sim-openfoam-cht-heat-exchanger) | Heat exchanger: a converged conjugate heat transfer run (three regions) | openfoam | regions 24000 |
| [`sim_openfoam_naca0012_rans_ladder`](#sim-openfoam-naca0012-rans-ladder) | NACA 0012 RANS: the three-mesh ladder of the airfoil surrogate's solver verification | openfoam | cases 18378 |
| [`sim_opm_spe10_model1`](#sim-opm-spe10-model1) | SPE10 Model 1 under OPM Flow: the run's summary report | opm-flow | summary 720 |
| [`sim_su2_naca0012_euler`](#sim-su2-naca0012-euler) | NACA 0012 in Euler flow: SU2 surface distribution and convergence | su2 | surface 200, history 3000, meta 1 |
| [`single_wheel_tests`](#single-wheel-tests) | Published single-wheel testbed points (drawbar pull, sinkage, torque vs slip) | RoverDevKit, data/validation/single_wheel_experiments.csv, c | all 27 |
| [`thermal_channel_cfd`](#thermal-channel-cfd) | Actuated heated-channel CFD, 2-D incompressible flow + heat (82 trajectories, 128 x 32, 101 snapshots) | python scripts/zoo/thermal_channel_data.py generate --out DI | train 48, val 8, test_same_family 12, test_unseen_sinusoid 8, test_unseen_edge_steps 6 |
| [`zhu_solidification_1d_reference`](#zhu-solidification-1d-reference) | 1-D solidification: the sharp-interface similarity solution | benchmarks/industrial/zhu_am_bench_2018/solidification_1d.py | heldout 1501 |

---

## The models

Each section is the model's own card, rendered from what ships with it, over the two calls it exists for:
one prediction and one fine-tune.

<a id="airfoil-cst-rans-mlp"></a>

### airfoil_cst_rans_mlp

`pp.zoo.load("airfoil_cst_rans_mlp")` · `pp.zoo.info("airfoil_cst_rans_mlp")` · `pp.zoo.evaluate("airfoil_cst_rans_mlp")`


![Model against reference on the 60 cases of the test split (Cl MAE 0.002848; Cd MAE 9.116e-05; Cm MAE 0.0004539). The ensemble spread is what the fine-tune guard reads.](figures/zoo/airfoil_cst_rans_mlp.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("airfoil_cst_rans_mlp")           # weights checked against the manifest's SHA-256
out = model.predict({
    "T0": 0.235519,
    "T1": 0.215361,
    "T2": 0.195097,
    "M0": 0.058294,
    "M1": 0.016703,
    "M2": 0.09483,
    "alpha_deg": 0.810289,
})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("airfoil_cst_rans_mlp").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("airfoil_cst_rans_mlp", (X_new, y_new), epochs=200, lr=1e-4, replay=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_airfoil_cst_rans_mlp")     # reload with pp.zoo.load_dir("my_airfoil_cst_rans_mlp")

# X_new is (n, 7): T0, T1, T2, M0, M1, M2, alpha_deg
# y_new is (n, 3): Cl, Cd, Cm
# replay=True mixes the model's original training split back in so the fine-tune cannot forget it.
```

# airfoil_cst_rans_mlp

Ensemble of 5 MLPs (8 -> 96 -> 96 -> 96 -> 3, SiLU, bootstrap) mapping a 6-weight CST airfoil and the angle of attack to lift, drag and quarter-chord moment coefficients of a fully turbulent, incompressible 2-D RANS solution at Re = 4e6. The ensemble spread is returned as an uncertainty.

**Task:** Airfoil aerodynamic coefficients (Cl, Cd, Cm) from shape and angle of attack, 2-D steady RANS

## Inputs

| Name | Unit | Description |
|---|---|---|
| `T0` | - | CST thickness weight, leading edge |
| `T1` | - | CST thickness weight, mid chord |
| `T2` | - | CST thickness weight, aft |
| `M0` | - | CST camber weight, front |
| `M1` | - | CST camber weight, mid chord |
| `M2` | - | CST camber weight, aft |
| `alpha_deg` | deg | angle of attack |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `Cl` | - | lift coefficient (per unit span, chord 1) |
| `Cd` | - | drag coefficient |
| `Cm` | - | pitching-moment coefficient about c/4 |

## Validity range

- `T0`: [0.1, 0.24]
- `T1`: [0.08, 0.22]
- `T2`: [0.08, 0.22]
- `M0`: [-0.03, 0.08]
- `M1`: [-0.02, 0.14]
- `M2`: [-0.04, 0.12]
- `alpha_deg`: [-2.0, 14.0]
- `reynolds`: 4000000.0
- `mach`: incompressible
- `geometry_family`: 2nd-order Bernstein CST, upper = M + T, lower = M - T, trailing-edge thickness 0.25 % chord
- `regime`: fully turbulent (k-omega SST), attached to mildly separated; deep stall (Cl swing > 0.1 over the last 500 iterations) was excluded from training

## Known limitations

- Drag at high lift reads ~14 % high on the campaign grid (20k cells) compared with finer grids/XFOIL; the surrogate inherits the solver's bias, it does not correct it.
- Not valid in deep stall, at other Reynolds numbers, compressible flow or outside the CST bounds.
- Accuracy is against the same solver and grid that generated the training data (interpolation error); the solver's own error against experiment is the larger term.

## Architecture
- `MLPEnsemble` — `{"k": 5, "width": 96, "in_dim": 8, "out_dim": 3, "activation": "SiLU", "targets": ["Cl", "log Cd", "Cm"]}`

## Physics
- steady incompressible RANS, k-omega SST (OpenFOAM v1912 simpleFoam)

## Validation
Reference: Held-out OpenFOAM RANS runs on 15 airfoil shapes never seen in training (60 runs) and 36 NACA 0012/2412/4412/4415 runs excluded from training. The solver is verified: 3-grid study on NACA 2412 at alpha 4 deg (Cd GCI 1.9 %, observed order 2.4; Cl within 0.02 %), XFOIL 6.99 tripped (Cl -2.3 %, Cd +4.5 %), lift slope 0.110/deg vs 0.110/deg thin-airfoil theory, NASA TMR NACA 0012 SST (Cd 0.00812 vs 0.0081).

| Metric | Value |
|---|---|
| test/Cl_mae | 0.0028476635807695894 |
| test/Cl_max_abs | 0.019326576151895702 |
| test/Cd_mae | 9.115975415693806e-05 |
| test/Cd_max_abs | 0.0011104396736285153 |
| test/Cd_mape_pct | 0.5447462642571239 |
| test/Cd_p90_pct | 1.0353616187191836 |
| test/Cm_mae | 0.0004539437796155409 |
| test/Cm_max_abs | 0.0025451080196258954 |
| test/n | 60.0 |
| naca_reference/Cl_mae | 0.003231396365459536 |
| naca_reference/Cl_max_abs | 0.028683417593309724 |
| naca_reference/Cd_mae | 0.00013511379859050402 |
| naca_reference/Cd_max_abs | 0.0013729081470662922 |
| naca_reference/Cd_mape_pct | 0.615631882294239 |
| naca_reference/Cd_p90_pct | 1.1373013614073955 |
| naca_reference/Cm_mae | 0.00022242696868302747 |
| naca_reference/Cm_max_abs | 0.0019696524520329602 |
| naca_reference/n | 36.0 |
| xfoil_naca2412/Cl_mae | 0.010092481383557984 |
| xfoil_naca2412/Cl_max_abs | 0.02017109433227715 |
| xfoil_naca2412/Cd_mae | 0.00028128564747221293 |
| xfoil_naca2412/Cd_max_abs | 0.0009061347505152015 |
| xfoil_naca2412/Cd_mape_pct | 2.812720929821659 |
| xfoil_naca2412/Cd_p90_pct | 6.872440265354455 |
| xfoil_naca2412/Cm_mae | 0.0009800236757100693 |
| xfoil_naca2412/Cm_max_abs | 0.0012370981942770864 |
| xfoil_naca2412/n | 9.0 |

## Trust
Decision: **APPROVED** · score 1.00 · coverage 100%


## Training data

- dataset: airfoil_rans_cst_re4e6
- split: by shape (seed 3, 15 % of LHS shapes held out)
- source: examples/handoff_cases/airfoil_ld (campaign), apps/aero_optimizer/model/surrogate.pt

License: apache-2.0

## Citation
```
PINNeAPPle contributors (2026). Airfoil RANS campaign (OpenFOAM v1912 simpleFoam, k-omega SST, Re 4e6, 436 runs) and MLP-ensemble surrogate. PINNeAPPle model zoo, https://github.com/PINNeAPPle-Labs/PINNeAPPle
```

<a id="coldplate-pod-nn"></a>

### coldplate_pod_nn

`pp.zoo.load("coldplate_pod_nn")` · `pp.zoo.info("coldplate_pod_nn")` · `pp.zoo.evaluate("coldplate_pod_nn")`

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("coldplate_pod_nn")           # weights checked against the manifest's SHA-256
out = model.predict({
    "chip1_thermal_heat_flux": 896268.0,
    "chip2_thermal_heat_flux": 903883.0,
    "inlet1_momentum_mass_flow_rate": 0.00743285,
    "inlet1_thermal_total_temperature": 320.7,
    "inlet2_momentum_mass_flow_rate": 0.00748798,
    "inlet2_thermal_total_temperature": 320.245,
})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("coldplate_pod_nn").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("coldplate_pod_nn", (X_new, y_new), epochs=200, lr=1e-4, replay=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_coldplate_pod_nn")     # reload with pp.zoo.load_dir("my_coldplate_pod_nn")

# X_new is (n, 6): chip1_thermal_heat_flux, chip2_thermal_heat_flux, inlet1_momentum_mass_flow_rate, inlet1_thermal_total_temperature, inlet2_momentum_mass_flow_rate, inlet2_thermal_total_temperature
# y_new is (n, 2): temperature_k, temperature_std_k
# replay=True mixes the model's original training split back in so the fine-tune cannot forget it.
```

# coldplate_pod_nn

Four spatial POD modes plus a 6 -> 64 -> 64 -> 32 -> 4 MLP (ReLU, dropout 0.1) map two chip heat fluxes, two inlet mass flow rates and two inlet temperatures to the temperature on the cold plate's mid-plane (11 110 nodes). Three seeds are shipped; their spread is the uncertainty.

**Task:** Dual-chip cold plate: mid-plane temperature field from six operating conditions

## Inputs

| Name | Unit | Description |
|---|---|---|
| `chip1_thermal_heat_flux` | W/m^2 | chip1.thermal.heat_flux (the study's own field name) |
| `chip2_thermal_heat_flux` | W/m^2 | chip2.thermal.heat_flux (the study's own field name) |
| `inlet1_momentum_mass_flow_rate` | kg/s | inlet1.momentum.mass_flow_rate (the study's own field name) |
| `inlet1_thermal_total_temperature` | K | inlet1.thermal.total_temperature (the study's own field name) |
| `inlet2_momentum_mass_flow_rate` | kg/s | inlet2.momentum.mass_flow_rate (the study's own field name) |
| `inlet2_thermal_total_temperature` | K | inlet2.thermal.total_temperature (the study's own field name) |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K | mid-plane temperature, 11110 nodes |
| `temperature_std_k` | K | spread across the three seeds |

## Validity range

- `note`: the study's supported conditions: cases 1-100 of the published dataset
- `nodes`: 11110

## Known limitations

- The reference fields are the published CFD archive (doi:10.1016/j.aitf.2026.100040), not shipped here: the card's metrics are the study's measured values and the zoo did not recompute them.
- 70 of the 400 test cases fall outside the development box; their error is reported separately in the study's results.
- Simulation reference, not experimental validation; 2-D mid-plane, not the volumetric field.

## Architecture
- `POD(4) + MLP 6-64-64-32-4` — `{"pod_modes": 4, "mlp": [6, 64, 64, 32, 4], "seeds": [42, 43, 44]}`

## Physics

## Validation
Reference: The published CFD dataset of Curl & Hu (doi:10.1016/j.aitf.2026.100040), 400 held-out test fields; the study reports MAE 1.448 K, RMSE 1.973 K, R2 0.99815 on them.

| Metric | Value |
|---|---|
| published/mae_k | 1.4481894712469685 |
| published/rmse_k | 1.9725927297549333 |
| published/r2 | 0.9981548032413817 |
| published/peak_mae_k | 3.1957512622385162 |
| published/inside_box_mae_k | 1.3762107466146685 |

## Cost
- train_seconds: 7.301308156000005
- inference_seconds: 0.00994311149997884

## Trust
Decision: **REVIEW** · score — · coverage 0%

- card metrics reproduced on the stored reference (max relative difference): não executada — the reference cases are external to this repository (see the card's data_lineage)
- the reference cases are external to this repository (doi:10.1016/j.aitf.2026.100040); the card's metrics are the study's measured values and the zoo did not recompute them here: não executada — reference archive not bundled
- cobertura 0% abaixo do mínimo de 60%

Published despite REVIEW: experimental tier: REVIEW; measured against a published archive that is not bundled: the zoo reports the study's numbers and records that it did not recompute them

## Training data

- family: curl_hu_coldplate
- reference_source: doi:10.1016/j.aitf.2026.100040
- artifact: benchmarks/industrial/curl_hu_coldplate/models/pinneapple-coldplate-pod-nn.npz
- inputs_sha256: 620490ff6fddaa7fd05fd56aac6e24a572e67cdb7b6e7f2ada40cdce54cf8be7

License: apache-2.0

## Citation
```
Curl & Hu (2026) doi:10.1016/j.aitf.2026.100040
```

<a id="heatsink-forced-mlp"></a>

### heatsink_forced_mlp

`pp.zoo.load("heatsink_forced_mlp")` · `pp.zoo.info("heatsink_forced_mlp")` · `pp.zoo.evaluate("heatsink_forced_mlp")`


![Model against reference on the 900 cases of the test split (r_base_k_w MAE 0.008047; pressure_drop_pa MAE 0.6893).](figures/zoo/heatsink_forced_mlp.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("heatsink_forced_mlp")           # weights checked against the manifest's SHA-256
out = model.predict({
    "base_width_mm": 44.7278,
    "base_depth_mm": 138.196,
    "base_thickness_mm": 3.54108,
    "n_fins": 15,
    "fin_thickness_mm": 0.81635,
    "fin_height_mm": 15.0093,
    "k_w_mk": 183.817,
    "source_width_mm": 13.5681,
    "source_depth_mm": 21.6939,
    "t_ambient_c": 27.7717,
    "air_velocity_m_s": 4.20166,
    "power_w": 297.703,
})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("heatsink_forced_mlp").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("heatsink_forced_mlp", (X_new, y_new), epochs=200, lr=1e-4, replay=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_heatsink_forced_mlp")     # reload with pp.zoo.load_dir("my_heatsink_forced_mlp")

# X_new is (n, 12): base_width_mm, base_depth_mm, base_thickness_mm, n_fins, fin_thickness_mm, fin_height_mm, k_w_mk, source_width_mm, source_depth_mm, t_ambient_c, air_velocity_m_s, power_w
# y_new is (n, 3): r_base_k_w, pressure_drop_pa, r_base_upper95_k_w
# replay=True mixes the model's original training split back in so the fine-tune cannot forget it.
```

# heatsink_forced_mlp

PINNeAPPle ModelRegistry 'bench_mlp' (4 x 128, SiLU) on log-scaled geometry, material and operating variables, trained on 6000 solves of the HeatSink Sizer physics engine (Teertstra composite parallel-plate model, 3-D finite-volume base conduction, developing-flow pressure drop). Returns the resistance, the pressure drop and a split-conformal 95 % upper bound on the resistance.

**Task:** Plate-fin heat sink in ducted forced convection: base-to-air thermal resistance and pressure drop

## Inputs

| Name | Unit | Description |
|---|---|---|
| `base_width_mm` | mm | base width (across the fins) |
| `base_depth_mm` | mm | base depth = flow length |
| `base_thickness_mm` | mm | base plate thickness |
| `n_fins` | - | number of fins |
| `fin_thickness_mm` | mm | fin thickness |
| `fin_height_mm` | mm | fin height |
| `k_w_mk` | W/(m K) | material thermal conductivity |
| `source_width_mm` | mm | heat-source footprint width |
| `source_depth_mm` | mm | heat-source footprint depth |
| `t_ambient_c` | degC | ambient (inlet) air temperature |
| `air_velocity_m_s` | m/s | approach air velocity |
| `power_w` | W | dissipated power |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `r_base_k_w` | K/W | thermal resistance, base to ambient air |
| `pressure_drop_pa` | Pa | air-side pressure drop |
| `r_base_upper95_k_w` | K/W | split-conformal 95 % upper bound on r_base_k_w |

## Validity range

- `base_width_mm`: [30.0, 200.0]
- `base_depth_mm`: [30.0, 200.0]
- `base_thickness_mm`: [2.0, 15.0]
- `fin_thickness_mm`: [0.6, 4.0]
- `fin_height_mm`: [8.0, 80.0]
- `k_w_mk`: [150.0, 400.0]
- `source_frac_w`: [0.15, 1.0]
- `source_frac_d`: [0.15, 1.0]
- `t_ambient_c`: [0.0, 50.0]
- `fin_gap_mm`: [0.6, 12.0]
- `fin_gap_note`: gap sampled in 0.8-10 mm, then the fin count is rounded; the realised gaps of the training designs span 0.56-12.2 mm
- `air_velocity_m_s`: [0.5, 6.0]
- `power_w`: [10.0, 400.0]
- `regime`: ducted (no bypass) laminar/developing forced convection in air

## Known limitations

- Ducted flow: real heat sinks with bypass lose 20-50 % of the airflow; correct the velocity first.
- Convection correlations carry a typical +-15 % accuracy; the surrogate's own error (<1 % mean) is against the engine, not against a measurement.
- Screening tool: re-verify a chosen design with the physics engine.

## Architecture
- `bench_mlp` — `{"in_dim": 13, "out_dim": 2, "width": 128, "depth": 4, "act": "silu", "targets": ["log R", "log dP"]}`

## Physics
- Teertstra, Yovanovich & Culham (2000) composite parallel-plate Nusselt number
- 3-D finite-volume conduction in the base (spreading resistance)
- developing-flow friction + entry/exit losses for the pressure drop

## Validation
Reference: 900 held-out designs solved by the HeatSink Sizer physics engine (pinneapple_design.thermal.heatsink.engine). The engine is checked against independent methods: Lee et al. spreading (1-5 %), Stephan developing-flow Nu + e-NTU (0-5 %), fully developed friction (2-4 %), FVM grid convergence < 2 %.

| Metric | Value |
|---|---|
| test/R_mean_abs_pct | 0.7115466916915623 |
| test/R_p95_abs_pct | 2.0860917200835067 |
| test/R_max_abs_pct | 5.880426003868012 |
| test/dP_mean_abs_pct | 1.040685707438438 |
| test/dP_p95_abs_pct | 2.6957943093947287 |
| test/dP_max_abs_pct | 10.00446805248465 |
| test/R_upper95_coverage_pct | 95.77777777777777 |
| test/n | 900.0 |

## Trust
Decision: **APPROVED** · score 1.00 · coverage 100%


## Training data

- dataset: heatsink_forced_convection
- source: apps/heatsink_sizer/artifacts/{surrogate_forced.pt,dataset_forced.json.gz}

License: apache-2.0

## Citation
```
PINNeAPPle contributors (2026). HeatSink Sizer forced-convection surrogate. PINNeAPPle model zoo, https://github.com/PINNeAPPle-Labs/PINNeAPPle
```

<a id="heatsink-natural-mlp"></a>

### heatsink_natural_mlp

`pp.zoo.load("heatsink_natural_mlp")` · `pp.zoo.info("heatsink_natural_mlp")` · `pp.zoo.evaluate("heatsink_natural_mlp")`


![Model against reference on the 750 cases of the test split (r_base_k_w MAE 0.04199).](figures/zoo/heatsink_natural_mlp.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("heatsink_natural_mlp")           # weights checked against the manifest's SHA-256
out = model.predict({
    "base_width_mm": 85.6305,
    "base_depth_mm": 87.183,
    "base_thickness_mm": 4.99737,
    "n_fins": 15,
    "fin_thickness_mm": 1.38136,
    "fin_height_mm": 12.9024,
    "k_w_mk": 281.774,
    "source_width_mm": 28.218,
    "source_depth_mm": 40.7197,
    "t_ambient_c": 11.241,
    "power_w": 39.4607,
})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("heatsink_natural_mlp").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("heatsink_natural_mlp", (X_new, y_new), epochs=200, lr=1e-4, replay=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_heatsink_natural_mlp")     # reload with pp.zoo.load_dir("my_heatsink_natural_mlp")

# X_new is (n, 11): base_width_mm, base_depth_mm, base_thickness_mm, n_fins, fin_thickness_mm, fin_height_mm, k_w_mk, source_width_mm, source_depth_mm, t_ambient_c, power_w
# y_new is (n, 2): r_base_k_w, r_base_upper95_k_w
# replay=True mixes the model's original training split back in so the fine-tune cannot forget it.
```

# heatsink_natural_mlp

PINNeAPPle ModelRegistry 'bench_mlp' (4 x 128, SiLU) on log-scaled geometry, material and operating variables, trained on 5000 solves of the HeatSink Sizer physics engine in natural convection (Bar-Cohen & Rohsenow composite correlation, 3-D finite-volume base conduction) with monotonicity constraints: a hinge penalty keeps d log R / d log k and d log R / d log(source width) negative on the training designs and on random in-range designs (pinneapple_design.thermal.heatsink.monotone). Returns the resistance and a split-conformal 95 % upper bound.

**Task:** Plate-fin heat sink in natural convection (vertical fins, free air): base-to-air thermal resistance

## Inputs

| Name | Unit | Description |
|---|---|---|
| `base_width_mm` | mm | base width (across the fins) |
| `base_depth_mm` | mm | base depth (fin length) |
| `base_thickness_mm` | mm | base plate thickness |
| `n_fins` | - | number of fins |
| `fin_thickness_mm` | mm | fin thickness |
| `fin_height_mm` | mm | fin height |
| `k_w_mk` | W/(m K) | material thermal conductivity |
| `source_width_mm` | mm | heat-source footprint width |
| `source_depth_mm` | mm | heat-source footprint depth |
| `t_ambient_c` | degC | ambient air temperature |
| `power_w` | W | dissipated power |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `r_base_k_w` | K/W | thermal resistance, base to ambient air |
| `r_base_upper95_k_w` | K/W | split-conformal 95 % upper bound on r_base_k_w |

## Validity range

- `base_width_mm`: [30.0, 200.0]
- `base_depth_mm`: [30.0, 200.0]
- `base_thickness_mm`: [2.0, 15.0]
- `fin_thickness_mm`: [0.6, 4.0]
- `fin_height_mm`: [8.0, 80.0]
- `k_w_mk`: [150.0, 400.0]
- `source_frac_w`: [0.15, 1.0]
- `source_frac_d`: [0.15, 1.0]
- `t_ambient_c`: [0.0, 50.0]
- `fin_gap_mm`: [2.2, 30.6]
- `fin_gap_note`: gap sampled in 2.5-20 mm, then the fin count is rounded; the realised gaps of the training designs span 2.2-30.6 mm
- `power_w`: [1.0, 80.0]
- `regime`: natural convection in free air, vertical fins, no radiation

## Known limitations

- Natural convection without radiation: at low power, radiation can carry a comparable share of the heat for black-anodised sinks; the reference does not model it.
- Correlation-based reference (typical +-15 % against experiments); the surrogate's own error is against the engine, not against a measurement.
- The engine's resistance rises with power on 0.5 % of designs (non-monotone correlation blending); the power law is checked on the model but not enforced in training.
- Screening tool: re-verify a chosen design with the physics engine.

## Architecture
- `bench_mlp` — `{"in_dim": 12, "out_dim": 1, "width": 128, "depth": 4, "act": "silu", "targets": ["log R"], "monotone": {"log_k": -1, "log_fw": -1}}`

## Physics
- Bar-Cohen & Rohsenow (1984) composite natural-convection correlation for vertical parallel plates
- 3-D finite-volume conduction in the base (spreading resistance)

## Validation
Reference: 750 held-out designs solved by the HeatSink Sizer physics engine (pinneapple_design.thermal.heatsink.engine). The engine is checked against independent methods: natural h vs Elenbaas (1942) 2 %, Lee et al. spreading (1-5 %), FVM grid convergence < 2 %.

| Metric | Value |
|---|---|
| test/R_mean_abs_pct | 0.46867034214113035 |
| test/R_p95_abs_pct | 1.5446053620114195 |
| test/R_max_abs_pct | 4.433409218069984 |
| test/R_upper95_coverage_pct | 97.06666666666666 |
| test/n | 750.0 |

## Trust
Decision: **APPROVED** · score 1.00 · coverage 100%


## Training data

- dataset: heatsink_natural_convection
- source: apps/heatsink_sizer/artifacts/dataset_natural.json.gz

License: apache-2.0

## Citation
```
PINNeAPPle contributors (2026). HeatSink Sizer natural-convection surrogate (monotone). PINNeAPPle model zoo, https://github.com/PINNeAPPle-Labs/PINNeAPPle
```

<a id="lpm-airfoil"></a>

### lpm_airfoil

`pp.zoo.load("lpm_airfoil")` · `pp.zoo.info("lpm_airfoil")` · `pp.zoo.evaluate("lpm_airfoil")`


![Design 0 of the held-out sample the release ships: the family's reference field (left) and the model's answer (right) on the same surface points, relative L2 0.048 on this design and 0.103 grouped over all 150 designs. Both axes are the family's length units; the short axis is stretched.](figures/zoo/lpm_airfoil.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("lpm_airfoil")           # weights checked against the manifest's SHA-256
out = model.predict({
    "thickness_x_c_m": -0.0214077,
    "camber_y_c_m": 0.00201513,
    "alpha_deg": 11.5372,
})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("lpm_airfoil").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("lpm_airfoil", "my_designs.npz", epochs=200, lr=2e-4, freeze_geometry=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_lpm_airfoil")     # reload with pp.zoo.load_dir("my_lpm_airfoil")

# my_designs.npz has the layout the shipped held-out sample uses:
#   pp.datasets.load("lpm_airfoil_heldout", split="heldout")
# freeze_geometry=True trains the readout on bodies the model already knows; False lets the geometry
# encoder move too, which is what a genuinely new body needs.
```

# lpm_airfoil

Cambered Joukowski airfoil: surface Cp over camber, thickness and incidence. A Large Physics Model over the design space: the geometry and the operating point in, the field on the body's surface out (cp on 120 to 120 points per design). Domain: aerodynamics / UAV, wind and compressor sections.

**Task:** Cambered Joukowski airfoil: surface Cp over camber, thickness and incidence

## Inputs

| Name | Unit | Description |
|---|---|---|
| `thickness_x_c_m` | - | design parameter of the family (bounds in validity_range) |
| `camber_y_c_m` | - | design parameter of the family (bounds in validity_range) |
| `alpha_deg` | - | design parameter of the family (bounds in validity_range) |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `cp` | - | the family's reference field on the body's surface points |

## Validity range

- `thickness_x_c_m`: [-0.09, -0.01]
- `camber_y_c_m`: [0.0, 0.06]
- `alpha_deg`: [-4.0, 14.0]
- `regime`: inside the family's declared geometry and operating bounds

## Known limitations

- gate accuracy: failed -- relative L2 against the reference on the held-out points
- the reference itself: analytic — Joukowski conformal map with the Kutta condition (exact potential flow), with the assumptions it lists
- agreement with a solver or with measured data for any geometry of this family
- whether the ensemble spread is calibrated: it is the spread between bootstrap heads
- behaviour outside the declared geometry and operating bounds of the family
- the gate accuracy: failed
- the gate conservation: not run
- the gate boundary: not run
- the gate residual: not run
- the metrics shipped with this release are recomputed on a 150-design sample of the held-out set; the campaign's full-set number is under campaign/held_out_relative_l2 (900 designs)

## Architecture
- `LargePhysicsModel` — `{"dim": 2, "n_fields": 1, "n_params": 1, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 128, "code": 32, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2}`

## Physics
- C_p=1-\left(\frac{V}{U}\right)^2,\quad \Gamma=-4\pi aU\sin(\alpha+\beta)

## Validation
Reference: Joukowski conformal map with the Kutta condition (exact potential flow) -- Milne-Thomson, Theoretical Hydrodynamics, 5th ed. (1968), ch. 6 (the Joukowski transformation); Anderson, Fundamentals of Aerodynamics, ch. 4 (Kutta condition and Kutta-Joukowski theorem). Assumptions: incompressible, inviscid, irrotational: no boundary layer, no separation, no drag from pressure; two-dimensional and steady; a cusped trailing edge, so the Kutta condition applies and the circulation is fixed by it

| Metric | Value |
|---|---|
| heldout/relative_l2 | 0.10288374158550168 |
| heldout/relative_l2_p90 | 0.540362153874211 |
| heldout/absolute_error_p90 | 0.39810862019658083 |
| heldout/constant_field_baseline_relative_l2 | 0.9759022960211572 |
| heldout/n_designs | 150.0 |
| campaign/held_out_relative_l2 | 0.10758843095968437 |
| campaign/held_out_relative_l2_p90 | 0.5990277388128787 |
| campaign/constant_field_baseline_relative_l2 | 0.9769649283521985 |
| campaign/n_designs | 900.0 |

## Cost
- trainable_parameters: 340964
- train_seconds: 2901.573
- device: mps

## Trust
Decision: **REVIEW** · score 0.67 · coverage 100%

- worst of the 150 stored held-out designs: 1.3175 against the family's tolerance 0.13: falhou
- score 0.67 abaixo do mínimo de 0.80

Published despite REVIEW: experimental tier: shipped as a reproducible base (weights, card, held-out sample, fine-tune hook) with the family's own verdict REVIEW and the measured held-out error on the card; not a verified model and not to be used as one without independent review

## Training data

- family: pp_airfoil
- dataset: lpm_airfoil_heldout
- campaign: /Users/yanbarros/lpm-campaign
- split: {'policy': 'random by geometry, fixed by the seed: a held-out body is never a training body', 'seed': 0, 'holdout_fraction': 0.25, 'n_train_designs': 2700, 'n_holdout_designs': 900, 'among_refined': [], 'n_train_geometries': 675, 'n_holdout_geometries': 225, 'locked_fraction': 0.0, 'n_locked_designs': 0, 'locked_policy': 'no locked split: the whole held-out is a validation set, and is read by the refinement round'}
- full_dataset: {'schema': 'pinneapple.lpm.dataset/1', 'seed': 0, 'n_designs': 3600, 'n_geometries': 900, 'conditions_per_geometry': 4}
- sample: {'n_designs': 150, 'n_points': 18000, 'n_parameters': 3, 'n_neighbourhood_features': 15, 'dtypes': {'params': 'float64[3]', 'conditioning': 'float32[1]', 'points': 'float32[2]', 'normals': 'float32[2]', 'target': 'float32[1]', 'local': 'float32[15]', 'offsets': 'int64'}}

License: apache-2.0

## Citation
```
Milne-Thomson, Theoretical Hydrodynamics, 5th ed. (1968), ch. 6 (the Joukowski transformation); Anderson, Fundamentals of Aerodynamics, ch. 4 (Kutta condition and Kutta-Joukowski theorem)
```

<a id="lpm-car"></a>

### lpm_car

`pp.zoo.load("lpm_car")` · `pp.zoo.info("lpm_car")` · `pp.zoo.evaluate("lpm_car")`


![The Ahmed body of design 0 of the held-out sample, rendered with the library's photoreal path (`pp.viz` over Blender Cycles) and coloured by cp: the family's reference (left) and the model (right). Relative L2 0.118 on this design, 0.130 grouped over all 10.](figures/zoo/lpm_car.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("lpm_car")           # weights checked against the manifest's SHA-256
out = model.predict({"slant_deg": 66.7585, "clearance_mm": 29.5625, "speed_ms": 17.7571})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("lpm_car").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("lpm_car", "my_designs.npz", epochs=200, lr=2e-4, freeze_geometry=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_lpm_car")     # reload with pp.zoo.load_dir("my_lpm_car")

# my_designs.npz has the layout the shipped held-out sample uses:
#   pp.datasets.load("lpm_car_heldout", split="heldout")
# freeze_geometry=True trains the readout on bodies the model already knows; False lets the geometry
# encoder move too, which is what a genuinely new body needs.
```

# lpm_car

Ahmed body at Re 7.7e4 to 2.3e5: surface Cp over a published OpenFOAM RANS campaign. A Large Physics Model over the design space: the geometry and the operating point in, the field on the body's surface out (cp on 1751 to 1751 points per design). Domain: aerodynamics / automotive, bluff-body wake (real RANS data).

**Task:** Ahmed body at Re 7.7e4 to 2.3e5: surface Cp over a published OpenFOAM RANS campaign

## Inputs

| Name | Unit | Description |
|---|---|---|
| `slant_deg` | - | design parameter of the family (bounds in validity_range) |
| `clearance_mm` | - | design parameter of the family (bounds in validity_range) |
| `speed_ms` | - | design parameter of the family (bounds in validity_range) |
| `slant_deg` | - | design parameter of the family (bounds in validity_range) |
| `clearance_mm` | - | design parameter of the family (bounds in validity_range) |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `cp` | - | the family's reference field on the body's surface points |

## Validity range

- `slant_deg`: [0.0, 40.0]
- `clearance_mm`: [30.0, 80.0]
- `speed_ms`: [20.0, 60.0]
- `regime`: inside the family's declared geometry and operating bounds

## Known limitations

- the reference itself: solver — steady 3-D RANS, OpenFOAM simpleFoam with k-omega SST on the Ahmed body half model, with the assumptions it lists
- agreement with a solver or with measured data for any geometry of this family
- whether the ensemble spread is calibrated: it is the spread between bootstrap heads
- behaviour outside the declared geometry and operating bounds of the family
- the gate conservation: not run
- the gate boundary: not run
- the gate residual: not run
- the metrics shipped with this release are recomputed on a 10-design sample of the held-out set; the campaign's full-set number is under campaign/held_out_relative_l2 (10 designs)

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 3, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 128, "code": 32, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2}`

## Physics
- C_p=\frac{p-p_\infty}{\frac{1}{2}\rho U^2}

## Validation
Reference: steady 3-D RANS, OpenFOAM simpleFoam with k-omega SST on the Ahmed body half model -- Ahmed, Ramm & Faltin (1984), Some salient features of the time-averaged ground vehicle wake, SAE 840300 (the body and its slant-angle drag curve); PINNeAPPle campaign ahmed_body_e2e in this repository (54 runs, L1 mesh with five prism layers, 800 iterations, outputs averaged over 400-800). Assumptions: steady RANS with a fully turbulent closure: the unsteady wake of a real car is time-averaged, not resolved; half model with a symmetry plane and a moving ground the campaign fixes; the ride height is the clearance parameter; the field is the pressure coefficient on the stored surface; the campaign also reports the drag breakdown, which is not part of this field; the mesh is L1: a grid study is part of the campaign's verification, not of this family

| Metric | Value |
|---|---|
| heldout/relative_l2 | 0.13033306281692858 |
| heldout/relative_l2_p90 | 0.15404428501271217 |
| heldout/absolute_error_p90 | 0.10008905231952667 |
| heldout/constant_field_baseline_relative_l2 | 0.8814886936353358 |
| heldout/n_designs | 10.0 |
| campaign/held_out_relative_l2 | 0.13033319576436148 |
| campaign/held_out_relative_l2_p90 | 0.1532260580341371 |
| campaign/constant_field_baseline_relative_l2 | 0.8816451997765822 |
| campaign/n_designs | 10.0 |

## Cost
- trainable_parameters: 344292
- train_seconds: 920.859
- device: mps

## Trust
Decision: **REVIEW** · score 0.67 · coverage 100%

- worst of the 10 stored held-out designs: 0.1614 against the family's tolerance 0.14: falhou
- score 0.67 abaixo do mínimo de 0.80

Published despite REVIEW: experimental tier: shipped as a reproducible base (weights, card, held-out sample, fine-tune hook) with the family's own verdict REVIEW and the measured held-out error on the card; not a verified model and not to be used as one without independent review

## Training data

- family: pp_car
- dataset: lpm_car_heldout
- campaign: /Users/yanbarros/lpm-campaign
- split: {'policy': 'the published split of the dataset: a held-out body was held out before training', 'seed': 0, 'holdout_fraction': 0.25, 'n_train_designs': 34, 'n_holdout_designs': 10, 'among_refined': [], 'n_train_geometries': 34, 'n_holdout_geometries': 10, 'locked_fraction': 0.0, 'n_locked_designs': 0, 'locked_policy': 'no locked split: the whole held-out is a validation set, and is read by the refinement round'}
- full_dataset: {'schema': 'pinneapple.lpm.dataset/1', 'seed': 0, 'n_designs': 44, 'n_geometries': 44, 'conditions_per_geometry': 3}
- sample: {'n_designs': 10, 'n_points': 17510, 'n_parameters': 5, 'n_neighbourhood_features': 21, 'dtypes': {'params': 'float64[5]', 'conditioning': 'float32[3]', 'points': 'float32[3]', 'normals': 'float32[3]', 'target': 'float32[1]', 'local': 'float32[21]', 'offsets': 'int64'}}

License: apache-2.0

## Citation
```
Ahmed, Ramm & Faltin (1984), Some salient features of the time-averaged ground vehicle wake, SAE 840300 (the body and its slant-angle drag curve); PINNeAPPle campaign ahmed_body_e2e in this repository (54 runs, L1 mesh with five prism layers, 800 iterations, outputs averaged over 400-800)
```

<a id="lpm-cavity-ghia"></a>

### lpm_cavity_ghia

`pp.zoo.load("lpm_cavity_ghia")` · `pp.zoo.info("lpm_cavity_ghia")` · `pp.zoo.evaluate("lpm_cavity_ghia")`


![Design 0 of the held-out sample the release ships: the family's reference field (left) and the model's answer (right) on the same surface points, relative L2 0.105 on this design and 0.087 grouped over all 80 designs.](figures/zoo/lpm_cavity_ghia.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("lpm_cavity_ghia")           # weights checked against the manifest's SHA-256
out = model.predict({"aspect": 0.822959, "reynolds": 876.861})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("lpm_cavity_ghia").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("lpm_cavity_ghia", "my_designs.npz", epochs=200, lr=2e-4, freeze_geometry=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_lpm_cavity_ghia")     # reload with pp.zoo.load_dir("my_lpm_cavity_ghia")

# my_designs.npz has the layout the shipped held-out sample uses:
#   pp.datasets.load("lpm_cavity_ghia_heldout", split="heldout")
# freeze_geometry=True trains the readout on bodies the model already knows; False lets the geometry
# encoder move too, which is what a genuinely new body needs.
```

# lpm_cavity_ghia

Cavidade de Ghia (1982): u e v nas linhas centrais, do OpenFOAM e contra a tabela medida. A Large Physics Model over the design space: the geometry and the operating point in, the field on the body's surface out (u, v on 128 to 128 points per design). Domain: fluids / CFD laminar incompressível, verificado contra Ghia, Ghia & Shin (1982).

**Task:** Cavidade de Ghia (1982): u e v nas linhas centrais, do OpenFOAM e contra a tabela medida

## Inputs

| Name | Unit | Description |
|---|---|---|
| `aspect` | - | design parameter of the family (bounds in validity_range) |
| `reynolds` | - | design parameter of the family (bounds in validity_range) |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `u` | - | the family's reference field on the body's surface points |
| `v` | - | the family's reference field on the body's surface points |

## Validity range

- `aspect`: [0.7, 1.4]
- `reynolds`: [100.0, 1000.0]
- `regime`: inside the family's declared geometry and operating bounds

## Known limitations

- gate accuracy: failed -- relative L2 against the reference on the held-out points
- the reference itself: solver — steady 2-D incompressible Navier-Stokes, OpenFOAM simpleFoam, verified against Ghia et al. (1982), with the assumptions it lists
- agreement with a solver or with measured data for any geometry of this family
- whether the ensemble spread is calibrated: it is the spread between bootstrap heads
- behaviour outside the declared geometry and operating bounds of the family
- the gate accuracy: failed
- the gate conservation: not run
- the gate boundary: not run
- the gate residual: not run
- the metrics shipped with this release are recomputed on a 80-design sample of the held-out set; the campaign's full-set number is under campaign/held_out_relative_l2 (80 designs)

## Architecture
- `LargePhysicsModel` — `{"dim": 2, "n_fields": 2, "n_params": 1, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 128, "code": 32, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2}`

## Physics
- \nabla\cdot\mathbf{u}=0,\quad \left(\mathbf{u}\cdot\nabla\right)\mathbf{u}=-\nabla p+\frac{1}{\mathrm{Re}}\nabla^{2}\mathbf{u},\quad \left.\mathbf{u}\right|_{y=H}=(U,0),\quad \mathrm{Re}=\frac{UL}{\nu}

## Validation
Reference: steady 2-D incompressible Navier-Stokes, OpenFOAM simpleFoam, verified against Ghia et al. (1982) -- Ghia, Ghia & Shin (1982), J. Comput. Phys. 48(3) 387-411, tabelas I e II (perfis u e v nas linhas centrais, Re 100 a 10000); OpenFOAM v2606, simpleFoam laminar, malha uniforme de 64 células por altura, resíduo 1e-6. Assumptions: laminar, incompressível, 2-D (a fatia é de uma célula com patches empty) e estacionário: a cavidade real de Ghia é um tanque 3-D e as tabelas são as do regime que já estabilizou; o perfil é comparado em 64 centros de célula, sem as duas paredes: lá o valor é a condição de contorno, e incluí-la premiaria o caso por ler o próprio dado de entrada; a verificação contra Ghia vale na razão de aspecto 1, que é a cavidade do experimento; com outra razão de aspecto o campo é do solver e a tabela não se aplica; acima de Re 1000 o solver estacionário não tem solução para achar nessas malhas, e o caso é recusado em vez de entregar um campo que parece convergido

| Metric | Value |
|---|---|
| heldout/relative_l2 | 0.08728002968450946 |
| heldout/relative_l2_p90 | 0.1024570912675148 |
| heldout/absolute_error_p90 | 0.03509013205766678 |
| heldout/constant_field_baseline_relative_l2 | 0.9788295723133336 |
| heldout/n_designs | 80.0 |
| campaign/held_out_relative_l2 | 0.08728004812243749 |
| campaign/held_out_relative_l2_p90 | 0.10242922977000332 |
| campaign/constant_field_baseline_relative_l2 | 0.9788636415986047 |
| campaign/n_designs | 80.0 |

## Cost
- trainable_parameters: 341480
- train_seconds: 145.813
- device: mps

## Trust
Decision: **REVIEW** · score 0.67 · coverage 100%

- worst of the 80 stored held-out designs: 0.2333 against the family's tolerance 0.1: falhou
- score 0.67 abaixo do mínimo de 0.80

Published despite REVIEW: experimental tier: shipped as a reproducible base (weights, card, held-out sample, fine-tune hook) with the family's own verdict REVIEW and the measured held-out error on the card; not a verified model and not to be used as one without independent review

## Training data

- family: pp_cavity_ghia
- dataset: lpm_cavity_ghia_heldout
- campaign: /Users/yanbarros/lpm-campaign
- split: {'policy': 'random by geometry, fixed by the seed: a held-out body is never a training body', 'seed': 0, 'holdout_fraction': 0.25, 'n_train_designs': 240, 'n_holdout_designs': 80, 'among_refined': [], 'n_train_geometries': 120, 'n_holdout_geometries': 40, 'locked_fraction': 0.0, 'n_locked_designs': 0, 'locked_policy': 'no locked split: the whole held-out is a validation set, and is read by the refinement round'}
- full_dataset: {'schema': 'pinneapple.lpm.dataset/1', 'seed': 0, 'n_designs': 320, 'n_geometries': 160, 'conditions_per_geometry': 2}
- sample: {'n_designs': 80, 'n_points': 10240, 'n_parameters': 2, 'n_neighbourhood_features': 15, 'dtypes': {'params': 'float64[2]', 'conditioning': 'float32[1]', 'points': 'float32[2]', 'normals': 'float32[2]', 'target': 'float32[2]', 'local': 'float32[15]', 'offsets': 'int64'}}

License: apache-2.0

## Citation
```
Ghia, Ghia & Shin (1982), J. Comput. Phys. 48(3) 387-411, tabelas I e II (perfis u e v nas linhas centrais, Re 100 a 10000); OpenFOAM v2606, simpleFoam laminar, malha uniforme de 64 células por altura, resíduo 1e-6
```

<a id="lpm-fin"></a>

### lpm_fin

`pp.zoo.load("lpm_fin")` · `pp.zoo.info("lpm_fin")` · `pp.zoo.evaluate("lpm_fin")`


![Design 0 of the held-out sample the release ships: the family's reference field (left) and the model's answer (right) on the same surface points, relative L2 0.126 on this design and 0.222 grouped over all 150 designs.](figures/zoo/lpm_fin.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("lpm_fin")           # weights checked against the manifest's SHA-256
out = model.predict({
    "n_fins": 14,
    "fin_thickness_m": 0.00140468,
    "fin_pitch_m": 0.00520487,
    "fin_height_m": 0.0105785,
    "base_depth_m": 0.0706635,
    "base_thickness_m": 0.00938929,
    "power_w": 59.7122,
    "t_ambient_c": 31.3087,
    "air_velocity_m_s": 3.79223,
})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("lpm_fin").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("lpm_fin", "my_designs.npz", epochs=200, lr=2e-4, freeze_geometry=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_lpm_fin")     # reload with pp.zoo.load_dir("my_lpm_fin")

# my_designs.npz has the layout the shipped held-out sample uses:
#   pp.datasets.load("lpm_fin_heldout", split="heldout")
# freeze_geometry=True trains the readout on bodies the model already knows; False lets the geometry
# encoder move too, which is what a genuinely new body needs.
```

# lpm_fin

Extruded-fin heat sink: fin temperature over the design space. A Large Physics Model over the design space: the geometry and the operating point in, the field on the body's surface out (t_fin_c on 91 to 91 points per design). Domain: thermal / electronics cooling.

**Task:** Extruded-fin heat sink: fin temperature over the design space

## Inputs

| Name | Unit | Description |
|---|---|---|
| `n_fins` | - | design parameter of the family (bounds in validity_range) |
| `fin_thickness_m` | - | design parameter of the family (bounds in validity_range) |
| `fin_pitch_m` | - | design parameter of the family (bounds in validity_range) |
| `fin_height_m` | - | design parameter of the family (bounds in validity_range) |
| `base_depth_m` | - | design parameter of the family (bounds in validity_range) |
| `base_thickness_m` | - | design parameter of the family (bounds in validity_range) |
| `power_w` | - | design parameter of the family (bounds in validity_range) |
| `t_ambient_c` | - | design parameter of the family (bounds in validity_range) |
| `air_velocity_m_s` | - | design parameter of the family (bounds in validity_range) |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `t_fin_c` | degC | the family's reference field on the body's surface points |

## Validity range

- `n_fins`: [6.0, 18.0]
- `fin_thickness_m`: [0.001, 0.0025]
- `fin_pitch_m`: [0.005, 0.01]
- `fin_height_m`: [0.01, 0.045]
- `base_depth_m`: [0.03, 0.08]
- `base_thickness_m`: [0.003, 0.01]
- `power_w`: [5.0, 80.0]
- `t_ambient_c`: [15.0, 45.0]
- `air_velocity_m_s`: [0.0, 4.0]
- `regime`: inside the family's declared geometry and operating bounds

## Known limitations

- gate accuracy: failed -- relative L2 against the reference on the held-out points
- the reference itself: analytic — 1-D fin theory on the fin-array resistance network, with the assumptions it lists
- agreement with a solver or with measured data for any geometry of this family
- whether the ensemble spread is calibrated: it is the spread between bootstrap heads
- behaviour outside the declared geometry and operating bounds of the family
- the gate accuracy: failed
- the gate conservation: not run
- the gate boundary: not run
- the gate residual: not run
- the metrics shipped with this release are recomputed on a 150-design sample of the held-out set; the campaign's full-set number is under campaign/held_out_relative_l2 (300 designs)

## Architecture
- `LargePhysicsModel` — `{"dim": 2, "n_fields": 1, "n_params": 3, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 128, "code": 32, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2}`

## Physics
- q=\frac{T_{\mathrm{fin}}-T_\infty}{R_{\mathrm{tot}}},\quad R=\frac{1}{hA\eta},\quad \eta=\frac{\tanh mL}{mL},\quad m=\sqrt{\frac{hP}{kA}}

## Validation
Reference: 1-D fin theory on the fin-array resistance network -- Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, ch. 3 (fins); Elenbaas (1942) and Teertstra et al. (1999) for the convective coefficient; pinneapple_physics.closed_form.plate_fin_heatsink and .fin_array_conduction. Assumptions: steady state, 1-D conduction along each fin with an adiabatic-tip corrected length; radiation neglected (the module says the part runs cooler than predicted in still air); forced flow assumed ducted: all air passes between the fins; air properties from the module's own correlations, one iteration to convergence

| Metric | Value |
|---|---|
| heldout/relative_l2 | 0.22227473745785212 |
| heldout/relative_l2_p90 | 0.2779828714742776 |
| heldout/absolute_error_p90 | 63.78204822540282 |
| heldout/constant_field_baseline_relative_l2 | 0.5590628489080193 |
| heldout/n_designs | 150.0 |
| campaign/held_out_relative_l2 | 0.20368574555208416 |
| campaign/held_out_relative_l2_p90 | 0.26063551332642326 |
| campaign/constant_field_baseline_relative_l2 | 0.584755510924078 |
| campaign/n_designs | 300.0 |

## Cost
- trainable_parameters: 341220
- train_seconds: 971.2
- device: mps

## Trust
Decision: **REJECT** · score 0.33 · coverage 100%

- held-out heldout/relative_l2 within the zoo acceptance limit: falhou (crítica)
- worst of the 150 stored held-out designs: 0.7029 against the family's tolerance 0.05: falhou
- score 0.33 abaixo do mínimo de 0.80

Published despite REJECT: experimental tier: shipped as a reproducible base (weights, card, held-out sample, fine-tune hook) with the family's own verdict REJECT and the measured held-out error on the card; not a verified model and not to be used as one without independent review

## Training data

- family: pp_fin
- dataset: lpm_fin_heldout
- campaign: /Users/yanbarros/lpm-campaign
- split: {'policy': 'random by geometry, fixed by the seed: a held-out body is never a training body', 'seed': 0, 'holdout_fraction': 0.25, 'n_train_designs': 900, 'n_holdout_designs': 300, 'among_refined': [], 'n_train_geometries': 300, 'n_holdout_geometries': 100, 'locked_fraction': 0.0, 'n_locked_designs': 0, 'locked_policy': 'no locked split: the whole held-out is a validation set, and is read by the refinement round'}
- full_dataset: {'schema': 'pinneapple.lpm.dataset/1', 'seed': 0, 'n_designs': 1200, 'n_geometries': 400, 'conditions_per_geometry': 3}
- sample: {'n_designs': 150, 'n_points': 13754, 'n_parameters': 9, 'n_neighbourhood_features': 15, 'dtypes': {'params': 'float64[9]', 'conditioning': 'float32[3]', 'points': 'float32[2]', 'normals': 'float32[2]', 'target': 'float32[1]', 'local': 'float32[15]', 'offsets': 'int64'}}

License: apache-2.0

## Citation
```
Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, ch. 3 (fins); Elenbaas (1942) and Teertstra et al. (1999) for the convective coefficient; pinneapple_physics.closed_form.plate_fin_heatsink and .fin_array_conduction
```

<a id="lpm-nozzle"></a>

### lpm_nozzle

`pp.zoo.load("lpm_nozzle")` · `pp.zoo.info("lpm_nozzle")` · `pp.zoo.evaluate("lpm_nozzle")`


![Design 0 of the held-out sample the release ships: the family's reference field (left) and the model's answer (right) on the same surface points, relative L2 0.056 on this design and 0.043 grouped over all 150 designs. Both axes are the family's length units; the short axis is stretched.](figures/zoo/lpm_nozzle.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("lpm_nozzle")           # weights checked against the manifest's SHA-256
out = model.predict({
    "area_ratio_exit": 16.6501,
    "chamber_ratio": 5.06297,
    "throat_radius_m": 0.0224584,
    "half_angle_deg": 8.36361,
    "gamma": 1.27199,
    "r_gas_j_kg_k": 386.913,
})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("lpm_nozzle").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("lpm_nozzle", "my_designs.npz", epochs=200, lr=2e-4, freeze_geometry=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_lpm_nozzle")     # reload with pp.zoo.load_dir("my_lpm_nozzle")

# my_designs.npz has the layout the shipped held-out sample uses:
#   pp.datasets.load("lpm_nozzle_heldout", split="heldout")
# freeze_geometry=True trains the readout on bodies the model already knows; False lets the geometry
# encoder move too, which is what a genuinely new body needs.
```

# lpm_nozzle

Converging-diverging nozzle: wall Mach and pressure across the design space. A Large Physics Model over the design space: the geometry and the operating point in, the field on the body's surface out (mach, pressure_over_chamber on 202 to 202 points per design). Domain: propulsion / rocket and gas-turbine nozzles.

**Task:** Converging-diverging nozzle: wall Mach and pressure across the design space

## Inputs

| Name | Unit | Description |
|---|---|---|
| `area_ratio_exit` | - | design parameter of the family (bounds in validity_range) |
| `chamber_ratio` | - | design parameter of the family (bounds in validity_range) |
| `throat_radius_m` | - | design parameter of the family (bounds in validity_range) |
| `half_angle_deg` | - | design parameter of the family (bounds in validity_range) |
| `gamma` | - | design parameter of the family (bounds in validity_range) |
| `r_gas_j_kg_k` | - | design parameter of the family (bounds in validity_range) |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `mach` | - | the family's reference field on the body's surface points |
| `pressure_over_chamber` | - | the family's reference field on the body's surface points |

## Validity range

- `area_ratio_exit`: [2.0, 25.0]
- `chamber_ratio`: [2.5, 12.0]
- `throat_radius_m`: [0.02, 0.08]
- `half_angle_deg`: [8.0, 30.0]
- `gamma`: [1.15, 1.3]
- `r_gas_j_kg_k`: [250.0, 400.0]
- `regime`: inside the family's declared geometry and operating bounds

## Known limitations

- gate accuracy: failed -- relative L2 against the reference on the held-out points
- the reference itself: analytic — quasi-1-D isentropic flow of a calorically perfect gas, with the assumptions it lists
- agreement with a solver or with measured data for any geometry of this family
- whether the ensemble spread is calibrated: it is the spread between bootstrap heads
- behaviour outside the declared geometry and operating bounds of the family
- the gate accuracy: failed
- the gate conservation: not run
- the gate boundary: not run
- the gate residual: not run
- the metrics shipped with this release are recomputed on a 150-design sample of the held-out set; the campaign's full-set number is under campaign/held_out_relative_l2 (400 designs)

## Architecture
- `LargePhysicsModel` — `{"dim": 2, "n_fields": 2, "n_params": 2, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 128, "code": 32, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2}`

## Physics
- \frac{p}{p_0}=\left(1+\frac{\gamma-1}{2}M^2\right)^{-\frac{\gamma}{\gamma-1}}

## Validation
Reference: quasi-1-D isentropic flow of a calorically perfect gas -- Sutton & Biblarz, Rocket Propulsion Elements, 9th ed. (2017), ch. 3; NACA Report 1135 (1953), eqs. 43-45 and 80; pinneapple_physics.closed_form.rocket_nozzle and .compressible. Assumptions: one-dimensional section averages, isentropic: no shocks, friction, heat loss or separation; constant gamma, calorically perfect gas; flow attached and expanded to the exit area ratio; the field is p/p_chamber; the physical pressure is that times the chamber pressure

| Metric | Value |
|---|---|
| heldout/relative_l2 | 0.04312645949301628 |
| heldout/relative_l2_p90 | 0.06203617622711732 |
| heldout/absolute_error_p90 | 0.15784272551536555 |
| heldout/constant_field_baseline_relative_l2 | 0.6645460212441746 |
| heldout/n_designs | 150.0 |
| campaign/held_out_relative_l2 | 0.04153165490475794 |
| campaign/held_out_relative_l2_p90 | 0.06197898012868805 |
| campaign/constant_field_baseline_relative_l2 | 0.6655408922752942 |
| campaign/n_designs | 400.0 |

## Cost
- trainable_parameters: 341608
- train_seconds: 1661.392
- device: mps

## Trust
Decision: **REJECT** · score 0.33 · coverage 100%

- held-out heldout/relative_l2 within the zoo acceptance limit: falhou (crítica)
- worst of the 150 stored held-out designs: 0.1485 against the family's tolerance 0.02: falhou
- score 0.33 abaixo do mínimo de 0.80

Published despite REJECT: experimental tier: shipped as a reproducible base (weights, card, held-out sample, fine-tune hook) with the family's own verdict REJECT and the measured held-out error on the card; not a verified model and not to be used as one without independent review

## Training data

- family: pp_nozzle
- dataset: lpm_nozzle_heldout
- campaign: /Users/yanbarros/lpm-campaign
- split: {'policy': 'random by geometry, fixed by the seed: a held-out body is never a training body', 'seed': 0, 'holdout_fraction': 0.25, 'n_train_designs': 1200, 'n_holdout_designs': 400, 'among_refined': [], 'n_train_geometries': 300, 'n_holdout_geometries': 100, 'locked_fraction': 0.0, 'n_locked_designs': 0, 'locked_policy': 'no locked split: the whole held-out is a validation set, and is read by the refinement round'}
- full_dataset: {'schema': 'pinneapple.lpm.dataset/1', 'seed': 0, 'n_designs': 1600, 'n_geometries': 400, 'conditions_per_geometry': 4}
- sample: {'n_designs': 150, 'n_points': 30300, 'n_parameters': 6, 'n_neighbourhood_features': 15, 'dtypes': {'params': 'float64[6]', 'conditioning': 'float32[2]', 'points': 'float32[2]', 'normals': 'float32[2]', 'target': 'float32[2]', 'local': 'float32[15]', 'offsets': 'int64'}}

License: apache-2.0

## Citation
```
Sutton & Biblarz, Rocket Propulsion Elements, 9th ed. (2017), ch. 3; NACA Report 1135 (1953), eqs. 43-45 and 80; pinneapple_physics.closed_form.rocket_nozzle and .compressible
```

<a id="lpm-reservoir-opm"></a>

### lpm_reservoir_opm

`pp.zoo.load("lpm_reservoir_opm")` · `pp.zoo.info("lpm_reservoir_opm")` · `pp.zoo.evaluate("lpm_reservoir_opm")`


![Design 0 of the held-out sample the release ships: the family's reference field (left) and the model's answer (right) on the same surface points, relative L2 0.050 on this design and 0.157 grouped over all 98 designs. Both axes are the family's length units; the short axis is stretched.](figures/zoo/lpm_reservoir_opm.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("lpm_reservoir_opm")
pp.zoo.info("lpm_reservoir_opm").to_markdown()          # what it predicts, its range, its metrics

# No prediction call is printed here:
# this design cannot be rebuilt from its parameters alone (pp_reservoir_opm: the design is outside
# the reference's range (cenário -1 fora do dataset (ele guarda 11))); the reference field's own
# mean is quoted instead, and pp.zoo.evaluate still recomputes the metrics on the stored sample
```

**Fine-tune it**

```python
res = pp.zoo.finetune("lpm_reservoir_opm", "my_designs.npz", epochs=200, lr=2e-4, freeze_geometry=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_lpm_reservoir_opm")     # reload with pp.zoo.load_dir("my_lpm_reservoir_opm")

# my_designs.npz has the layout the shipped held-out sample uses:
#   pp.datasets.load("lpm_reservoir_opm_heldout", split="heldout")
# freeze_geometry=True trains the readout on bodies the model already knows; False lets the geometry
# encoder move too, which is what a genuinely new body needs.
```

# lpm_reservoir_opm

SPE10 Model 1 no OPM Flow: pressão e saturações ao longo de cinco anos de injeção. A Large Physics Model over the design space: the geometry and the operating point in, the field on the body's surface out (pressure_mpa, water_saturation, gas_saturation on 400 to 400 points per design). Domain: reservatórios / simulação de fluxo black-oil, OPM Flow.

**Task:** SPE10 Model 1 no OPM Flow: pressão e saturações ao longo de cinco anos de injeção

## Inputs

| Name | Unit | Description |
|---|---|---|
| `injection_rate_mscf_d` | - | design parameter of the family (bounds in validity_range) |
| `producer_bhp_psia` | - | design parameter of the family (bounds in validity_range) |
| `years` | - | design parameter of the family (bounds in validity_range) |
| `perm_sigma` | - | design parameter of the family (bounds in validity_range) |
| `perm_correlation` | - | design parameter of the family (bounds in validity_range) |
| `perm_global_scale` | - | design parameter of the family (bounds in validity_range) |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_mpa` | MPa | the family's reference field on the body's surface points |
| `water_saturation` | - | the family's reference field on the body's surface points |
| `gas_saturation` | - | the family's reference field on the body's surface points |

## Validity range

- `injection_rate_mscf_d`: [26.0, 7589.0]
- `producer_bhp_psia`: [59.0, 89.5]
- `years`: [0.0, 5.37]
- `perm_sigma`: [0.046, 0.797]
- `perm_correlation`: [1.07, 2.16]
- `perm_global_scale`: [0.71, 1.29]
- `regime`: inside the family's declared geometry and operating bounds

## Known limitations

- gate conservation: failed -- previsão 98.6737 contra alvo 165.806
- the reference itself: solver — SPE10 Model 1 black-oil, OPM Flow, eleven injection scenarios, with the assumptions it lists
- agreement with a solver or with measured data for any geometry of this family
- whether the ensemble spread is calibrated: it is the spread between bootstrap heads
- behaviour outside the declared geometry and operating bounds of the family
- the gate conservation: failed
- the gate boundary: not run
- the gate residual: not run
- the metrics shipped with this release are recomputed on a 98-design sample of the held-out set; the campaign's full-set number is under campaign/held_out_relative_l2 (98 designs)

## Architecture
- `LargePhysicsModel` — `{"dim": 2, "n_fields": 3, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 128, "code": 32, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2}`

## Physics
- \frac{\partial}{\partial t}\left(\frac{\phi S_\alpha}{B_\alpha}\right)=\nabla\cdot\left(\frac{k\,k_{r\alpha}}{\mu_\alpha B_\alpha}\nabla p\right)+q_\alpha,\quad \alpha\in\left\{w,g\right\}

## Validation
Reference: SPE10 Model 1 black-oil, OPM Flow, eleven injection scenarios -- OPM Flow (flow 2026.04), Open Porous Media initiative; deck opm-data/spe10model1/SPE10_MODEL1_CP.DATA (sha-256 a321465eeab18830…), Christie & Blunt, SPE 10th Comparative Solution Project (2001); campanha PINNeAPPle-SimR, manifesto em outputs/campaign/campaign_manifest.json. Assumptions: black-oil, três fases, sem composição e sem histerese de permeabilidade relativa; a malha é fixa nos onze cenários (100 x 1 x 20 células, a mesma geometria nos onze): o que varia entre desenhos é a realização de permeabilidade, que entra no campo inteira e chega ao modelo como três escalares — dois cenários com os mesmos três têm campos diferentes, e essa diferença é o piso do erro desta família; as células são amostradas (uma em cinco), então o campo é uma leitura da fatia e não a fatia inteira: um erro localizado entre duas células amostradas não aparece; o primeiro passo de relatório fica fora: ele é o estado inicial do deck, medido idêntico nos onze cenários (0 Pa de diferença), e um erro relativo sobre um campo quase uniforme mede o numerador, não o modelo; o cenário reprovado no portão de QA (gas-002) não está no dataset, e os onze que estão convergiram sem aviso do solver

| Metric | Value |
|---|---|
| heldout/relative_l2 | 0.15677598930224 |
| heldout/relative_l2_p90 | 0.255344391916602 |
| heldout/absolute_error_p90 | 6.371462345123291 |
| heldout/constant_field_baseline_relative_l2 | 0.5337928293351419 |
| heldout/n_designs | 98.0 |
| campaign/held_out_relative_l2 | 0.15677601563014246 |
| campaign/held_out_relative_l2_p90 | 0.25519419220011896 |
| campaign/constant_field_baseline_relative_l2 | 0.5354548876515758 |
| campaign/n_designs | 98.0 |

## Cost
- trainable_parameters: 342636
- train_seconds: 811.515
- device: mps

## Trust
Decision: **REJECT** · score 0.33 · coverage 100%

- held-out heldout/relative_l2 within the zoo acceptance limit: falhou (crítica)
- worst of the 98 stored held-out designs: 0.4040 against the family's tolerance 0.1: falhou
- score 0.33 abaixo do mínimo de 0.80

Published despite REJECT: experimental tier: shipped as a reproducible base (weights, card, held-out sample, fine-tune hook) with the family's own verdict REJECT and the measured held-out error on the card; not a verified model and not to be used as one without independent review

## Training data

- family: pp_reservoir_opm
- dataset: lpm_reservoir_opm_heldout
- campaign: /Users/yanbarros/lpm-campaign
- split: {'policy': 'the published split of the dataset: a held-out body was held out before training', 'seed': 0, 'holdout_fraction': 0.25, 'n_train_designs': 441, 'n_holdout_designs': 98, 'among_refined': [], 'n_train_geometries': 9, 'n_holdout_geometries': 2, 'locked_fraction': 0.0, 'n_locked_designs': 0, 'locked_policy': 'no locked split: the whole held-out is a validation set, and is read by the refinement round'}
- full_dataset: {'schema': 'pinneapple.lpm.dataset/1', 'seed': 0, 'n_designs': 539, 'n_geometries': 11, 'conditions_per_geometry': 3}
- sample: {'n_designs': 98, 'n_points': 39200, 'n_parameters': 6, 'n_neighbourhood_features': 15, 'dtypes': {'params': 'float64[6]', 'conditioning': 'float32[6]', 'points': 'float32[2]', 'normals': 'float32[2]', 'target': 'float32[3]', 'local': 'float32[15]', 'offsets': 'int64'}}

License: apache-2.0

## Citation
```
OPM Flow (flow 2026.04), Open Porous Media initiative; deck opm-data/spe10model1/SPE10_MODEL1_CP.DATA (sha-256 a321465eeab18830…), Christie & Blunt, SPE 10th Comparative Solution Project (2001); campanha PINNeAPPle-SimR, manifesto em outputs/campaign/campaign_manifest.json
```

<a id="lpm-shift-wing"></a>

### lpm_shift_wing

`pp.zoo.load("lpm_shift_wing")` · `pp.zoo.info("lpm_shift_wing")` · `pp.zoo.evaluate("lpm_shift_wing")`


![The NASA CRM of design 0 of the held-out sample, drawn as the 2 048 surface points the corpus gives (a reconstructed skin from that many points would be an invented shape), coloured by cp: the family's reference (left) and the model (right). Relative L2 0.287 on this design, 0.347 grouped over all 14.](figures/zoo/lpm_shift_wing.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("lpm_shift_wing")
pp.zoo.info("lpm_shift_wing").to_markdown()          # what it predicts, its range, its metrics

# No prediction call is printed here:
# this design cannot be rebuilt from its parameters alone (pp_shift_wing: the design is outside
# the reference's range (caso -1 fora do dataset (ele guarda 81))); the reference field's own mean
# is quoted instead, and pp.zoo.evaluate still recomputes the metrics on the stored sample
```

**Fine-tune it**

```python
res = pp.zoo.finetune("lpm_shift_wing", "my_designs.npz", epochs=200, lr=2e-4, freeze_geometry=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_lpm_shift_wing")     # reload with pp.zoo.load_dir("my_lpm_shift_wing")

# my_designs.npz has the layout the shipped held-out sample uses:
#   pp.datasets.load("lpm_shift_wing_heldout", split="heldout")
# freeze_geometry=True trains the readout on bodies the model already knows; False lets the geometry
# encoder move too, which is what a genuinely new body needs.
```

# lpm_shift_wing

CRM da NASA no SHIFT-Wing: Cp de superfície em oitenta e dois variantes resolvidos fora daqui. A Large Physics Model over the design space: the geometry and the operating point in, the field on the body's surface out (cp on 2048 to 2048 points per design). Domain: aerodinâmica externa subsônica/transônica, dataset SHIFT-Wing (a commercial physics-AI platform).

**Task:** CRM da NASA no SHIFT-Wing: Cp de superfície em oitenta e dois variantes resolvidos fora daqui

## Inputs

| Name | Unit | Description |
|---|---|---|
| `alpha_deg` | - | design parameter of the family (bounds in validity_range) |
| `mach` | - | design parameter of the family (bounds in validity_range) |
| `reynolds_mac_million` | - | design parameter of the family (bounds in validity_range) |
| `ar` | - | design parameter of the family (bounds in validity_range) |
| `sweep_c4_deg` | - | design parameter of the family (bounds in validity_range) |
| `span_over_mac` | - | design parameter of the family (bounds in validity_range) |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `cp` | - | the family's reference field on the body's surface points |

## Validity range

- `alpha_deg`: [0.0177, 3.9902]
- `mach`: [0.5, 0.5]
- `reynolds_mac_million`: [25.9912, 35.8348]
- `ar`: [7.5065, 10.9933]
- `sweep_c4_deg`: [25.0548, 37.473]
- `span_over_mac`: [5.89284, 9.80992]
- `regime`: inside the family's declared geometry and operating bounds

## Known limitations

- gate accuracy: failed -- relative L2 against the reference on the held-out points
- the reference itself: solver — SHIFT-Wing (a commercial physics-AI platform): CRM da NASA, RANS, M = 0,5, with the assumptions it lists
- agreement with a solver or with measured data for any geometry of this family
- whether the ensemble spread is calibrated: it is the spread between bootstrap heads
- behaviour outside the declared geometry and operating bounds of the family
- the gate accuracy: failed
- the gate boundary: not run
- the gate residual: not run
- the metrics shipped with this release are recomputed on a 14-design sample of the held-out set; the campaign's full-set number is under campaign/held_out_relative_l2 (14 designs)

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 128, "code": 32, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2}`

## Physics
- \nabla\cdot\left(\rho\mathbf{u}\right)=0,\quad \nabla\cdot\left(\rho\mathbf{u}\otimes\mathbf{u}\right)=-\nabla p+\nabla\cdot\left[\left(\mu+\mu_t\right)\left(\nabla\mathbf{u}+\nabla\mathbf{u}^{T}-\frac{2}{3}\nabla\cdot\mathbf{u}\,\mathbf{I}\right)\right],\quad C_p=\frac{p-p_\infty}{\frac{1}{2}\rho_\infty U_\infty^{2}}

## Validation
Reference: SHIFT-Wing (a commercial physics-AI platform): CRM da NASA, RANS, M = 0,5 -- a commercial physics-AI platform, SHIFT-Wing: High-Fidelity Computational Fluid Dynamics Dataset for Transonic Wing External Aerodynamics, 2025 — https://huggingface.co/datasets/luminary-shift/Wing (amostra: 82 casos); geometria de base: NASA Common Research Model (CRM), high-speed CRM, https://commonresearchmodel.larc.nasa.gov/. Assumptions: os oitenta e dois casos são a amostra publicada do SHIFT-Wing, não o repositório completo: o número medido vale para estes corpos, e um modelo treinado neles não viu o resto do espaço de projeto; todos os casos são M = 0,5 e variam em ângulo de ataque (0,02 a 3,99 graus) e em seis parâmetros de asa e fuselagem; o Mach entra na condição como constante; o alvo é o Cp de superfície que o solver deles escreveu na malha adaptada final, amostrado uniformemente em área: a densidade da amostra é a do corpo, não a da malha adaptada, que é mais fina onde o escoamento interessa; a divisão treino/validação/held-out é nossa (um caso em cada seis, sistemático) porque a commercial physics-AI platform não publica uma para a amostra; ela é por geometria; a licença é cc-by-nc-4.0: o modelo ajustado aqui é evidência de que o pipeline funciona, e nunca um produto — ver pinneapple_neural.lpm_stages.shift

| Metric | Value |
|---|---|
| heldout/relative_l2 | 0.3474333944082873 |
| heldout/relative_l2_p90 | 0.4584903844642426 |
| heldout/absolute_error_p90 | 0.11121799647808076 |
| heldout/constant_field_baseline_relative_l2 | 0.9103302038442977 |
| heldout/n_designs | 14.0 |
| campaign/held_out_relative_l2 | 0.34743339256873906 |
| campaign/held_out_relative_l2_p90 | 0.344646606055152 |
| campaign/constant_field_baseline_relative_l2 | 0.9105652739756732 |
| campaign/n_designs | 14.0 |

## Cost
- trainable_parameters: 344676
- train_seconds: 4240.886
- device: cpu

## Trust
Decision: **REJECT** · score 0.33 · coverage 100%

- held-out heldout/relative_l2 within the zoo acceptance limit: falhou (crítica)
- worst of the 14 stored held-out designs: 0.5698 against the family's tolerance 0.15: falhou
- score 0.33 abaixo do mínimo de 0.80

Published despite REJECT: experimental tier: shipped as a reproducible base (weights, card, held-out sample, fine-tune hook) with the family's own verdict REJECT and the measured held-out error on the card; not a verified model and not to be used as one without independent review

## Training data

- family: pp_shift_wing
- dataset: lpm_shift_wing_heldout
- campaign: /Users/yanbarros/lpm-campaign
- split: {'policy': 'the published split of the dataset: a held-out body was held out before training', 'seed': 0, 'holdout_fraction': 0.25, 'n_train_designs': 67, 'n_holdout_designs': 14, 'among_refined': [], 'n_train_geometries': 67, 'n_holdout_geometries': 14, 'locked_fraction': 0.0, 'n_locked_designs': 0, 'locked_policy': 'no locked split: the whole held-out is a validation set, and is read by the refinement round'}
- full_dataset: {'schema': 'pinneapple.lpm.dataset/1', 'seed': 0, 'n_designs': 81, 'n_geometries': 81, 'conditions_per_geometry': 1}
- sample: {'n_designs': 14, 'n_points': 28672, 'n_parameters': 6, 'n_neighbourhood_features': 21, 'dtypes': {'params': 'float64[6]', 'conditioning': 'float32[6]', 'points': 'float32[3]', 'normals': 'float32[3]', 'target': 'float32[1]', 'local': 'float32[21]', 'offsets': 'int64'}}

License: apache-2.0

## Citation
```
a commercial physics-AI platform, SHIFT-Wing: High-Fidelity Computational Fluid Dynamics Dataset for Transonic Wing External Aerodynamics, 2025 — https://huggingface.co/datasets/luminary-shift/Wing (amostra: 82 casos); geometria de base: NASA Common Research Model (CRM), high-speed CRM, https://commonresearchmodel.larc.nasa.gov/
```

<a id="rover-contact-grc1-viper"></a>

### rover_contact_grc1_viper

`pp.zoo.load("rover_contact_grc1_viper")` · `pp.zoo.info("rover_contact_grc1_viper")` · `pp.zoo.evaluate("rover_contact_grc1_viper")`


![Drawbar pull and sinkage against slip, from the Wong–Reece model the wheel surrogate was fitted on; the held-out states in pink.](figures/zoo/rover_contact_grc1_viper.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("rover_contact_grc1_viper")           # weights checked against the manifest's SHA-256
out = model.predict({"slip": -0.00237311, "sinkage_m": 0.0121651})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("rover_contact_grc1_viper").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("rover_contact_grc1_viper", (X_new, y_new), epochs=200, lr=1e-4, replay=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_rover_contact_grc1_viper")     # reload with pp.zoo.load_dir("my_rover_contact_grc1_viper")

# X_new is (n, 2): slip, sinkage_m
# y_new is (n, 3): Fx_N, Fz_N, My_Nm
# replay=True mixes the model's original training split back in so the fine-tune cannot forget it.
```

# rover_contact_grc1_viper

Physics-informed surrogate (random-Fourier-feature residual tanh MLP, 4 blocks x 96) of the Wong-Reece rigid-wheel model for the NASA VIPER wheel (R 0.25 m, b 0.20 m, 24 grousers, parametric model from public figures) on GRC-1 lunar simulant, with slip-sinkage (sinkage exponent n = n0 + n1 s, Ding et al. 2010/2011; GRC-1 n1 = 0.8). Inputs slip and sinkage, outputs drawbar pull, normal load and driving torque. Trained with soft constraints dFz/dz >= 0, dFx/ds >= 0 (slip <= 0.3), Mohr-Coulomb traction limit and My >= R Fx. The exact physics configuration it was trained on is recorded in data_lineage.physics and config.json (checked by ZooContactSurrogate.check_physics).

**Task:** Wheel-soil contact forces of a rigid grousered wheel on lunar regolith simulant (terramechanics)

## Inputs

| Name | Unit | Description |
|---|---|---|
| `slip` | - | longitudinal slip ratio (negative = skid) |
| `sinkage_m` | m | static + slip sinkage of the wheel |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `Fx_N` | N | drawbar pull |
| `Fz_N` | N | normal load carried by the soil |
| `My_Nm` | N m | driving torque |

## Validity range

- `slip`: [-0.4, 0.9]
- `sinkage_m`: [0.002, 0.06]
- `soil`: GRC-1 (pinneapple terramechanics soil database)
- `wheel`: VIPER wheel, R 0.25 m, b 0.20 m, 24 grousers
- `slip_angle_deg`: 0.0
- `physics`: Wong-Reece with slip-sinkage n = n0 + n1 s on driving slip (GRC-1: n0 0.8, n1 0.8); steady state, so the slip that sets the exponent equals the slip

## Known limitations

- Only as good as the Wong-Reece model: against published single-wheel tests the model's drawbar pull RMSE is 4-14 N (digitised data), larger than the surrogate's own error.
- One soil and one wheel; zero slip angle (no lateral force); steady state.
- Slip-sinkage makes the forces kink at zero slip (the exponent grows only with driving slip); the network smooths the kink over a small slip interval.

## Architecture
- `contact_net` — `{"hidden": 96, "depth": 4, "n_fourier": 16, "scale": 2.0, "seed": 0}`

## Physics
- Wong-Reece rigid wheel on deformable soil (Bekker pressure-sinkage, Janosi-Hanamoto shear)

## Validation
Reference: 2000 held-out Latin-hypercube states (seed 1000, disjoint from training) of the Wong-Reece model evaluated by adaptive quadrature (analytic reference). The Wong-Reece implementation is compared with published single-wheel tests (Ding et al. 2011; Wang & Han 2016; dataset single_wheel_tests).

| Metric | Value |
|---|---|
| test/Fx_rmse_N | 0.22012320923636258 |
| test/Fx_max_abs_N | 1.6962837221363714 |
| test/Fx_r2 | 0.9999991370180031 |
| test/Fz_rmse_N | 0.46965493069413194 |
| test/Fz_max_abs_N | 5.374369781392943 |
| test/Fz_r2 | 0.9999981720332396 |
| test/My_rmse_Nm | 0.07066064857911242 |
| test/My_max_abs_Nm | 0.6174497678684645 |
| test/My_r2 | 0.9999985029384229 |
| test/n | 2000.0 |

## Trust
Decision: **APPROVED** · score 1.00 · coverage 100%


## Training data

- dataset: rover_contact_grc1_viper
- source: pinneapple_simulation.terramechanics.WongReeceModel(get_soil('GRC-1'), pinneapple_simulation.vehicle.viper().wheel)
- physics: {'model': 'Wong-Reece', 'soil': {'name': 'GRC-1', 'c': 250.0, 'phi_deg': 38.0, 'K': 0.018, 'Ky': 0.018, 'k_c': 700.0, 'k_phi': 505000.0, 'n0': 0.8, 'n1': 0.8, 'rho': 1620.0, 'a0': 0.4, 'a1': 0.15, 'c3': 0.3333333333333333, 'k_u0': 200000000.0, 'A_u': 0.0}, 'wheel': {'radius': 0.25, 'width': 0.2, 'grouser_count': 24, 'grouser_height': 0.025, 'shear_radius_factor': 1.0}, 'g': 1.62, 'bulldozing': 'lateral', 'slip_sinkage': 'drive', 'R_m': 0.25, 'b_m': 0.2, 'c_Pa': 250.0, 'phi_deg': 38.0}

License: apache-2.0

## Citation
```
PINNeAPPle contributors (2026). Wheel-soil contact PINN surrogate (Wong-Reece, GRC-1, VIPER wheel). PINNeAPPle model zoo, https://github.com/PINNeAPPle-Labs/PINNeAPPle
```

<a id="windfarm-fno"></a>

### windfarm_fno

`pp.zoo.load("windfarm_fno")` · `pp.zoo.info("windfarm_fno")` · `pp.zoo.evaluate("windfarm_fno")`


![The model's own steady velocity plane (50 × 50) for two turbines in a row at an 8 m/s inlet, with the turbine positions marked. It is the model's output, not a reference field: the archive the study scored it against is external and is not shipped.](figures/zoo/windfarm_fno.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("windfarm_fno")           # weights checked against the manifest's SHA-256
out = model.predict_layout(turbines=[[100.0, 200.0], [300.0, 200.0]], inlet_m_s=8)

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("windfarm_fno").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("windfarm_fno", (X_new, y_new), epochs=200, lr=1e-4, replay=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_windfarm_fno")     # reload with pp.zoo.load_dir("my_windfarm_fno")

# X_new is (n, 2): turbines, inlet_m_s
# y_new is (n, 2): u_m_s, v_m_s
# replay=True mixes the model's original training split back in so the fine-tune cannot forget it.
```

# windfarm_fno

A compact FNO2d (width 16, 8x8 modes, three blocks) maps turbine occupancy and the supplied upstream speed to a 50x50 steady velocity plane: u/Uin - 1 and v/Uin on the coarse grid. Call predict_layout(turbines, inlet_m_s) with the rotor pixel coordinates of the 400x400 crop.

**Task:** Wind farm: steady velocity plane from the turbine layout and the upstream speed

## Inputs

| Name | Unit | Description |
|---|---|---|
| `turbines` | pixel | rotor pixel coordinates (n, 2) on the 400x400 crop |
| `inlet_m_s` | m/s | supplied upstream speed |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `u_m_s` | m/s | streamwise velocity on the 50x50 grid |
| `v_m_s` | m/s | crosswind velocity on the 50x50 grid |

## Validity range

- `grid`: 50
- `turbine_pixels`: [0, 399]
- `regime`: the layouts of the published PI-DeepWFLO archive; steady 2-D

## Known limitations

- Not the authors' PI-DeepWFLO architecture and not a CFD replacement: a coarse-resolution field baseline.
- The reference fields are the Zenodo archive 10.5281/zenodo.15809637, not shipped here: the card's metrics are the study's measured values.
- Downstream power is a proxy: the study reports Spearman 0.903 on 16 held-out layouts and only 1 of 3 top layouts matched, which is not an AEP claim.

## Architecture
- `FNO2d` — `{"in_channels": 2, "out_channels": 2, "width": 16, "modes1": 8, "modes2": 8, "layers": 3, "use_grid": true, "padding": 5}`

## Physics

## Validation
Reference: The public PI-DeepWFLO CFD archive (doi:10.5281/zenodo.15809637), 16 held-out layouts.

| Metric | Value |
|---|---|
| published/u_rmse_m_s | 0.30811527862550786 |
| published/v_rmse_m_s | 0.20170394394100327 |
| published/u_r2 | 0.9882302682486118 |
| published/wake_u_rmse_m_s | 0.6825308951329478 |
| published/wake_cells_fraction | 0.100675 |

## Cost
- train_seconds: 12.42213500899993
- inference_seconds: 0.029114413000115746

## Trust
Decision: **REVIEW** · score — · coverage 0%

- card metrics reproduced on the stored reference (max relative difference): não executada — the reference cases are external to this repository (see the card's data_lineage)
- the reference fields are the Zenodo archive 10.5281/zenodo.15809637, not bundled; the card's metrics are the study's measured values: não executada — reference archive not bundled
- cobertura 0% abaixo do mínimo de 60%

Published despite REVIEW: experimental tier: REVIEW; measured against a Zenodo archive that is not bundled: the zoo reports the study's numbers and records that it did not recompute them

## Training data

- family: pi_deepwflo
- reference_source: doi:10.5281/zenodo.15809637
- artifact: benchmarks/industrial/pi_deepwflo/models/pinneapple-fno-seed42.npz
- case_ids: {'train': [0, 2, 3, 4, 5, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 34, 36, 37, 38, 40, 41, 42, 43, 44, 45, 47, 48, 50, 51, 54, 56, 57, 58, 60, 61, 63, 64, 65, 66, 67, 69, 70, 71, 72, 76, 77, 80, 81, 82, 83, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 99, 100, 101, 102, 103, 105, 106, 108, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 127], 'validation': [1, 6, 8, 49, 53, 68, 74, 75, 79, 96, 104, 107, 109, 110, 125, 126], 'test': [10, 30, 32, 33, 35, 39, 46, 52, 55, 59, 62, 73, 78, 84, 97, 98]}

License: apache-2.0

## Citation
```
PI-DeepWFLO public archive doi:10.5281/zenodo.15809637
```

<a id="zhu-solidification-1d"></a>

### zhu_solidification_1d

`pp.zoo.load("zhu_solidification_1d")` · `pp.zoo.info("zhu_solidification_1d")` · `pp.zoo.evaluate("zhu_solidification_1d")`


![The modelled temperature against the study's own root-found similarity solution, and the residual (RMSE 0.0032 K).](figures/zoo/zhu_solidification_1d.png)

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("zhu_solidification_1d")           # weights checked against the manifest's SHA-256
out = model.predict({"eta": -8})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("zhu_solidification_1d").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
res = pp.zoo.finetune("zhu_solidification_1d", (X_new, y_new), epochs=200, lr=1e-4, replay=True)
print(res.summary())          # the held-out error before and after; a regression is refused
res.save("my_zhu_solidification_1d")     # reload with pp.zoo.load_dir("my_zhu_solidification_1d")

# X_new is (n, 1): eta
# y_new is (n, 2): temperature_k, temperature_std_k
# replay=True mixes the model's original training split back in so the fine-tune cannot forget it.
```

# zhu_solidification_1d

A data-free similarity PINN of one-dimensional solidification: three ModifiedMLP networks (width 18, three layers, six Fourier features) with an endpoint-constrained construction impose the two bath temperatures and two scalars represent the contact temperature and the moving front. Three seeds are shipped; the spread across them is returned as an uncertainty.

**Task:** 1-D sharp-interface solidification: temperature against the similarity coordinate

## Inputs

| Name | Unit | Description |
|---|---|---|
| `eta` | - | similarity coordinate eta = x/(0.01 sqrt(t)) for SI x, t |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K | temperature of the similarity field |
| `temperature_std_k` | K | spread across the three seeds |

## Validity range

- `eta`: [-8.0, 8.0]
- `regime`: the similarity regime of the paper's §4.1 (graphite / solid Al / liquid Al), not the 3-D AM-Bench 2018-02 experiment

## Known limitations

- This is the paper's 1-D similarity case, not its unconstrained space-time network and not the 3-D AMB2018-02 benchmark.
- The interface is reported through the two scalars the construction carries; no temperature or front labels were used in training.
- The card's metrics are recomputed by the zoo on the bundled reference; the study's own numbers were temperature RMSE 0.0063 K and a front coefficient of 0.007095375 m/sqrt(s).

## Architecture
- `ModifiedMLP (3 members, endpoint-constrained, similarity construction)` — `{"width": 18, "layers": 3, "fourier": 6, "seeds": [42, 43, 44]}`

## Physics
- d(theta)/d(eta) integrated per region with erf/erfc
- Stefan balance at the interface: rho L * SCALE^2 / (2 DT) * front = flux jump

## Validation
Reference: The sharp-interface similarity solution by scalar root finding (benchmarks/industrial/zhu_am_bench_2018/solidification_1d.py::reference), an independent solution of the same Stefan problem, cross-checked against the paper's printed coefficients.

| Metric | Value |
|---|---|
| heldout/rmse_k | 0.003234153461217846 |
| heldout/max_abs_error_k | 0.012211852897735298 |
| heldout/front_relative_error | 0.0 |
| heldout/n | 1501.0 |

## Cost
- train_seconds: 15.804601976333212
- trainable_parameters: 3533

## Trust
Decision: **APPROVED** · score 1.00 · coverage 100%


## Training data

- dataset: zhu_solidification_1d_reference
- family: zhu_am_bench_2018
- reference_source: doi:10.1007/s00466-020-01952-9
- artifact: benchmarks/industrial/zhu_am_bench_2018/models/pinneapple-zhu-1d-seeds.npz

License: apache-2.0

## Citation
```
Zhu et al., Comput Mech (2020) doi:10.1007/s00466-020-01952-9, §4.1
```

---

## The datasets

Each section is the dataset's own card over the command that loads it.

<a id="airfoil-rans-cst-re4e6"></a>

### airfoil_rans_cst_re4e6

`pp.datasets.load("airfoil_rans_cst_re4e6")` · `pp.datasets.info("airfoil_rans_cst_re4e6")`


![The campaign's own OpenFOAM runs: lift and drag against the angle of attack, the 340 training runs in grey behind the 60 runs on the 15 held-out shapes in pink.](figures/zoo/airfoil_rans_cst_re4e6.png)

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("airfoil_rans_cst_re4e6")            # {split: DatasetSplit}
train = every["train"]                    # 340 rows, 15 columns
train["Cd"].shape, train["Cl"].shape

# splits: train (340), test (60), naca_reference (36), xfoil_naca2412 (9), grid_study (3)
pp.datasets.info("airfoil_rans_cst_re4e6").to_markdown()      # schema, provenance, verification
```

# Airfoil RANS campaign, CST shapes, Re 4e6 (OpenFOAM, k-omega SST)

436 steady 2-D RANS runs (OpenFOAM v1912 simpleFoam, k-omega SST, y+ < 1, O-grid 228 x 88 = 20k cells, far field 200 chords): 100 Latin-hypercube CST airfoils x 4 angles and NACA 0012/2412/4412/4415 x 9 angles, plus the grid study and XFOIL polars used to verify the solver.

`airfoil_rans_cst_re4e6` v1.0.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/airfoil-rans-cst-re4e6` @ v1.0.0.post1 · 1 file(s), 0.0 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 340 | Latin-hypercube runs whose shape is not held out (as recorded: final-iteration Cl/Cd; Cm not recorded in the campaign table -> NaN). Includes unsteady runs; filter on 'status'. |
| `test` | 60 | 60 runs on the 15 held-out shapes (s003 s007 s008 s015 s016 s021 s026 s031 s042 s047 s054 s060 s069 s072 s079); training-ready values (unsteady runs averaged over the last 5 snapshots). |
| `naca_reference` | 36 | 36 NACA 0012/2412/4412/4415 runs (alpha -2..14), never used in training. |
| `xfoil_naca2412` | 9 | XFOIL 6.99 polar of the CST fit of NACA 2412, Re 4e6, tripped at 1 % chord (independent solver). |
| `grid_study` | 3 | NACA 2412, alpha 4 deg on 3 grids (solver verification). |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `Cd` | - | float64 | drag coefficient |
| `Cl` | - | float64 | lift coefficient |
| `Cm` | - | float64 | moment coefficient, c/4 |
| `M0` | - | float64 | CST camber weight, front |
| `M1` | - | float64 | CST camber weight, mid chord |
| `M2` | - | float64 | CST camber weight, aft |
| `T0` | - | float64 | CST thickness weight, leading edge |
| `T1` | - | float64 | CST thickness weight, mid chord |
| `T2` | - | float64 | CST thickness weight, aft |
| `alpha_deg` | deg | float64 | angle of attack |
| `cells` | - | int64 | grid cells (grid_study) |
| `grid` | - | <U6 | grid name (grid_study) |
| `run_id` | - | <U7 | run identifier |
| `shape_id` | - | <U4 | shape identifier |
| `status` | - | <U10 | converged | steady-ish | unsteady |

## Provenance

examples/handoff_cases/airfoil_ld/results (campaign_runs.csv, baseline/grid_study.csv, reference/xfoil_summary.json) and apps/aero_optimizer/model/surrogate.metrics.json

## Verification

Grid study on NACA 2412 at alpha 4 deg: coarse/medium/fine 6840/20064/45144 cells, Cl 0.6614/0.6625/0.6624, Cd 0.01112/0.010143/0.009908, Richardson Cd 0.00976, GCI(Cd) 1.9 % with observed order 2.4. XFOIL 6.99 tripped: Cl -2.3 %, Cd +4.5 %. Lift slope 0.110/deg (thin-airfoil 0.110/deg), zero-lift angle -2.00 deg (XFOIL -2.04, thin airfoil -2.08). NACA 0012 at Re 6e6 vs NASA TMR SST: Cd 0.00812 vs 0.0081. Re-runs of 3 cases reproduce Cl/Cd to 2e-5.

## Physics audit (WARN)

Generated by `pp.datasets.audit` (`pinneapple_data.audit`).

| Check | Status | Result |
|---|---|---|
| finite | warn | missing values (NaN) in train/Cm (340, documented) |
| physics | not-applicable | no PDE stated for this dataset |
| constraint: Cd > 0 | pass | 0 of 448 rows violate it |
| diversity.duplicates | pass | train: 0 exact, 0 near copies of 340; test: 0 exact, 0 near copies of 60 |
| diversity.effective | pass | effective sample count 6.47 of 340 (no generator stated: only a collapse to one pattern is flagged) |
| leakage | pass | 0 of 60 test samples are (near) copies of train samples (closest: 1.03 x the median train spacing) |
| units | pass | 15 column units parse |

## Citation

PINNeAPPle contributors (2026). Airfoil RANS campaign (OpenFOAM v1912 simpleFoam, k-omega SST, Re 4e6, 436 runs) and MLP-ensemble surrogate. PINNeAPPle model zoo, https://github.com/PINNeAPPle-Labs/PINNeAPPle


<a id="airfoil-rans-cst-re4e6-fields"></a>

### airfoil_rans_cst_re4e6_fields

`pp.datasets.load("airfoil_rans_cst_re4e6_fields")` · `pp.datasets.info("airfoil_rans_cst_re4e6_fields")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("airfoil_rans_cst_re4e6_fields")            # {split: DatasetSplit}
train = every["train"]                    # 340 rows, 19 columns
train["Cd"].shape, train["Cl"].shape

# splits: train (340), test (60), naca_reference (36)
pp.datasets.info("airfoil_rans_cst_re4e6_fields").to_markdown()      # schema, provenance, verification
```

# Airfoil RANS flow fields, CST shapes, Re 4e6 (436 OpenFOAM runs, 20064-cell O-grid)

The cell fields of the 436-run airfoil campaign (dataset airfoil_rans_cst_re4e6): steady 2-D RANS, OpenFOAM v1912 simpleFoam, k-omega SST, y+ < 1, the shared 228 x 88 O-grid (20064 cells, far field 200 chords), 100 Latin-hypercube CST airfoils x 4 angles and NACA 0012/2412/4412/4415 x 9 angles. Per run: the 6 CST weights, the angle of attack, the final-iteration Cl, Cd, Cm, the run status (converged / steady-ish / unsteady), the cell centres x, y (the grid moves with the shape) and the kinematic pressure p, velocity Ux, Uy and eddy viscosity nut at every cell (free stream U = 1, chord 1). Cell order: wall-normal level j outer, around-the-airfoil index i inner (j * 228 + i).

`airfoil_rans_cst_re4e6_fields` v1.0.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/airfoil-rans-cst-re4e6-fields` @ v1.0.0.post1 · 5 file(s), 185.6 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 340 | LHS runs of the 85 training shapes (every run, final-iteration values; filter on status) |
| `test` | 60 | 60 runs of the 15 held-out shapes of the airfoil surrogates (s003 s007 s008 s015 s016 s021 s026 s031 s042 s047 s054 s060 s069 s072 s079) |
| `naca_reference` | 36 | 36 NACA 0012/2412/4412/4415 runs (alpha -2..14), never used in training |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `Cd` | - | float64 | drag coefficient (final iteration) |
| `Cl` | - | float64 | lift coefficient (final iteration) |
| `Cm` | - | float64 | moment coefficient about c/4 (final iteration) |
| `M0` | - | float64 | CST camber weight, front |
| `M1` | - | float64 | CST camber weight, mid chord |
| `M2` | - | float64 | CST camber weight, aft |
| `T0` | - | float64 | CST thickness weight, leading edge |
| `T1` | - | float64 | CST thickness weight, mid chord |
| `T2` | - | float64 | CST thickness weight, aft |
| `Ux` | U | float32[20064] | velocity x |
| `Uy` | U | float32[20064] | velocity y |
| `alpha_deg` | deg | float64 | angle of attack |
| `nut` | U c | float32[20064] | turbulent eddy viscosity (molecular nu = 2.5e-7) |
| `p` | U^2 | float32[20064] | kinematic pressure p / rho (free stream U = 1) |
| `run_id` | - | <U7 | run identifier |
| `shape_id` | - | <U4 | shape identifier |
| `status` | - | <U10 | converged | steady-ish | unsteady |
| `x` | chord | float32[20064] | cell-centre x (20064 cells) |
| `y` | chord | float32[20064] | cell-centre y (20064 cells) |

## Provenance

pinneapple_design.aero.dataset.plan(100, 4) (seed 7) run with dataset.run_job (apps/aero_optimizer/tools/generate_dataset.py), written by pinneapple_design.aero.field_dataset.write_field_dataset; same case set-up as the 436-run campaign of airfoil_rans_cst_re4e6

## Verification

Regenerated with the campaign's case set-up; the 436 runs reproduce the coefficients of airfoil_rans_cst_re4e6 (median |dCl| 1.8e-7, median |dCd|/Cd 1.6e-6, same run status in all 436). The only differences above 1e-4 in Cl are 6 runs flagged unsteady, whose final-iteration values move within their recorded oscillation (largest |dCl| 0.037, NACA 0012 at 14 deg); filter on status for steady data. Solver verification of the campaign: grid study on NACA 2412 at alpha 4 deg (6840/20064/45144 cells: Cl 0.6614/0.6625/0.6624, Cd GCI 1.9 %, observed order 2.4), XFOIL 6.99 tripped (Cl -2.3 %, Cd +4.5 %), lift slope 0.110/deg as thin-airfoil theory, NASA TMR NACA 0012 SST (Cd 0.00812 vs 0.0081). Field checks: all values finite; far-field pressure 0 and total pressure 0.5 (U = 1); stagnation pressure within 2 % of 0.5 in 433 runs (max 0.527 in one converged run, 0.587 in an unsteady snapshot). Status: 330 converged, 74 steady-ish, 32 unsteady.

Split rule: pinneapple_design.aero.train.split (15 % of the LHS shapes held out, seed 3)

## Citation

PINNeAPPle contributors (2026). Airfoil RANS campaign (OpenFOAM v1912 simpleFoam, k-omega SST, Re 4e6, 436 runs): flow fields and MeshGraphNet surrogate (Pfaff T., Fortunato M., Sanchez-Gonzalez A., Battaglia P., Learning Mesh-Based Simulation with Graph Networks, ICLR 2021). PINNeAPPle, Zenodo DOI 10.5281/zenodo.23343062.


<a id="blackhole-riaf-density-256"></a>

### blackhole_riaf_density_256

`pp.datasets.load("blackhole_riaf_density_256")` · `pp.datasets.info("blackhole_riaf_density_256")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("blackhole_riaf_density_256")            # {split: DatasetSplit}
convergence = every["convergence"]                    # 12 rows, 25 columns
convergence["ell_over_kepler_r10"].shape, convergence["ell_over_kepler_r30"].shape

# splits: convergence (12), grid_r (192), grid_theta (96), ood_alpha0.3 (401), test (401), train (1604), val (401)
pp.datasets.info("blackhole_riaf_density_256").to_markdown()      # schema, provenance, verification
```

# Accretion onto a Schwarzschild black hole: 2.5-D viscous hydro density frames (256 x 128)

Radiatively inefficient accretion flow grown from an equilibrium torus (Paczynski-Wiita potential, Shakura-Sunyaev alpha viscosity, gamma 5/3, r = 4-400 GM/c^2, log-spaced 256 x 128 grid): the set-up of Duarte, Nemmen & Navarro (2022), regenerated with pinneapple_physics.blackhole. Density in the forecaster's window (r < 126.5 GM/c^2, theta in [pi/8, 7 pi/8]) every 20 GM/c^3 for t = 2000-10000 GM/c^3, whole trajectories per split. The training data of the black-hole weather forecaster (#399).

`blackhole_riaf_density_256` v1.0.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/blackhole-riaf-density-256` @ v1.0.0.post1 · 7 file(s), 91.5 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `convergence` | 12 | resolution study: one row per grid and seed (90x45 to 256x128, seeds 0-2) |
| `grid_r` | 192 | radial cells of the window |
| `grid_theta` | 96 | theta cells of the window |
| `ood_alpha0.3` | 401 | alpha 0.3, seed 0: other physics, never used in training |
| `test` | 401 | seed 5, alpha 0.1 (whole trajectory, held out) |
| `train` | 1604 | seeds 0-3, alpha 0.1: 4 whole trajectories, 401 frames each |
| `val` | 401 | seed 4, alpha 0.1 (whole trajectory) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `ell_over_kepler_r10` | - | float64 | time-mean specific angular momentum / Keplerian (Paczynski-Wiita), r = 10 |
| `ell_over_kepler_r30` | - | float64 | same at r = 30 GM/c^2 |
| `mdot_detrended_rms` | - | float64 | rms of mdot / (500 GM/c^3 running mean) - 1 |
| `mdot_mean` | code units | float64 | time-mean accretion rate |
| `mdot_psd_slope` | - | float64 | log-log slope of the accretion-rate power spectrum, 1/2000 to 1/50 per GM/c^3 |
| `mdot_rms_over_mean` | - | float64 | rms / mean of the accretion rate (includes the secular drain of the torus) |
| `nr` | - | int32 | radial cells of the grid |
| `ntheta` | - | int32 | theta cells of the grid |
| `persistence_mae_1000M` | - | float64 | same, 1000 GM/c^3 |
| `persistence_mae_100M` | - | float64 | same, 100 GM/c^3 |
| `persistence_mae_20M` | - | float64 | MAE of persistence at 20 GM/c^3 (normalised log density, log10 rho in [-6, 0]) |
| `rho_slope_r10_60` | - | float64 | d ln rho / d ln r of the time-mean shell density, r = 10-60 GM/c^2 |
| `seed` | - | int32 | seed of the initial perturbation |
| `window_mass_mean` | code units | float64 | time-mean mass in the window |
| `r` | GM/c^2 | float64 | radius of the cell centres (volume weighted) |
| `r_face_hi` | GM/c^2 | float64 | outer radial face |
| `r_face_lo` | GM/c^2 | float64 | inner radial face |
| `theta` | rad | float64 | polar angle of the cell centres |
| `theta_face_hi` | rad | float64 | upper theta face |
| `theta_face_lo` | rad | float64 | lower theta face |
| `alpha` | - | float32 | Shakura-Sunyaev viscosity parameter |
| `log10_rho_q` | - | uint16[192, 96] | uint16 (frames, 192 r, 96 theta): log10 rho = -8 + q * 9 / 65535 in the window (pinneapple_physics.blackhole.dataset.decode) |
| `mdot` | code units | float32 | accretion rate through r_in = 4 GM/c^2 (density maximum of the initial torus = 1) |
| `run` | - | int16 | trajectory: the seed of the initial torus perturbation |
| `t` | GM/c^3 | float32 | time |

## Provenance

examples/black_hole_weather/simulate.py --nr 256 --ntheta 128 --viscosity SS --perturbation-kind modes --t-end 10000 --every 10 (runs and seeds in pinneapple_physics.blackhole.dataset.SPLITS); scripts/zoo/build_blackhole.py

## Verification

Solver: mass and angular momentum conserved to 1e-16 with the boundary fluxes counted, exact Bondi accretion steady within 0.5 %, inviscid torus in equilibrium (tests/test_blackhole_weather.py). Resolution study (examples/black_hole_weather/convergence.py; results/convergence.json): grids 90x45, 128x64, 181x90, 256x128 (ratio sqrt 2), seeds 0-2 on every grid with the same seeded perturbation, time averages over t = 2000-10000 GM/c^3 with 95 % intervals (batch means and seeds). Converged within the statistical band (the two finest grids agree within their intervals): mean accretion rate 2.18 +- 0.58 (181) vs 1.97 +- 0.63 (256), window mass 2.65e4 vs 2.58e4, inner density slope -0.41 vs -0.38, persistence error at 100 GM/c^3 0.0034 +- 0.0011 vs 0.0047 +- 0.0011. Not converged: from 181 to 256 the time-mean profiles change more than between the coarser grids (density 6.3 % vs 0.8-1.6 %, specific angular momentum 4.2 % vs 0.5 %, angular-momentum flux 11 % vs 1.5-2.5 %; l / l_Kepler at r = 10 rises 3.8 % beyond its interval), so the observed order is negative and no GCI applies; the number of cells where the speed / temperature ceilings act grows with resolution and is the likely cause. The 256 x 128 grid is the finest the study could afford (a 362 x 181 run did not finish); the 181 -> 256 changes are the uncertainty band of these data. The published PLUTO runs and the paper's values could not be retrieved for a direct comparison.

Split rule: by trajectory (seed), never by time inside a trajectory: train seeds 0-3, val 4, test 5

## Citation

Duarte R., Nemmen R., Navarro J. P. (2022) MNRAS 512, 5848 (set-up and forecaster); Almeida I., Nemmen R. (2020) MNRAS 492, 2553 (simulations); data generated with PINNeAPPle, Zenodo DOI 10.5281/zenodo.23343062.


<a id="burgers-1d-li2021"></a>

### burgers_1d_li2021

`pp.datasets.load("burgers_1d_li2021")` · `pp.datasets.info("burgers_1d_li2021")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("burgers_1d_li2021")            # {split: DatasetSplit}
train = every["train"]                    # 1000 rows, 3 columns
train["index"].shape, train["u"].shape

# splits: train (1000), test (200)
pp.datasets.info("burgers_1d_li2021").to_markdown()      # schema, provenance, verification
```

# 1-D viscous Burgers, Li et al. (2021) operator-learning benchmark (1200 trajectories, 1024 points)

u_t + (u^2/2)_x = nu u_xx on the periodic interval [0, 1), nu = 0.1, t in [0, 1]. Initial conditions u0 ~ N(0, 625 (-Laplacian + 25 I)^-2), the input distribution stated in Li et al. (2021), section 5.1 (their released generator used alpha 2.5, tau 7, sigma 49 instead; this dataset follows the paper's text). The standard task maps u0 to u(., 1); the 11 snapshots t = 0, 0.1, ..., 1 are stored for time-dependent models. Grid x_j = j / 1024, j = 0..1023; u[:, 0] equals u0.

`burgers_1d_li2021` v1.0.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/burgers-1d-li2021` @ v1.0.0.post1 · 2 file(s), 54.7 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 1000 | 1000 trajectories |
| `test` | 200 | 200 trajectories (held out) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `index` | - | int32 | sample index (row of the generated set) |
| `u` | - | float32[11, 1024] | solution u(x, t) at t = 0, 0.1, ..., 1 (11 snapshots x 1024 points) |
| `u0` | - | float32[1024] | initial condition u(x, 0) on the 1024-point grid |

## Provenance

python scripts/zoo/operator_data.py generate --out DIR (inputs drawn from fixed seeds in the parent process, so the data do not depend on the number of workers); solvers in pinneapple_simulation.numerical_solvers.operator_benchmarks, written from the equations; seed 20211

## Verification

Solver (Fourier pseudo-spectral, 2/3 dealiasing, ETDRK4) checked in tests/test_operator_benchmarks.py against the Cole-Hopf exact solution (max error < 1e-8) and for exact mean conservation. Resolution and time-step study on 4 held-aside inputs against a reference with 4096 points and dt 2.5e-5, all 10 saved times: the dataset setting (1024 points, dt 1e-4) has max rel. L2 error 4.4e-12; halving dt gives 6.3e-13, doubling the points 4.4e-12 (time-step limited, spectrally converged in space). Mean conserved to 8e-17. Stored in float32 (rounding ~6e-8 relative), far below the 1e-3 to 1e-2 errors operator-learning methods reach on this task (scripts/zoo/operator_data.py convergence).

Split rule: rows 0-999 are train, 1000-1199 test; inputs are i.i.d. draws, so the contiguous split is a random split

## Citation

Li Z., Kovachki N., Azizzadenesheli K., Liu B., Bhattacharya K., Stuart A., Anandkumar A. (2021). Fourier Neural Operator for Parametric Partial Differential Equations. ICLR 2021, arXiv:2010.08895. Data generated with PINNeAPPle's reference solvers (pinneapple_simulation.numerical_solvers.operator_benchmarks); PINNeAPPle, Zenodo DOI 10.5281/zenodo.23343062.


<a id="cylinder-wake-lbm"></a>

### cylinder_wake_lbm

`pp.datasets.load("cylinder_wake_lbm")` · `pp.datasets.info("cylinder_wake_lbm")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("cylinder_wake_lbm")            # {split: DatasetSplit}
train = every["train"]                    # 480 rows, 6 columns
train["Re"].shape, train["regime"].shape

# splits: train (480), test (240)
pp.datasets.info("cylinder_wake_lbm").to_markdown()      # schema, provenance, verification
```

# Confined cylinder wake, lattice-Boltzmann, Re 20-100 (9 runs, 720 vorticity snapshots, 240 x 100)

2-D flow past a cylinder (diameter D = 20 lattice cells) 3 D downstream of a uniform inlet in a channel 5 D high and 12 D long (blockage 0.2), no-slip walls, pressure outlet; D2Q9 BGK lattice-Boltzmann, inlet velocity 0.1 (Mach 0.17), no turbulence model. Each run covers 200 convective units (t U / D); the last 40 are stored (saturated wake), a vorticity snapshot (normalised by U/D, 0 inside the cylinder) every 0.5 units, labelled by Reynolds number, wake regime (steady or shedding), Strouhal number and wake amplitude. For regime classification, interpolation in Re and wake forecasting. The channel is far shorter than the entrance length, so the cylinder sees a nearly uniform inflow with thin wall boundary layers. Grid: x = i, y = j lattice cells, cylinder centre and solid cells in meta.json.

`cylinder_wake_lbm` v1.0.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/cylinder-wake-lbm` @ v1.0.0 · 3 file(s), 63.8 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 480 | 6 runs, Re 20, 30, 50, 60, 80, 90 (80 snapshots each) |
| `test` | 240 | 3 held-out Reynolds numbers, Re 40, 70, 100 (80 snapshots each) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `Re` | - | float64 | Reynolds number U D / nu |
| `regime` | - | <U8 | wake regime of the run: steady or shedding |
| `strouhal` | - | float64 | Strouhal number f D / U of the run (0 for a steady wake) |
| `t` | D/U | float32 | convective time of the snapshot |
| `vorticity` | U/D | float32[240, 100] | vorticity on the 240 x 100 lattice (x along the channel), 0 in the cylinder |
| `wake_amplitude` | - | float64 | rms transverse velocity / U, 2 D behind the cylinder |

## Provenance

python scripts/zoo/cylinder_data.py generate --out DIR; pinneapple_simulation.numerical_solvers.cylinder_wake (the lab experiment cylinder_lbm runs the same function)

## Verification

Solver checks (python scripts/zoo/cylinder_data.py verify; pinneapple_simulation.numerical_solvers.cylinder_wake.verify): developed low-Re channel flow against plane Poiseuille, max profile error 7.6 % / 4.3 % on the 2x coarser / dataset grid (first order, full-way bounce-back walls), centreline over mean velocity 1.43 / 1.46 vs 1.5. Resolution study at Re 100 (D = 20, 30, 40 lattice cells, same physical time and sampling): Strouhal 0.2444 / 0.2458 / 0.2460, so the dataset grid (D = 20) is within 0.7 % of D = 40; vorticity rms 2 D behind the cylinder within 0.3 %; transverse-velocity rms within 6.7 % (0.9 % at D = 30). At Re 120, D = 20 gives a Strouhal number 4.4 % below D = 30 (relaxation time 0.55, near the stability limit), so the dataset stops at Re 100. Every shedding run is saturated: the probe rms changes by at most 5 % across the stored window; below the onset (Re <= 50, confinement delays it from the unconfined ~47) disturbances decay. Strouhal number from a Hann-windowed, peak-refined spectrum (raw FFT bins are 0.025 apart). All fields finite.

Split rule: by Reynolds number: every snapshot of a run is in the same split

## Citation

Cylinder wake dataset generated with PINNeAPPle (pinneapple_simulation.numerical_solvers.cylinder_wake, D2Q9 lattice Boltzmann); PINNeAPPle, Zenodo DOI 10.5281/zenodo.23343062.


<a id="darcy-2d-li2021"></a>

### darcy_2d_li2021

`pp.datasets.load("darcy_2d_li2021")` · `pp.datasets.info("darcy_2d_li2021")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("darcy_2d_li2021")            # {split: DatasetSplit}
train = every["train"]                    # 1000 rows, 3 columns
train["a"].shape, train["index"].shape

# splits: train (1000), test (200)
pp.datasets.info("darcy_2d_li2021").to_markdown()      # schema, provenance, verification
```

# 2-D Darcy flow, Li et al. (2021) operator-learning benchmark (1200 coefficient / pressure pairs, 128 x 128)

-div(a grad u) = 1 on the unit square, u = 0 on the boundary. Coefficients a = 12 where g >= 0 and 3 where g < 0, g ~ N(0, (-Laplacian + 9 I)^-2) (Li et al. 2021, section 5.2). g is drawn as a periodic Gaussian random field on the 128 x 128 cell grid (Li et al. use a cosine expansion on 421 nodes), so a is piecewise constant on the cells of the stored grid. The task maps a to u. Cell centres ((i + 1/2) / 128, (j + 1/2) / 128); u is the cell average of the solution.

`darcy_2d_li2021` v1.0.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/darcy-2d-li2021` @ v1.0.0.post1 · 2 file(s), 71.1 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 1000 | 1000 pairs |
| `test` | 200 | 200 pairs (held out) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `a` | - | float32[128, 128] | permeability on the 128 x 128 cells (values 3 and 12) |
| `index` | - | int32 | sample index (row of the generated set) |
| `u` | - | float32[128, 128] | pressure, cell averages on the 128 x 128 cells |

## Provenance

python scripts/zoo/operator_data.py generate --out DIR (inputs drawn from fixed seeds in the parent process, so the data do not depend on the number of workers); solvers in pinneapple_simulation.numerical_solvers.operator_benchmarks, written from the equations; seed 20212

## Verification

Solver (cell-centred two-point-flux finite volumes, harmonic face coefficients, sparse direct solve) checked in tests/test_operator_benchmarks.py on a manufactured variable-coefficient solution (second order, max error < 2e-3 at 64^2). Each sample is solved on the 512^2 grid (the piecewise-constant coefficient is represented exactly on every refinement) and averaged onto its 128^2 cells. Grid study on 4 held-aside inputs against 1024^2: max rel. L2 error 4.6e-3 (128^2), 1.6e-3 (256^2), 4.3e-4 (512^2, the dataset); observed order 1.36 / 1.21 (reduced from 2 by the coefficient jumps); Richardson estimate of the dataset's discretisation error ~8e-4 rel. L2, ten times below the ~1e-2 operator-learning methods reach on this task. u > 0 and below the a = 3 bound 1/24 in every sample.

Split rule: rows 0-999 are train, 1000-1199 test; inputs are i.i.d. draws, so the contiguous split is a random split

## Citation

Li Z., Kovachki N., Azizzadenesheli K., Liu B., Bhattacharya K., Stuart A., Anandkumar A. (2021). Fourier Neural Operator for Parametric Partial Differential Equations. ICLR 2021, arXiv:2010.08895. Data generated with PINNeAPPle's reference solvers (pinneapple_simulation.numerical_solvers.operator_benchmarks); PINNeAPPle, Zenodo DOI 10.5281/zenodo.23343062.


<a id="heatsink-forced-convection"></a>

### heatsink_forced_convection

`pp.datasets.load("heatsink_forced_convection")` · `pp.datasets.info("heatsink_forced_convection")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("heatsink_forced_convection")            # {split: DatasetSplit}
test = every["test"]                    # 900 rows, 17 columns
test["air_velocity_m_s"].shape, test["base_depth_mm"].shape

# splits: test (900), cal (600), val (600), train (3900)
pp.datasets.info("heatsink_forced_convection").to_markdown()      # schema, provenance, verification
```

# Plate-fin heat sinks in ducted forced convection (6000 physics-engine solves)

Latin-hypercube designs (log-uniform) solved by the HeatSink Sizer physics engine.

`heatsink_forced_convection` v1.0.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/heatsink-forced-convection` @ v1.0.0.post1 · 1 file(s), 0.7 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `test` | 900 | 900 held-out rows (the surrogate's reported metrics) |
| `cal` | 600 | 600 rows (conformal calibration) |
| `val` | 600 | 600 rows |
| `train` | 3900 | 3900 rows |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `air_velocity_m_s` | m/s | float64 | approach velocity |
| `base_depth_mm` | mm | float64 | base depth (flow length) |
| `base_thickness_mm` | mm | float64 | base thickness |
| `base_width_mm` | mm | float64 | base width |
| `fin_gap_mm` | mm | float64 | sampled fin gap |
| `fin_height_mm` | mm | float64 | fin height |
| `fin_thickness_mm` | mm | float64 | fin thickness |
| `k_w_mk` | W/(m K) | float64 | conductivity |
| `n_fins` | - | int64 | fin count derived from width, gap and thickness |
| `power_w` | W | float64 | power |
| `pressure_drop_pa` | Pa | float64 | pressure drop (engine; 0 in natural convection) |
| `r_base_k_w` | K/W | float64 | thermal resistance, base to air (engine) |
| `source_depth_mm` | mm | float64 | heat-source footprint depth = source_frac_d x base_depth_mm |
| `source_frac_d` | - | float64 | source depth / base depth |
| `source_frac_w` | - | float64 | source width / base width |
| `source_width_mm` | mm | float64 | heat-source footprint width = source_frac_w x base_width_mm |
| `t_ambient_c` | degC | float64 | ambient temperature |

## Provenance

apps/heatsink_sizer/artifacts/dataset_forced.json.gz (python -m pinneapple_design.thermal.heatsink.surrogate, seed 1)

## Verification

HeatSink Sizer physics engine, checked against independent methods (apps/heatsink_sizer/README.md): FVM spreading vs Lee et al. 1-5 %, forced fin resistance vs Stephan developing-flow Nu + e-NTU 0-5 %, pressure drop vs fully developed friction 2-4 %, natural h vs Elenbaas (1942) 2 %, FVM grid convergence < 2 % (typically 0.1-0.5 %).

Split rule: numpy default_rng(0).permutation(n): test 15 %, cal 10 %, val 10 %, train the rest

## Physics audit (PASS)

Generated by `pp.datasets.audit` (`pinneapple_data.audit`).

| Check | Status | Result |
|---|---|---|
| finite | pass | every value finite |
| physics | not-applicable | no PDE stated for this dataset |
| constraint: r_base_k_w > 0 | pass | 0 of 6000 rows violate it |
| constraint: pressure_drop_pa > 0 | pass | 0 of 6000 rows violate it |
| constraint: source_width_mm == source_frac_w * base_width_mm | pass | 0 of 6000 rows violate it |
| constraint: source_depth_mm == source_frac_d * base_depth_mm | pass | 0 of 6000 rows violate it |
| diversity.duplicates | pass | train: 0 exact, 0 near copies of 3900; cal: 0 exact, 0 near copies of 600; test: 0 exact, 0 near copies of 900; val: 0 exact, 0 near copies of 600 |
| diversity.effective | pass | effective sample count 12 of 3900 (no generator stated: only a collapse to one pattern is flagged) |
| leakage | pass | 0 of 900 test samples are (near) copies of train samples (closest: 0.392 x the median train spacing) |
| units | pass | 17 column units parse |

## Citation

PINNeAPPle contributors (2026). HeatSink Sizer physics dataset.


<a id="heatsink-natural-convection"></a>

### heatsink_natural_convection

`pp.datasets.load("heatsink_natural_convection")` · `pp.datasets.info("heatsink_natural_convection")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("heatsink_natural_convection")            # {split: DatasetSplit}
test = every["test"]                    # 750 rows, 16 columns
test["base_depth_mm"].shape, test["base_thickness_mm"].shape

# splits: test (750), cal (500), val (500), train (3250)
pp.datasets.info("heatsink_natural_convection").to_markdown()      # schema, provenance, verification
```

# Plate-fin heat sinks in natural convection (5000 physics-engine solves)

Latin-hypercube designs (log-uniform) solved by the HeatSink Sizer physics engine (Bar-Cohen & Rohsenow composite correlation, 3-D finite-volume base conduction).

`heatsink_natural_convection` v1.0.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/heatsink-natural-convection` @ v1.0.0.post1 · 1 file(s), 0.5 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `test` | 750 | 750 rows |
| `cal` | 500 | 500 rows |
| `val` | 500 | 500 rows |
| `train` | 3250 | 3250 rows |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `base_depth_mm` | mm | float64 | base depth (flow length) |
| `base_thickness_mm` | mm | float64 | base thickness |
| `base_width_mm` | mm | float64 | base width |
| `fin_gap_mm` | mm | float64 | sampled fin gap |
| `fin_height_mm` | mm | float64 | fin height |
| `fin_thickness_mm` | mm | float64 | fin thickness |
| `k_w_mk` | W/(m K) | float64 | conductivity |
| `n_fins` | - | int64 | fin count derived from width, gap and thickness |
| `power_w` | W | float64 | power |
| `pressure_drop_pa` | Pa | float64 | pressure drop (engine; 0 in natural convection) |
| `r_base_k_w` | K/W | float64 | thermal resistance, base to air (engine) |
| `source_depth_mm` | mm | float64 | heat-source footprint depth = source_frac_d x base_depth_mm |
| `source_frac_d` | - | float64 | source depth / base depth |
| `source_frac_w` | - | float64 | source width / base width |
| `source_width_mm` | mm | float64 | heat-source footprint width = source_frac_w x base_width_mm |
| `t_ambient_c` | degC | float64 | ambient temperature |

## Provenance

apps/heatsink_sizer/artifacts/dataset_natural.json.gz (seed 2)

## Verification

HeatSink Sizer physics engine, checked against independent methods (apps/heatsink_sizer/README.md): FVM spreading vs Lee et al. 1-5 %, forced fin resistance vs Stephan developing-flow Nu + e-NTU 0-5 %, pressure drop vs fully developed friction 2-4 %, natural h vs Elenbaas (1942) 2 %, FVM grid convergence < 2 % (typically 0.1-0.5 %).

Split rule: numpy default_rng(0).permutation(n): test 15 %, cal 10 %, val 10 %, train the rest

## Physics audit (PASS)

Generated by `pp.datasets.audit` (`pinneapple_data.audit`).

| Check | Status | Result |
|---|---|---|
| finite | pass | every value finite |
| physics | not-applicable | no PDE stated for this dataset |
| constraint: r_base_k_w > 0 | pass | 0 of 5000 rows violate it |
| constraint: source_width_mm == source_frac_w * base_width_mm | pass | 0 of 5000 rows violate it |
| constraint: source_depth_mm == source_frac_d * base_depth_mm | pass | 0 of 5000 rows violate it |
| diversity.duplicates | pass | train: 0 exact, 0 near copies of 3250; cal: 0 exact, 0 near copies of 500; test: 0 exact, 0 near copies of 750; val: 0 exact, 0 near copies of 500 |
| diversity.effective | pass | effective sample count 11 of 3250 (no generator stated: only a collapse to one pattern is flagged) |
| leakage | pass | 0 of 750 test samples are (near) copies of train samples (closest: 0.458 x the median train spacing) |
| units | pass | 16 column units parse |

## Citation

PINNeAPPle contributors (2026). HeatSink Sizer physics dataset.


<a id="lpm-airfoil-heldout"></a>

### lpm_airfoil_heldout

`pp.datasets.load("lpm_airfoil_heldout")` · `pp.datasets.info("lpm_airfoil_heldout")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("lpm_airfoil_heldout")            # {split: DatasetSplit}
heldout = every["heldout"]                    # 150 rows, 7 columns
heldout["params"].shape, heldout["conditioning"].shape

# or straight to the one split: pp.datasets.load("lpm_airfoil_heldout", split="heldout")
pp.datasets.info("lpm_airfoil_heldout").to_markdown()      # schema, provenance, verification
```

# Held-out sample of Cambered Joukowski airfoil: surface Cp over camber, thickness and incidence

150 held-out designs of the pp_airfoil design space, as the campaign wrote them: the parameters, the surface points and the family's reference field.

`lpm_airfoil_heldout` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/lpm-airfoil-heldout` @ v1.0.0 · 1 file(s), 0.9 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `heldout` | 150 | designs of bodies no training design touched |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `params` | - | float64[3] | the design's parameters, in this order: thickness_x_c_m, camber_y_c_m, alpha_deg |
| `conditioning` | - | float32[1] | the model's min-maxed conditioning vector of the design -- NOT the physical row above |
| `points` | - | float32[2] | surface points, divided by the family's length |
| `normals` | - | float32[2] | outward unit normals at those points |
| `target` | - | float32[1] | reference field (one column per field), divided by the family's field scales |
| `local` | - | float32[15] | the design's cached multiscale neighbourhood features |
| `offsets` | - | int64 | start row of each design in points/target/local |

## Provenance

LPM campaign (/Users/yanbarros/lpm-campaign)

## Verification

generated by the family's own reference: Joukowski conformal map with the Kutta condition (exact potential flow)

## Citation

Milne-Thomson, Theoretical Hydrodynamics, 5th ed. (1968), ch. 6 (the Joukowski transformation); Anderson, Fundamentals of Aerodynamics, ch. 4 (Kutta condition and Kutta-Joukowski theorem)


<a id="lpm-car-heldout"></a>

### lpm_car_heldout

`pp.datasets.load("lpm_car_heldout")` · `pp.datasets.info("lpm_car_heldout")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("lpm_car_heldout")            # {split: DatasetSplit}
heldout = every["heldout"]                    # 10 rows, 7 columns
heldout["params"].shape, heldout["conditioning"].shape

# or straight to the one split: pp.datasets.load("lpm_car_heldout", split="heldout")
pp.datasets.info("lpm_car_heldout").to_markdown()      # schema, provenance, verification
```

# Held-out sample of Ahmed body at Re 7.7e4 to 2.3e5: surface Cp over a published OpenFOAM RANS campaign

10 held-out designs of the pp_car design space, as the campaign wrote them: the parameters, the surface points and the family's reference field.

`lpm_car_heldout` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/lpm-car-heldout` @ v1.0.0 · 1 file(s), 0.8 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `heldout` | 10 | designs of bodies no training design touched |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `params` | - | float64[5] | the design's parameters, in this order: slant_deg, clearance_mm, speed_ms, slant_deg, clearance_mm |
| `conditioning` | - | float32[3] | the model's min-maxed conditioning vector of the design -- NOT the physical row above |
| `points` | - | float32[3] | surface points, divided by the family's length |
| `normals` | - | float32[3] | outward unit normals at those points |
| `target` | - | float32[1] | reference field (one column per field), divided by the family's field scales |
| `local` | - | float32[21] | the design's cached multiscale neighbourhood features |
| `offsets` | - | int64 | start row of each design in points/target/local |

## Provenance

LPM campaign (/Users/yanbarros/lpm-campaign)

## Verification

generated by the family's own reference: steady 3-D RANS, OpenFOAM simpleFoam with k-omega SST on the Ahmed body half model

## Citation

Ahmed, Ramm & Faltin (1984), Some salient features of the time-averaged ground vehicle wake, SAE 840300 (the body and its slant-angle drag curve); PINNeAPPle campaign ahmed_body_e2e in this repository (54 runs, L1 mesh with five prism layers, 800 iterations, outputs averaged over 400-800)


<a id="lpm-cavity-ghia-heldout"></a>

### lpm_cavity_ghia_heldout

`pp.datasets.load("lpm_cavity_ghia_heldout")` · `pp.datasets.info("lpm_cavity_ghia_heldout")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("lpm_cavity_ghia_heldout")            # {split: DatasetSplit}
heldout = every["heldout"]                    # 80 rows, 7 columns
heldout["params"].shape, heldout["conditioning"].shape

# or straight to the one split: pp.datasets.load("lpm_cavity_ghia_heldout", split="heldout")
pp.datasets.info("lpm_cavity_ghia_heldout").to_markdown()      # schema, provenance, verification
```

# Held-out sample of Cavidade de Ghia (1982): u e v nas linhas centrais, do OpenFOAM e contra a tabela medida

80 held-out designs of the pp_cavity_ghia design space, as the campaign wrote them: the parameters, the surface points and the family's reference field.

`lpm_cavity_ghia_heldout` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/lpm-cavity-ghia-heldout` @ v1.0.0 · 1 file(s), 0.2 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `heldout` | 80 | designs of bodies no training design touched |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `params` | - | float64[2] | the design's parameters, in this order: aspect, reynolds |
| `conditioning` | - | float32[1] | the model's min-maxed conditioning vector of the design -- NOT the physical row above |
| `points` | - | float32[2] | surface points, divided by the family's length |
| `normals` | - | float32[2] | outward unit normals at those points |
| `target` | - | float32[2] | reference field (one column per field), divided by the family's field scales |
| `local` | - | float32[15] | the design's cached multiscale neighbourhood features |
| `offsets` | - | int64 | start row of each design in points/target/local |

## Provenance

LPM campaign (/Users/yanbarros/lpm-campaign)

## Verification

generated by the family's own reference: steady 2-D incompressible Navier-Stokes, OpenFOAM simpleFoam, verified against Ghia et al. (1982)

## Citation

Ghia, Ghia & Shin (1982), J. Comput. Phys. 48(3) 387-411, tabelas I e II (perfis u e v nas linhas centrais, Re 100 a 10000); OpenFOAM v2606, simpleFoam laminar, malha uniforme de 64 células por altura, resíduo 1e-6


<a id="lpm-fin-heldout"></a>

### lpm_fin_heldout

`pp.datasets.load("lpm_fin_heldout")` · `pp.datasets.info("lpm_fin_heldout")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("lpm_fin_heldout")            # {split: DatasetSplit}
heldout = every["heldout"]                    # 150 rows, 7 columns
heldout["params"].shape, heldout["conditioning"].shape

# or straight to the one split: pp.datasets.load("lpm_fin_heldout", split="heldout")
pp.datasets.info("lpm_fin_heldout").to_markdown()      # schema, provenance, verification
```

# Held-out sample of Extruded-fin heat sink: fin temperature over the design space

150 held-out designs of the pp_fin design space, as the campaign wrote them: the parameters, the surface points and the family's reference field.

`lpm_fin_heldout` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/lpm-fin-heldout` @ v1.0.0 · 1 file(s), 0.2 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `heldout` | 150 | designs of bodies no training design touched |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `params` | - | float64[9] | the design's parameters, in this order: n_fins, fin_thickness_m, fin_pitch_m, fin_height_m, base_depth_m, base_thickness_m, power_w, t_ambient_c, air_velocity_m_s |
| `conditioning` | - | float32[3] | the model's min-maxed conditioning vector of the design -- NOT the physical row above |
| `points` | - | float32[2] | surface points, divided by the family's length |
| `normals` | - | float32[2] | outward unit normals at those points |
| `target` | - | float32[1] | reference field (one column per field), divided by the family's field scales |
| `local` | - | float32[15] | the design's cached multiscale neighbourhood features |
| `offsets` | - | int64 | start row of each design in points/target/local |

## Provenance

LPM campaign (/Users/yanbarros/lpm-campaign)

## Verification

generated by the family's own reference: 1-D fin theory on the fin-array resistance network

## Citation

Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, ch. 3 (fins); Elenbaas (1942) and Teertstra et al. (1999) for the convective coefficient; pinneapple_physics.closed_form.plate_fin_heatsink and .fin_array_conduction


<a id="lpm-nozzle-heldout"></a>

### lpm_nozzle_heldout

`pp.datasets.load("lpm_nozzle_heldout")` · `pp.datasets.info("lpm_nozzle_heldout")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("lpm_nozzle_heldout")            # {split: DatasetSplit}
heldout = every["heldout"]                    # 150 rows, 7 columns
heldout["params"].shape, heldout["conditioning"].shape

# or straight to the one split: pp.datasets.load("lpm_nozzle_heldout", split="heldout")
pp.datasets.info("lpm_nozzle_heldout").to_markdown()      # schema, provenance, verification
```

# Held-out sample of Converging-diverging nozzle: wall Mach and pressure across the design space

150 held-out designs of the pp_nozzle design space, as the campaign wrote them: the parameters, the surface points and the family's reference field.

`lpm_nozzle_heldout` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/lpm-nozzle-heldout` @ v1.0.0 · 1 file(s), 0.5 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `heldout` | 150 | designs of bodies no training design touched |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `params` | - | float64[6] | the design's parameters, in this order: area_ratio_exit, chamber_ratio, throat_radius_m, half_angle_deg, gamma, r_gas_j_kg_k |
| `conditioning` | - | float32[2] | the model's min-maxed conditioning vector of the design -- NOT the physical row above |
| `points` | - | float32[2] | surface points, divided by the family's length |
| `normals` | - | float32[2] | outward unit normals at those points |
| `target` | - | float32[2] | reference field (one column per field), divided by the family's field scales |
| `local` | - | float32[15] | the design's cached multiscale neighbourhood features |
| `offsets` | - | int64 | start row of each design in points/target/local |

## Provenance

LPM campaign (/Users/yanbarros/lpm-campaign)

## Verification

generated by the family's own reference: quasi-1-D isentropic flow of a calorically perfect gas

## Citation

Sutton & Biblarz, Rocket Propulsion Elements, 9th ed. (2017), ch. 3; NACA Report 1135 (1953), eqs. 43-45 and 80; pinneapple_physics.closed_form.rocket_nozzle and .compressible


<a id="lpm-reservoir-opm-heldout"></a>

### lpm_reservoir_opm_heldout

`pp.datasets.load("lpm_reservoir_opm_heldout")` · `pp.datasets.info("lpm_reservoir_opm_heldout")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("lpm_reservoir_opm_heldout")            # {split: DatasetSplit}
heldout = every["heldout"]                    # 98 rows, 7 columns
heldout["params"].shape, heldout["conditioning"].shape

# or straight to the one split: pp.datasets.load("lpm_reservoir_opm_heldout", split="heldout")
pp.datasets.info("lpm_reservoir_opm_heldout").to_markdown()      # schema, provenance, verification
```

# Held-out sample of SPE10 Model 1 no OPM Flow: pressão e saturações ao longo de cinco anos de injeção

98 held-out designs of the pp_reservoir_opm design space, as the campaign wrote them: the parameters, the surface points and the family's reference field.

`lpm_reservoir_opm_heldout` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/lpm-reservoir-opm-heldout` @ v1.0.0 · 1 file(s), 0.3 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `heldout` | 98 | designs of bodies no training design touched |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `params` | - | float64[6] | the design's parameters, in this order: injection_rate_mscf_d, producer_bhp_psia, years, perm_sigma, perm_correlation, perm_global_scale |
| `conditioning` | - | float32[6] | the model's min-maxed conditioning vector of the design -- NOT the physical row above |
| `points` | - | float32[2] | surface points, divided by the family's length |
| `normals` | - | float32[2] | outward unit normals at those points |
| `target` | - | float32[3] | reference field (one column per field), divided by the family's field scales |
| `local` | - | float32[15] | the design's cached multiscale neighbourhood features |
| `offsets` | - | int64 | start row of each design in points/target/local |

## Provenance

LPM campaign (/Users/yanbarros/lpm-campaign)

## Verification

generated by the family's own reference: SPE10 Model 1 black-oil, OPM Flow, eleven injection scenarios

## Citation

OPM Flow (flow 2026.04), Open Porous Media initiative; deck opm-data/spe10model1/SPE10_MODEL1_CP.DATA (sha-256 a321465eeab18830…), Christie & Blunt, SPE 10th Comparative Solution Project (2001); campanha PINNeAPPle-SimR, manifesto em outputs/campaign/campaign_manifest.json


<a id="lpm-shift-wing-heldout"></a>

### lpm_shift_wing_heldout

`pp.datasets.load("lpm_shift_wing_heldout")` · `pp.datasets.info("lpm_shift_wing_heldout")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("lpm_shift_wing_heldout")            # {split: DatasetSplit}
heldout = every["heldout"]                    # 14 rows, 7 columns
heldout["params"].shape, heldout["conditioning"].shape

# or straight to the one split: pp.datasets.load("lpm_shift_wing_heldout", split="heldout")
pp.datasets.info("lpm_shift_wing_heldout").to_markdown()      # schema, provenance, verification
```

# Held-out sample of CRM da NASA no SHIFT-Wing: Cp de superfície em oitenta e dois variantes resolvidos fora daqui

14 held-out designs of the pp_shift_wing design space, as the campaign wrote them: the parameters, the surface points and the family's reference field.

`lpm_shift_wing_heldout` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/lpm-shift-wing-heldout` @ v1.0.0 · 1 file(s), 2.8 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `heldout` | 14 | designs of bodies no training design touched |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `params` | - | float64[6] | the design's parameters, in this order: alpha_deg, mach, reynolds_mac_million, ar, sweep_c4_deg, span_over_mac |
| `conditioning` | - | float32[6] | the model's min-maxed conditioning vector of the design -- NOT the physical row above |
| `points` | - | float32[3] | surface points, divided by the family's length |
| `normals` | - | float32[3] | outward unit normals at those points |
| `target` | - | float32[1] | reference field (one column per field), divided by the family's field scales |
| `local` | - | float32[21] | the design's cached multiscale neighbourhood features |
| `offsets` | - | int64 | start row of each design in points/target/local |

## Provenance

LPM campaign (/Users/yanbarros/lpm-campaign)

## Verification

generated by the family's own reference: SHIFT-Wing (a commercial physics-AI platform): CRM da NASA, RANS, M = 0,5

## Citation

a commercial physics-AI platform, SHIFT-Wing: High-Fidelity Computational Fluid Dynamics Dataset for Transonic Wing External Aerodynamics, 2025 — https://huggingface.co/datasets/luminary-shift/Wing (amostra: 82 casos); geometria de base: NASA Common Research Model (CRM), high-speed CRM, https://commonresearchmodel.larc.nasa.gov/


<a id="navier-stokes-2d-li2021-nu1e-3"></a>

### navier_stokes_2d_li2021_nu1e-3

`pp.datasets.load("navier_stokes_2d_li2021_nu1e-3")` · `pp.datasets.info("navier_stokes_2d_li2021_nu1e-3")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("navier_stokes_2d_li2021_nu1e-3")            # {split: DatasetSplit}
train = every["train"]                    # 1000 rows, 2 columns
train["index"].shape, train["w"].shape

# splits: train (1000), test (200)
pp.datasets.info("navier_stokes_2d_li2021_nu1e-3").to_markdown()      # schema, provenance, verification
```

# 2-D incompressible Navier-Stokes (vorticity), nu = 1e-3, Li et al. (2021) benchmark (1200 runs, 64 x 64, t 0-50)

w_t + u . grad w = nu Laplacian(w) + f on the periodic unit square, u = (psi_y, -psi_x), -Laplacian(psi) = w, nu = 1e-3, f(x, y) = 0.1 (sin 2 pi (x + y) + cos 2 pi (x + y)), w0 ~ N(0, 7^(3/2) (-Laplacian + 49 I)^-2.5) (Li et al. 2021, section 5.3). Solved on 128 x 128 and stored on the 64 x 64 grid x_i = i / 64 at t = 0, 1, ..., 50 (51 snapshots; w[:, 0] is w0). The usual task maps the first 10 snapshots to the next 40, or w0 to w(., 50).

`navier_stokes_2d_li2021_nu1e-3` v1.0.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/navier-stokes-2d-li2021-nu1e-3` @ v1.0.0.post1 · 12 file(s), 919.1 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 1000 | 1000 runs (10 shards of 100) |
| `test` | 200 | 200 runs (2 shards of 100, held out) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `index` | - | int32 | sample index (row of the generated set) |
| `w` | - | float32[51, 64, 64] | vorticity (non-dimensional) at t = 0, 1, ..., 50 on the 64 x 64 grid (51 x 64 x 64) |

## Provenance

python scripts/zoo/operator_data.py generate --out DIR (inputs drawn from fixed seeds in the parent process, so the data do not depend on the number of workers); solvers in pinneapple_simulation.numerical_solvers.operator_benchmarks, written from the equations; seed 20213

## Verification

Solver (Fourier pseudo-spectral, 2/3 dealiasing, ETDRK4) checked in tests/test_operator_benchmarks.py: exact decay of a Taylor-Green vortex (1e-10) and a mean-free, finite forced flow. Resolution and time-step study on 4 held-aside inputs against a 256^2, dt 5e-3 reference at the stored 64^2 nodes and all 50 saved times: the dataset setting (128^2, dt 5e-2) has max rel. L2 error 4.0e-8 (6.6e-8 at t = 50); dt 2.5e-2 gives 2.5e-9 and dt 1e-2 6.0e-11 (fourth-order time convergence, the error is the time step's; the 128^2 grid is spectrally converged); solving directly on 64^2 would give 1.7e-4. Inputs are band-limited (Nyquist modes removed), so the 128^2 and 256^2 runs start from the same field. Every stored field is finite with spatial mean below 5e-8. Stored in float32 (~6e-8 relative), far below the 8e-3 or more operator-learning methods reach on this task.

Split rule: rows 0-999 are train, 1000-1199 test; inputs are i.i.d. draws, so the contiguous split is a random split

## Citation

Li Z., Kovachki N., Azizzadenesheli K., Liu B., Bhattacharya K., Stuart A., Anandkumar A. (2021). Fourier Neural Operator for Parametric Partial Differential Equations. ICLR 2021, arXiv:2010.08895. Data generated with PINNeAPPle's reference solvers (pinneapple_simulation.numerical_solvers.operator_benchmarks); PINNeAPPle, Zenodo DOI 10.5281/zenodo.23343062.


<a id="rover-contact-grc1-viper"></a>

### rover_contact_grc1_viper

`pp.datasets.load("rover_contact_grc1_viper")` · `pp.datasets.info("rover_contact_grc1_viper")`


![Drawbar pull and sinkage against slip, from the Wong–Reece model the wheel surrogate was fitted on; the held-out states in pink.](figures/zoo/rover_contact_grc1_viper.png)

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("rover_contact_grc1_viper")            # {split: DatasetSplit}
train = every["train"]                    # 3600 rows, 5 columns
train["Fx_N"].shape, train["Fz_N"].shape

# splits: train (3600), test (2000)
pp.datasets.info("rover_contact_grc1_viper").to_markdown()      # schema, provenance, verification
```

# Wong-Reece wheel-soil contact forces, GRC-1 simulant, VIPER wheel

Drawbar pull, normal load and torque of the Wong-Reece model (with slip-sinkage, GRC-1 n1 = 0.8) over slip x sinkage.

`rover_contact_grc1_viper` v1.1.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/rover-contact-grc1-viper` @ v1.1.0.post1 · 1 file(s), 0.2 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 3600 | 40 x 40 grid + 2000 Latin-hypercube states (seed 1): the surrogate's training set |
| `test` | 2000 | 2000 Latin-hypercube states (seed 1000), disjoint, held out |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `Fx_N` | N | float64 | drawbar pull |
| `Fz_N` | N | float64 | normal load |
| `My_Nm` | N m | float64 | driving torque |
| `sinkage_m` | m | float64 | sinkage |
| `slip` | - | float64 | slip ratio |

## Provenance

pinneapple_simulation.terramechanics.WongReeceModel (scripts/zoo/build_assets.py)

## Verification

Analytic model evaluated by adaptive quadrature; Gauss-Legendre (96 nodes) vs scipy quad max relative difference 3e-8. Compared with published single-wheel tests (dataset single_wheel_tests): drawbar-pull RMSE 7.7 N smooth / 4.0 N grousered (Ding 2011), 14.4 / 9.2 N (Wang & Han 2016).

## Physics audit (PASS)

Generated by `pp.datasets.audit` (`pinneapple_data.audit`).

| Check | Status | Result |
|---|---|---|
| finite | pass | every value finite |
| physics | not-applicable | no PDE stated for this dataset |
| diversity.duplicates | pass | train: 0 exact, 0 near copies of 3600; test: 0 exact, 0 near copies of 2000 |
| diversity.effective | pass | effective sample count 2.53 of 3600 (no generator stated: only a collapse to one pattern is flagged) |
| leakage | pass | 0 of 2000 test samples are (near) copies of train samples (closest: 0.0193 x the median train spacing) |
| units | pass | 5 column units parse |

## Citation

PINNeAPPle contributors (2026). Wong-Reece contact dataset.


<a id="sim-calculix-pipe-param"></a>

### sim_calculix_pipe_param

`pp.datasets.load("sim_calculix_pipe_param")` · `pp.datasets.info("sim_calculix_pipe_param")`


![The six cases at once: nodal von Mises stress on each case's own mesh (the cases do not share one — changing the diameter or the wall thickness re-meshes the part), colour scale clipped at the 99.5th percentile (380 Pa) so the body of the field is visible.](figures/zoo/sim_calculix_pipe_param.png)

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("sim_calculix_pipe_param")            # {split: DatasetSplit}
nodes = every["nodes"]                    # 1512 rows, 8 columns
nodes["coords_m"].shape, nodes["node_ids"].shape

# splits: nodes (1512), cases (6)
pp.datasets.info("sim_calculix_pipe_param").to_markdown()      # schema, provenance, verification
```

# Plate with a hole: a parametric CalculiX study (six cases)

Six static CalculiX runs of one plate-with-a-hole study, varying the outer diameter (60/130/200 mm) and the wall thickness (6/11/16 mm): nodal displacement (3 components) and von Mises stress at 1512 nodes over all cases. The cases do not share a mesh; `offsets` splits the flattened arrays back into designs.

`sim_calculix_pipe_param` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/sim-calculix-pipe-param` @ v1.0.0 · 1 file(s), 0.0 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `nodes` | 1512 | every node of every case, flattened |
| `cases` | 6 | one row per case: which dimension it varied |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `coords_m` | m | float64[3] | node coordinates, case by case |
| `node_ids` | - | int64 | the solver's node id |
| `offsets` | - | int64 | start row of each case |
| `displacement_m` | m | float64[3] | nodal displacement |
| `von_mises_pa` | Pa | float64 | von Mises stress |
| `param` | mm | float64 | the varied dimension of each case |
| `label` | - | str | which dimension each case varied |
| `n_nodes` | - | int64 | nodes in that case's mesh |

## Provenance

CalculiX runs kept at /Users/yanbarros/gemeo-param (one directory per case: caso.inp, caso.frd)

## Verification

the fields are read from the solver's .frd with pinneapple_simulation.external_solvers.calculix.frd.read_frd; von Mises is computed here from the six stress components, not read; every case has its own node coordinates because changing the dimensions re-meshes the part

## Citation

PINNeAPPle conjugate-thermal twin work (docs/reports/conjugate-thermal)


<a id="sim-openfoam-ahmed-body"></a>

### sim_openfoam_ahmed_body

`pp.datasets.load("sim_openfoam_ahmed_body")` · `pp.datasets.info("sim_openfoam_ahmed_body")`


![The run's own wall patch, merged over the four processors (4063 points, 3829 faces) and rendered with the library's photoreal path (`pp.viz` over Blender Cycles), coloured by the velocity magnitude of the cells that own each face at the last written time.](figures/zoo/sim_openfoam_ahmed_body.png)

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("sim_openfoam_ahmed_body")            # {split: DatasetSplit}
blocks = every["blocks"]                    # 32000 rows, 4 columns
blocks["cell_xyz_m"].shape, blocks["p"].shape

# or straight to the one split: pp.datasets.load("sim_openfoam_ahmed_body", split="blocks")
pp.datasets.info("sim_openfoam_ahmed_body").to_markdown()      # schema, provenance, verification
```

# Ahmed body at 25 m/s: a decomposed OpenFOAM run, merged

snappyHexMesh and simpleFoam on the Ahmed body at 25 m/s, decomposed over four processors: the cell centres and the p and U of each processor's subdomain, concatenated with offsets. Each block is one processor, not one case.

`sim_openfoam_ahmed_body` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/sim-openfoam-ahmed-body` @ v1.0.0 · 1 file(s), 1.6 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `blocks` | 32000 | 4 blocks, one per block: processor0 (t=150); processor1 (t=150); processor2 (t=150); processor3 (t=150) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `cell_xyz_m` | m | float64[3] | cell centres |
| `p` | m^2/s^2 | float64 | kinematic pressure |
| `U` | m/s | float64[3] | velocity |
| `offsets` | - | int64 | start row of each block |

## Provenance

OpenFOAM run kept at /Users/yanbarros/ahmed-294/runs_L0/cases/val_25.0 (processor0..processor3)

## Verification

parsed from the solver's binary fields and meshes with the library's own reader; the blocks are the processors of one run, so a reader must not treat them as independent cases

## Citation

PINNeAPPle Ahmed body work (examples/end_to_end/ahmed_body)


<a id="sim-openfoam-channel-jet"></a>

### sim_openfoam_channel_jet

`pp.datasets.load("sim_openfoam_channel_jet")` · `pp.datasets.info("sim_openfoam_channel_jet")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("sim_openfoam_channel_jet")            # {split: DatasetSplit}
blocks = every["blocks"]                    # 32000 rows, 5 columns
blocks["cell_xyz_m"].shape, blocks["alpha_liquid"].shape

# or straight to the one split: pp.datasets.load("sim_openfoam_channel_jet", split="blocks")
pp.datasets.info("sim_openfoam_channel_jet").to_markdown()      # schema, provenance, verification
```

# Channel jet: an interFoam run of liquid into a channel

interFoam (VOF) on a channel fed by an impinging liquid jet, decomposed over four processors: the cell centres and the liquid volume fraction, the velocity and p_rgh of each processor's subdomain at the last written time, concatenated with offsets. A transient run, not a converged steady state.

`sim_openfoam_channel_jet` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/sim-openfoam-channel-jet` @ v1.0.0 · 1 file(s), 1.0 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `blocks` | 32000 | 4 blocks, one per block: processor0 (t=0.2); processor1 (t=0.2); processor2 (t=0.2); processor3 (t=0.2) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `cell_xyz_m` | m | float64[3] | cell centres |
| `alpha_liquid` | - | float64 | liquid volume fraction (1 = liquid, 0 = gas) |
| `U` | m/s | float64[3] | velocity |
| `p_rgh` | m^2/s^2 | float64 | kinematic pressure minus the hydrostatic head |
| `offsets` | - | int64 | start row of each block |

## Provenance

OpenFOAM run kept at /Users/yanbarros/canal-jato-work/bal (processor0..processor3)

## Verification

parsed from the solver's ASCII fields and meshes; the case's own log.checkMesh reports 182 483 cells and 'Mesh OK', and every processor's owner and neighbour agree on the cell count

## Citation

PINNeAPPle steelmaking channel/jet work (aciaria)


<a id="sim-openfoam-cht-heat-exchanger"></a>

### sim_openfoam_cht_heat_exchanger

`pp.datasets.load("sim_openfoam_cht_heat_exchanger")` · `pp.datasets.info("sim_openfoam_cht_heat_exchanger")`


![24000 cells of the run drawn in 3-D and coloured by temperature (K). The three regions (hot, cold and the solid wall between them) are the three blocks of the split.](figures/zoo/sim_openfoam_cht_heat_exchanger.png)

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("sim_openfoam_cht_heat_exchanger")            # {split: DatasetSplit}
regions = every["regions"]                    # 24000 rows, 4 columns
regions["cell_xyz_m"].shape, regions["T"].shape

# or straight to the one split: pp.datasets.load("sim_openfoam_cht_heat_exchanger", split="regions")
pp.datasets.info("sim_openfoam_cht_heat_exchanger").to_markdown()      # schema, provenance, verification
```

# Heat exchanger: a converged conjugate heat transfer run (three regions)

chtMultiRegionFoam on a heat exchanger at its steady state (t = 3000): the cell centres and the temperature of the hot, cold and wall regions, concatenated with offsets. The wall region is the solid between them, so the set is what a conjugate-thermal twin is scored on.

`sim_openfoam_cht_heat_exchanger` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/sim-openfoam-cht-heat-exchanger` @ v1.0.0 · 1 file(s), 0.1 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `regions` | 24000 | 3 blocks, one per region: cold (t=3000); hot (t=3000); wall (t=3000) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `cell_xyz_m` | m | float64[3] | cell centres |
| `T` | K | float64 | temperature |
| `region` | - | str | which region the cell belongs to |
| `offsets` | - | int64 | start row of each region |

## Provenance

OpenFOAM run kept at /Users/yanbarros/he-mvp-run/case7

## Verification

parsed from the solver's ASCII region meshes and fields; the log ends with 'End' after 6490 s of execution and the continuity error is below 1e-10

## Citation

PINNeAPPle heat exchanger twin (Heat Exchanger Twin MVP)


<a id="sim-openfoam-naca0012-rans-ladder"></a>

### sim_openfoam_naca0012_rans_ladder

`pp.datasets.load("sim_openfoam_naca0012_rans_ladder")` · `pp.datasets.info("sim_openfoam_naca0012_rans_ladder")`


![The four cases of the grid study side by side, coloured by kinematic pressure. 4 blocks, one per case: rans-coarse_naca0012_a+0 (t=3000); rans-coarse_naca0012_a+4 (t=400); rans-fine_naca0012_a+0 (t=3000); rans-medium_naca0012_a+0 (t=3000).](figures/zoo/sim_openfoam_naca0012_rans_ladder.png)

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("sim_openfoam_naca0012_rans_ladder")            # {split: DatasetSplit}
cases = every["cases"]                    # 18378 rows, 6 columns
cases["cell_xyz_m"].shape, cases["p"].shape

# or straight to the one split: pp.datasets.load("sim_openfoam_naca0012_rans_ladder", split="cases")
pp.datasets.info("sim_openfoam_naca0012_rans_ladder").to_markdown()      # schema, provenance, verification
```

# NACA 0012 RANS: the three-mesh ladder of the airfoil surrogate's solver verification

simpleFoam k-omega SST on the NACA 0012 at Re 4e6 (alpha = 0 on coarse/medium/fine and alpha = 4 deg on coarse): cell centres and the converged p, U, k and omega. The three meshes are the grid study the airfoil surrogate's solver verification rests on; the fields are sampled to at most 10 000 cells per mesh, deterministically.

`sim_openfoam_naca0012_rans_ladder` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/sim-openfoam-naca0012-rans-ladder` @ v1.0.0 · 1 file(s), 1.0 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `cases` | 18378 | 4 blocks, one per case: rans-coarse_naca0012_a+0 (t=3000); rans-coarse_naca0012_a+4 (t=400); rans-fine_naca0012_a+0 (t=3000); rans-medium_naca0012_a+0 (t=3000) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `cell_xyz_m` | m | float64[3] | cell centres |
| `p` | m^2/s^2 | float64 | kinematic pressure |
| `U` | m/s | float64[3] | velocity |
| `k` | m^2/s^2 | float64 | turbulent kinetic energy |
| `omega` | 1/s | float64 | specific dissipation rate |
| `offsets` | - | int64 | start row of each case |

## Provenance

OpenFOAM runs kept at /Users/yanbarros/cfd-294/ladder (one directory per mesh)

## Verification

parsed from the solver's ASCII fields and mesh; every case ended with the solver's own 'End' after 3000 iterations (the coarse alpha = 4 case after 400), and the residual and continuity lines are in each case's log.simpleFoam

## Citation

pinnapple airfoil campaign (examples/handoff_cases/airfoil_ld)


<a id="sim-opm-spe10-model1"></a>

### sim_opm_spe10_model1

`pp.datasets.load("sim_opm_spe10_model1")` · `pp.datasets.info("sim_opm_spe10_model1")`


![The run's own summary vectors over 720 report steps: field oil production rate and well bottom-hole pressure, parsed from the `.RSM` OPM Flow wrote.](figures/zoo/sim_opm_spe10_model1.png)

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("sim_opm_spe10_model1")            # {split: DatasetSplit}
summary = every["summary"]                    # 720 rows, 10 columns
summary["time"].shape, summary["years"].shape

# or straight to the one split: pp.datasets.load("sim_opm_spe10_model1", split="summary")
pp.datasets.info("sim_opm_spe10_model1").to_markdown()      # schema, provenance, verification
```

# SPE10 Model 1 under OPM Flow: the run's summary report

The summary vectors OPM Flow wrote for SPE10 Model 1 (production forecast, 720 report steps): TIME, YEARS, FGIR, FGIT, FGPR, FGPT, FOPR, FOPT, FPR, WBHP. Parsed from the run's .RSM report; the full case (4.4 GB of EGRID/INIT/UNRST/UNSMRY) stays on the machine that ran it.

`sim_opm_spe10_model1` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/sim-opm-spe10-model1` @ v1.0.0 · 1 file(s), 0.0 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `summary` | 720 | one row per report step |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `time` | - | float64 | summary vector TIME |
| `years` | - | float64 | summary vector YEARS |
| `fgir` | - | float64 | summary vector FGIR |
| `fgit` | - | float64 | summary vector FGIT |
| `fgpr` | - | float64 | summary vector FGPR |
| `fgpt` | - | float64 | summary vector FGPT |
| `fopr` | - | float64 | summary vector FOPR |
| `fopt` | - | float64 | summary vector FOPT |
| `fpr` | - | float64 | summary vector FPR |
| `wbhp` | - | float64 | summary vector WBHP |

## Provenance

OPM Flow run kept at /Users/yanbarros/simr-data/runs/spe10_cp

## Verification

the .RSM is the solver's own report: 720 rows x 10 vectors, parsed by column with the header's own names

## Citation

SPE10 comparative solution project, Model 1


<a id="sim-su2-naca0012-euler"></a>

### sim_su2_naca0012_euler

`pp.datasets.load("sim_su2_naca0012_euler")` · `pp.datasets.info("sim_su2_naca0012_euler")`


![Density along the airfoil surface and the solver's own convergence: RMS residual of ρ (falling over 3000 inner iterations) against CL, ending at CL = 0.2723, CD = 0.00143.](figures/zoo/sim_su2_naca0012_euler.png)

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("sim_su2_naca0012_euler")            # {split: DatasetSplit}
surface = every["surface"]                    # 200 rows, 14 columns
surface["x"].shape, surface["y"].shape

# splits: surface (200), history (3000), meta (1)
pp.datasets.info("sim_su2_naca0012_euler").to_markdown()      # schema, provenance, verification
```

# NACA 0012 in Euler flow: SU2 surface distribution and convergence

SU2 Euler solution of the NACA 0012 at M = 0.5, alpha = 2 deg: the surface distribution (density, momentum, energy at every surface point) and the convergence history of the inner iterations, ending at CL = 0.272349, CD = 0.001428.

`sim_su2_naca0012_euler` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/sim-su2-naca0012-euler` @ v1.0.0 · 1 file(s), 0.1 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `surface` | 200 | surface points of the airfoil |
| `history` | 3000 | inner iterations of the solver |
| `meta` | 1 | what the run solved and the coefficients it ended at |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `x` | m | float64 | surface x |
| `y` | m | float64 | surface y |
| `density` | kg/m^3 | float64 | density at the surface point |
| `momentum_x` | kg/(m^2 s) | float64 | x momentum |
| `momentum_y` | kg/(m^2 s) | float64 | y momentum |
| `energy` | J/m^3 | float64 | total energy per volume |
| `inner_iter` | - | float64 | inner iteration |
| `rms_rho` | - | float64 | RMS residual of density |
| `cl` | - | float64 | lift coefficient per iteration |
| `cd` | - | float64 | drag coefficient per iteration |
| `mach` | - | float64 | free-stream Mach number |
| `aoa_deg` | deg | float64 | angle of attack |
| `cl_final` | - | float64 | lift coefficient at the last iteration |
| `cd_final` | - | float64 | drag coefficient at the last iteration |

## Provenance

SU2 run kept at /Users/yanbarros/su2/caso (case file naca0012_euler.cfg, mesh mesh_NACA0012_inv.su2)

## Verification

the run reached 3000 inner iterations; CL and CD are the last history row, read from history.csv, not retyped

## Citation

SU2 tutorial case (NACA 0012 inviscid), SU2 v8 series


<a id="single-wheel-tests"></a>

### single_wheel_tests

`pp.datasets.load("single_wheel_tests")` · `pp.datasets.info("single_wheel_tests")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("single_wheel_tests")            # {split: DatasetSplit}
all = every["all"]                    # 27 rows, 12 columns
all["dataset"].shape, all["drawbar_pull_N"].shape

# or straight to the one split: pp.datasets.load("single_wheel_tests", split="all")
pp.datasets.info("single_wheel_tests").to_markdown()      # schema, provenance, verification
```

# Published single-wheel testbed points (drawbar pull, sinkage, torque vs slip)

Experimental single-wheel tests digitised from figures of Ding et al. (2011), Wang & Han (2016) and Hurrell et al. (2025) by RoverDevKit (status 'digitised_approx': third-party readings of the figures, not the original data tables). Use for validation of terramechanics models, not for training.

`single_wheel_tests` v1.0.0 · licence mit · Hub `PINNeAPPle-Labs/single-wheel-tests` @ v1.0.0.post1 · 1 file(s), 0.0 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `all` | 27 | every point (validation only) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `dataset` | - | <U11 | source publication key |
| `drawbar_pull_N` | N | float64 | measured drawbar pull |
| `grouser_count` | - | float64 | number of grousers |
| `grouser_height_m` | m | float64 | grouser height |
| `load_N` | N | float64 | vertical load |
| `radius_m` | m | float64 | wheel radius |
| `sinkage_m` | m | float64 | measured sinkage (NaN = not reported) |
| `slip` | - | float64 | slip ratio |
| `soil` | - | <U17 | soil name (pinneapple terramechanics database) |
| `torque_Nm` | N m | float64 | measured driving torque (NaN = not reported) |
| `wheel` | - | <U9 | wheel variant |
| `width_m` | m | float64 | wheel width |

## Provenance

RoverDevKit, data/validation/single_wheel_experiments.csv, commit ec0b198f01bca4c8ce2892577e72e9c9c65914b5 (MIT, Copyright (c) 2026 Coordinated Autonomous Systems Lab, Duke University); copy in pinneapple_simulation/terramechanics/data/single_wheel_tests.csv

## Verification

Public experimental data; digitisation uncertainty not quantified by the source.

## Physics audit (WARN)

Generated by `pp.datasets.audit` (`pinneapple_data.audit`).

| Check | Status | Result |
|---|---|---|
| finite | warn | missing values (NaN) in all/torque_Nm (5, documented) |
| physics | not-applicable | no PDE stated for this dataset |
| diversity.duplicates | not-applicable | no 'train' split |
| leakage | not-applicable | needs both 'train' and 'test' splits |
| units | pass | 12 column units parse |

## Citation

Ding L. et al. (2011) J. Terramechanics 48(1):27-45; Wang & Han (2016) J. Korean Geotech. Soc. 32(11):97-108; Hurrell et al. (2025) Space Sci. Rev. 221:37; digitised by RoverDevKit (MIT).


<a id="thermal-channel-cfd"></a>

### thermal_channel_cfd

`pp.datasets.load("thermal_channel_cfd")` · `pp.datasets.info("thermal_channel_cfd")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("thermal_channel_cfd")            # {split: DatasetSplit}
train = every["train"]                    # 48 rows, 13 columns
train["Q"].shape, train["Q_fine"].shape

# splits: train (48), val (8), test_same_family (12), test_unseen_sinusoid (8), test_unseen_edge_steps (6)
pp.datasets.info("thermal_channel_cfd").to_markdown()      # schema, provenance, verification
```

# Actuated heated-channel CFD, 2-D incompressible flow + heat (82 trajectories, 128 x 32, 101 snapshots)

Non-dimensional channel [0, 10] x [0, 1], Re 100, Pr 0.71: parabolic inlet with time-varying mean velocity U(t) in [0.6, 1.4] and inlet temperature 0, no-slip walls, adiabatic except a heater on the bottom wall at x in [2, 4] with flux -dT/dy = Q(t) in [0, 2], zero-gradient outlet. After a 15-unit warm-up each trajectory records u, v, p, T on the 128 x 32 cell centres every 0.4 time units over 40 units (101 snapshots), with the actuators and the quantities of interest (bulk outlet temperature, maximum temperature, pressure drop, heat in / out, stored energy). Training actuation is random holds, steps and ramps; two test splits use families never seen in training (chirped sinusoids, steps between the range edges), for digital-twin and forecasting models. Cell centres and all solver settings are in meta.json; fields[:, k] is the state at t = 0.4 k.

`thermal_channel_cfd` v1.0.0 · licence cc-by-4.0 · Hub `PINNeAPPle-Labs/thermal-channel-cfd` @ v1.0.0.post1 · 8 file(s), 360.3 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 48 | 48 trajectories (random steps and ramps) |
| `val` | 8 | 8 trajectories (same family) |
| `test_same_family` | 12 | 12 trajectories (same family, held-out seeds) |
| `test_unseen_sinusoid` | 8 | 8 trajectories (chirped sinusoids, unseen family) |
| `test_unseen_edge_steps` | 6 | 6 trajectories (steps between range edges, unseen family) |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `Q` | - | float32[101] | heater flux at the record times |
| `Q_fine` | - | float32[401] | heater flux every 0.1 time units (401 values) |
| `U` | - | float32[101] | inlet mean velocity at the record times |
| `U_fine` | - | float32[401] | inlet mean velocity every 0.1 time units (401 values) |
| `family` | - | <U18 | actuation family |
| `fields` | - | float32[101, 4, 128, 32] | u, v, p, T on the 128 x 32 cell centres at the 101 record times (trajectory x time x 4 x 128 x 32) |
| `qoi_T_max` | - | float32[101] | maximum temperature, heater wall included |
| `qoi_T_out` | - | float32[101] | bulk (flow-weighted) outlet temperature |
| `qoi_dp` | - | float32[101] | inlet-to-outlet pressure drop |
| `qoi_energy` | - | float32[101] | thermal energy stored in the channel |
| `qoi_heat_in` | - | float32[101] | heat input rate of the heater |
| `qoi_heat_out` | - | float32[101] | advected heat outflow rate at the outlet |
| `seed` | - | int64 | actuation seed |

## Provenance

python scripts/zoo/thermal_channel_data.py generate --out DIR; recipe of PINNeAPPle-Benchmark experiment 05 (Apache-2.0) on pinneapple_simulation.numerical_solvers.thermal_channel_2d (staggered MAC grid, Chorin projection, dt 0.01), seeds per trajectory in pinneapple_simulation.numerical_solvers.thermal_channel_datasets.PLAN

## Verification

Solver checks (python scripts/zoo/thermal_channel_data.py verify, pinneapple_simulation.numerical_solvers.thermal_channel_datasets.verify): plane Poiseuille flow, max error of the velocity profile 4.8e-3 / 1.3e-3 / 3.5e-4 on 64 x 16 / 128 x 32 (the dataset grid) / 256 x 64 (second order), dp/dx within 1.2 % of -12/Re, max divergence 1e-7; fully developed Nusselt number for one wall at uniform flux and one adiabatic, 5.392 / 5.388 vs 5.385 exact (Shah & London 1978), global energy imbalance 2.7e-8. Three-grid study of an actuated run (64 x 16, 128 x 32, 256 x 64, dt halved with h): GCI of the dataset grid 3.7 % for the bulk outlet temperature (oscillatory convergence, observed order 1.3), 1.1 % for the maximum temperature (order 2.3), 1.3 % for the pressure drop (order 1.3). In every trajectory the change of stored energy matches the trapezoidal integral of the recorded heat in - out to 0.3 % (median, smooth actuation) and at most 4 % (steps, limited by the 0.4 sampling of the actuators). All fields finite; float32 storage.

Split rule: fixed seeds per split (train 0-47, val 1000-1007, test_same_family 2000-2011, test_unseen_sinusoid 3000-3007, test_unseen_edge_steps 4000-4005)

## Citation

PINNeAPPle-Benchmark experiment 05 (actuated heated channel). Data generated with PINNeAPPle (pinneapple_simulation.numerical_solvers.thermal_channel_2d); PINNeAPPle, Zenodo DOI 10.5281/zenodo.23343062.


<a id="zhu-solidification-1d-reference"></a>

### zhu_solidification_1d_reference

`pp.datasets.load("zhu_solidification_1d_reference")` · `pp.datasets.info("zhu_solidification_1d_reference")`

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("zhu_solidification_1d_reference")            # {split: DatasetSplit}
heldout = every["heldout"]                    # 1501 rows, 2 columns
heldout["eta"].shape, heldout["temperature_k"].shape

# or straight to the one split: pp.datasets.load("zhu_solidification_1d_reference", split="heldout")
pp.datasets.info("zhu_solidification_1d_reference").to_markdown()      # schema, provenance, verification
```

# 1-D solidification: the sharp-interface similarity solution

The independent reference of the Zhu/NIST study's 1-D case: the similarity field of the three regions (solid, solidifying, liquid) from scalar root finding on the flux balance, on eta = x/(0.01 sqrt(t)) in [-8, 8].

`zhu_solidification_1d_reference` v1.0.0 · licence apache-2.0 · Hub `PINNeAPPle-Labs/zhu-solidification-1d-reference` @ v1.0.0 · 1 file(s), 0.0 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `heldout` | 1501 | one reference curve (1501 points), never used in training |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `eta` | - | float64 | similarity coordinate |
| `temperature_k` | K | float64 | reference temperature |

## Provenance

benchmarks/industrial/zhu_am_bench_2018/solidification_1d.py::reference

## Verification

root finding converged to a flux residual of -4.97e-14; the front coefficient 0.007095290 m/sqrt(s) matches the paper's 0.007095 to 5e-6 relative

## Citation

Zhu et al., Comput Mech (2020) doi:10.1007/s00466-020-01952-9, §4.1

---

## Native research campaigns (experimental only)

Original checkpoints and native labels are bundled or retrieved by verified immutable raw parts. The PDF is the previous snapshot; this Markdown includes newly added campaigns.

### campaign_academic_lane_emden

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_academic_lane_emden')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_academic_lane_emden'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_academic_lane_emden

Actual original native research checkpoint, unqualified for deployment.

**Task:** Academic dimensionless Lane–Emden regular centre

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `theta` | dimensionless |  |
| `phi` | dimensionless |  |
| `mass_integral` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'radius': [1.3, 2.2]}
- `operating`: {'n': [0.0, 5.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 3, "n_params": 2, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.17829941412435574 |
| locked/relative_l2 | 0.3621705163024934 |

## Cost
- trainable_parameters: 29852
- wall_time_s: 1.224

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_academic_lane_emden_data
- source_commit: 0947e9e0877be52554440d615952d3c4748ec6cf
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3902
- runtime_commit: 2e75ee5
- checkpoint_sha256: 420065b35a71a7081e2b3a2c1e65d3974da6fa5610341f9364dce9b19eed76cb
- dataset_manifest_sha256: fb0fd86d576f2e3473216ebe2770718740e710778bb707175cf1c5cec0021c8f
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'academic_lane_emden', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3902
```

### campaign_civil_cavity_openfoam

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_cavity_openfoam')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_cavity_openfoam'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_cavity_openfoam

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil 3D lid-driven cavity transient OpenFOAM

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux_m_s` | m/s |  |
| `uy_m_s` | m/s |  |
| `uz_m_s` | m/s |  |
| `kinematic_pressure_m2_s2` | m^2/s^2 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [0.7, 1.0], 'width_m': [0.7, 1.0], 'height_m': [0.7, 1.0]}
- `operating`: {'lid_speed_m_s': [0.05, 0.1], 'reynolds': [20.0, 60.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.5195147568104719 |
| locked/relative_l2 | 0.558698471990316 |

## Cost
- trainable_parameters: 30080
- wall_time_s: 11.228

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_cavity_openfoam_data
- source_commit: 790976346a16743de2e6e4ca0b979c26572a5c46
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3904
- runtime_commit: 7909763
- checkpoint_sha256: 532257896d34cf3533558e55457d5b7c286354ef0c1337c2936f1bdab1c8bf71
- dataset_manifest_sha256: 98effc32eed5cd5dfa8d479829059253fd7620a476ca7387ca058f1c20a4a7f9
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912'}, 'argv': ['--case', 'civil_cavity_openfoam', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3904
```

### campaign_civil_phasefield_tensile_coupon

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_phasefield_tensile_coupon')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_civil_phasefield_tensile_coupon'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_phasefield_tensile_coupon

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil laboratory diffuse material coupon

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux_m` | m |  |
| `uy_m` | m |  |
| `damage` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.1, 0.14], 'height': [0.2, 0.28]}
- `operating`: {'E': [25000000000.0, 35000000000.0], 'nu': [0.1, 0.24], 'Gc': [450.0, 650.0], 'l0': [0.02, 0.028], 'strain': [0.00025, 0.00035]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 3, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.6274479792496862 |
| locked/relative_l2 | 0.17399886913116525 |

## Cost
- trainable_parameters: 65172
- wall_time_s: 3.359

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_phasefield_tensile_coupon_data
- source_commit: 6296c23761e8c6b622303070f8136becb5519bdf
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3908
- runtime_commit: 0b13acc
- checkpoint_sha256: 1ab326f284b0683c92e54dbbe583163ebb2015c910ef27e1932f1c3153586fbc
- dataset_manifest_sha256: 7367b63c548977989e76d3744b1d34ad6402fd79e86bf0784887d002c6bcb31b
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3908
```

### campaign_civil_water_distribution_eps

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_water_distribution_eps')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_civil_water_distribution_eps'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_water_distribution_eps

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil looped water district with tank and dual supplies

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_head_m` | m |  |
| `minimum_pressure_head_m` | m |  |
| `delivered_demand_fraction` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'spacing_x_m': [280.0, 420.0], 'spacing_y_m': [220.0, 360.0], 'elevation_span_m': [5.0, 12.0], 'trunk_diameter_m': [0.21, 0.28], 'lateral_diameter_m': [0.14, 0.2], 'tank_area_m2': [500.0, 850.0]}
- `operating`: {'friction_factor': [0.018, 0.03], 'demand_factor': [0.85, 1.15], 'primary_head_m': [36.0, 41.0], 'backup_head_m': [50.0, 56.0], 'pump_shutoff_head_m': [25.0, 31.0], 'pump_curve_s2_m5': [4200.0, 5200.0], 'initial_tank_head_m': [52.0, 57.0], 'service_head_m': [23.0, 28.0], 'valve_extra_k': [3.0, 9.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 3, "n_params": 15, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.106933509900959 |
| locked/relative_l2 | 0.09593753903118064 |

## Cost
- trainable_parameters: 65556
- wall_time_s: 3.003

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_water_distribution_eps_data
- source_commit: c21ffed9afd8be5390513472e13c2fceeaf6db67
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3839
- runtime_commit: 0418389
- checkpoint_sha256: dca35a4efd6c9b56e162982b49d3f808f5b6d63c2310991510e22f002039eb27
- dataset_manifest_sha256: 667098d8314b37bec0dc918e73e5ad75abd28527cd12400cd4b451b2f4e30e21
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_water_distribution_eps', '--out', '../campaign', '--geometries', '10', '--conditions', '2', '--epochs', '80', '--width', '48', '--code', '24', '--attention-layers', '2', '--ensemble-heads', '4', '--holdout-fraction', '.3', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3839
```

### campaign_fredholm_unit_exp

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_fredholm_unit_exp')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_fredholm_unit_exp'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_fredholm_unit_exp

Actual original native research checkpoint, unqualified for deployment.

**Task:** Academic constant-kernel Fredholm exponential Nyström integral

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `scalar` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.85, 1.12], 'amplitude': [0.8, 1.3], 'exponent': [0.65, 1.35]}
- `operating`: {'lam': [-1.4, 0.65], 'perturbation': [-0.08, 0.08]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.14418466708481284 |
| locked/relative_l2 | 0.13180066971298635 |

## Cost
- trainable_parameters: 29684
- wall_time_s: 1.311

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_fredholm_unit_exp_data
- source_commit: 3568c6e2eecef7d0f947055ddcc431470b8790f3
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3898
- runtime_commit: d426eb0
- checkpoint_sha256: 8f45bfbb8efe11f1dc85a6e2e4e2d55dc52243772c71abdea8a237afe602328d
- dataset_manifest_sha256: 4f1c9002f28df8d80dac13be3899f16a3166684fd22c4adf66f2f6eacb5154cd
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'fredholm_unit_exp', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3898
```

### campaign_iron_reduction_shaft

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_iron_reduction_shaft')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_iron_reduction_shaft'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_iron_reduction_shaft

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil iron reduction shaft: cross-section-averaged transient fields

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `gas_temperature_k` | K |  |
| `solid_temperature_k` | K |  |
| `h2_mole_fraction` | 1 |  |
| `h2o_mole_fraction` | 1 |  |
| `co_mole_fraction` | 1 |  |
| `co2_mole_fraction` | 1 |  |
| `n2_mole_fraction` | 1 |  |
| `oxygen_removal_fraction` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'radius_m': [1.0, 1.5], 'length_m': [5.0, 8.0]}
- `operating`: {'gas_bulk_flow_m3_s': [2.0, 4.0], 'solid_speed_m_s': [0.0006, 0.0014], 'gas_inlet_k': [1090.0, 1250.0], 'solid_inlet_k': [740.0, 820.0], 'feed_h2': [0.35, 0.6], 'feed_co': [0.15, 0.25], 'duration_s': [600.0, 1000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 8, "n_params": 9, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 16, "code": 8, "n_heads": 2, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.9830048927183775 |
| locked/relative_l2 | 0.9842885286890958 |

## Cost
- trainable_parameters: 17800
- wall_time_s: 0.697

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_iron_reduction_shaft_data
- source_commit: fcca8667b6b21f3cb0f0a9f611a922f5c005bac6
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3795
- runtime_commit: a470e56
- checkpoint_sha256: 206d8b6fc70ed7928406583f0c53af42e0cebaab3f89a0a93bbb85084ef68743
- dataset_manifest_sha256: 4040fb6de593c0c8803dbccfbb4c1b93a910f78902b40a84a16ef28597820170
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'iron_reduction_shaft', '--profile', 'smoke', '--out', '../smoke-final', '--geometries', '6', '--conditions', '1', '--epochs', '2', '--width', '16', '--code', '8', '--ensemble-heads', '2']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002', 'custom-0000005']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 3, 'validation': 1, 'locked': 2}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3795
```

### campaign_reservoir_history_match_fv

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_reservoir_history_match_fv')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_reservoir_history_match_fv'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_reservoir_history_match_fv

Actual original native research checkpoint, unqualified for deployment.

**Task:** Heterogeneous 2-D two-phase reference for history matching

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `overpressure_pa` | Pa |  |
| `water_saturation` | fraction |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [260.0, 340.0], 'width_m': [150.0, 210.0], 'thickness_m': [7.0, 9.0]}
- `operating`: {'rate_m3_s': [0.018, 0.026], 'base_permeability_scale': [0.7, 2.0], 'channel_contrast': [1.5, 7.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.658371007989288 |
| locked/relative_l2 | 0.5108996866228018 |

## Cost
- trainable_parameters: 23204
- wall_time_s: 0.664

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_reservoir_history_match_fv_data
- source_commit: c84c6c8b713ced1d0db0a8ad55a8619d33e58751
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3805
- runtime_commit: ee5aba1
- checkpoint_sha256: fd78fa40d632869edb0343e1226be7330b522355a848d935f7297716f0544a6a
- dataset_manifest_sha256: 986ac608b2c1d711fc9ef9f865d5dd59c6e243abb6218104ead3a7da06ad79e9
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'reservoir_history_match_fv', '--profile', 'smoke', '--out', '../smoke', '--geometries', '6', '--conditions', '1', '--epochs', '20', '--width', '24', '--code', '12', '--ensemble-heads', '4']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002', 'custom-0000005']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 3, 'validation': 1, 'locked': 2}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3805
```

### campaign_steel_footbridge_frame

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_steel_footbridge_frame')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_steel_footbridge_frame'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_steel_footbridge_frame

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil steel pedestrian bridge twin-girder frame

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `downward_deflection_m` | m |  |
| `vertical_mode_amplitude` | 1 |  |
| `vertical_frequency_hz` | Hz |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'span_m': [18.0, 28.0], 'deck_width_m': [2.4, 2.9], 'girder_spacing_m': [1.7, 2.1], 'girder_height_m': [0.75, 1.05], 'girder_flange_width_m': [0.25, 0.34], 'girder_flange_thickness_m': [0.018, 0.026], 'girder_web_thickness_m': [0.01, 0.015], 'cross_height_m': [0.28, 0.37]}
- `operating`: {'deck_mass_kg_m2': [200.0, 270.0], 'pedestrian_pressure_pa': [1000.0, 2200.0], 'load_imbalance': [0.02, 0.15], 'young_pa': [195000000000.0, 215000000000.0], 'density_kg_m3': [7750.0, 7900.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 3, "n_params": 13, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.06538864626822662 |
| locked/relative_l2 | 0.14212892378515626 |

## Cost
- trainable_parameters: 65460
- wall_time_s: 3.04

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_steel_footbridge_frame_data
- source_commit: 62d9b50315974cbe2c8d046db944f3a244687476
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3842
- runtime_commit: ff42c11
- checkpoint_sha256: 6d2539eae2639bb40bf04b898d11b63cbf4529b72a5ae34cb54ea678fd01697c
- dataset_manifest_sha256: 3e4ee2156fea2f7af67fb92908acd6e22e52ffb067273040775c990447c45d84
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'steel_footbridge_frame', '--out', '../campaign', '--geometries', '10', '--conditions', '2', '--epochs', '80', '--width', '48', '--code', '24', '--attention-layers', '2', '--ensemble-heads', '4', '--holdout-fraction', '.3', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3842
```

### campaign_volterra_unit_exp

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_volterra_unit_exp')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_volterra_unit_exp'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_volterra_unit_exp

Actual original native research checkpoint, unqualified for deployment.

**Task:** Academic causal Volterra exponential Nyström integral

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `scalar` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.85, 1.12], 'amplitude': [0.8, 1.3], 'exponent': [0.65, 1.35]}
- `operating`: {'lam': [-1.4, 1.8], 'perturbation': [-0.15, 0.15]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.13650181681155896 |
| locked/relative_l2 | 0.1261917220582955 |

## Cost
- trainable_parameters: 29684
- wall_time_s: 1.302

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_volterra_unit_exp_data
- source_commit: 04d9488a6f50aca9d8ba6f27221f105c20b574b4
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3900
- runtime_commit: b1f432c
- checkpoint_sha256: 2c022247eeca158e1f4c519c9a4066d7a2c04aa6c0f8b61e4a05579d04a2f38a
- dataset_manifest_sha256: d131a633828d61e435e9c05536216a33f25b74b3a80e2f49ac654368fda50c09
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'volterra_unit_exp', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3900
```

### external_jax_poisson_pinn

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("external_jax_poisson_pinn")           # weights checked against the manifest's SHA-256
out = model.predict({"x": 0.000925187})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("external_jax_poisson_pinn").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# external_jax_poisson_pinn

Original externally trained synthetic research checkpoint. Not approved for production.

**Task:** Dimensionless manufactured one-dimensional Poisson PINN trained in JAX

## Inputs

| Name | Unit | Description |
|---|---|---|
| `x` | 1 |  |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `u` | 1 |  |

## Validity range

- `x`: [0, 1]

## Known limitations

- Synthetic manufactured problem, not experimental validation or production approval.
- Only in-domain analytic-reference UQ; no OOD guarantees.
- Inference-only archived research adapter; original trainer is included.

## Architecture
- `Standalone 1-32-32-1 float64 tanh MLP` — `{"layers": [1, 32, 32, 1], "dtype": "float64", "input_transform": "2*x-1", "original_verification": {"research_verdict": "APPROVED (native manufactured-case grade only)", "external_status": "PASS", "external_coverage": 0.8}, "inference_backend": "NumPy float64 operations on original JAX parameters", "adapter": "external_jax_poisson_pinn"}`

## Physics

## Validation
Reference: 401 shifted analytic locked locations; generated by original external JAX example.

| Metric | Value |
|---|---|
| locked/relative_l2 | 5.685936678546581e-05 |
| locked/rmse | 4.0205643827976025e-05 |

## Cost
- trainable_parameters: 1153

## Trust
Decision: **REVIEW** · score 1.00 · coverage 25%

- Synthetic result only; independent experimental qualification not run.

## Training data

- dataset: external_jax_poisson_pinn_data
- source_archive_sha256: d8c872889fa56939ad038e166b40b1993c501da0ea37bb9c6702a351a586b825
- original_checkpoint_sha256: a912adc05ff021e141096ed32333b440afd33f5828c4a3b8771fead09ccc22cf
- source_training_sha256: 489e1d72632cd2820345f4b2c1c1f40e2dc8bf8f41c6d5e417dc9ee709149bde
- original_verification: {'research_verdict': 'APPROVED (native manufactured-case grade only)', 'external_status': 'PASS', 'external_coverage': 0.8}
- original_veriphysics_result: PASS
- uq_calibration_observed: {'alpha': 0.1, 'target_coverage': 0.9, 'q': 7.602317121102597e-05, 'normalized': False, 'n_cal': 256, 'n_test': 1024, 'coverage': 0.9248046875, 'coverage_ci': [0.9070175326077754, 0.9394165088816628], 'ci_level': 0.95, 'meets_target': True, 'mean_width': 0.00015204634242205195, 'median_width': 0.00015204634242205195, 'reliability': [{'nominal': 0.5, 'coverage': 0.50390625, 'coverage_ci': [0.4733254243892511, 0.5344578771416864]}, {'nominal': 0.7, 'coverage': 0.7275390625, 'coverage_ci': [0.6994568053464797, 0.7539205088306217]}, {'nominal': 0.8, 'coverage': 0.826171875, 'coverage_ci': [0.8017532317222641, 0.8481524461110056]}, {'nominal': 0.9, 'coverage': 0.9248046875, 'coverage_ci': [0.9070175326077754, 0.9394165088816628]}, {'nominal': 0.95, 'coverage': 0.966796875, 'coverage_ci': [0.9539609698563387, 0.9761435630906761]}], 'groups': [{'group': '[0.00119, 0.1943]', 'n': 205, 'coverage': 1.0, 'coverage_ci': [0.9816058610086978, 0.9999999999999999], 'mean_width': 0.00015204634242205195, 'by': 'x'}, {'group': '[0.1943, 0.3836]', 'n': 205, 'coverage': 1.0, 'coverage_ci': [0.9816058610086978, 0.9999999999999999], 'mean_width': 0.00015204634242205195, 'by': 'x'}, {'group': '[0.3836, 0.5882]', 'n': 204, 'coverage': 1.0, 'coverage_ci': [0.981517360191317, 1.0], 'mean_width': 0.00015204634242205195, 'by': 'x'}, {'group': '[0.5882, 0.7906]', 'n': 205, 'coverage': 0.9317073170731708, 'coverage_ci': [0.8886458618419895, 0.95888700351674], 'mean_width': 0.00015204634242205195, 'by': 'x'}, {'group': '[0.7906, 0.9995]', 'n': 205, 'coverage': 0.6926829268292682, 'coverage_ci': [0.6264634759638725, 0.751813904619967], 'mean_width': 0.00015204634242205195, 'by': 'x'}], 'sampling_scope': 'Independent iid U(0,1) calibration seed 2027 and test seed 2028; conditional on fixed trained model; exchangeability assumed. No experimental noise or OOD qualification.'}
- catalogue_maturity: REVIEW

License: apache-2.0

## Citation
(none provided)

### external_torch_poisson_deeponet

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("external_torch_poisson_deeponet")           # weights checked against the manifest's SHA-256
out = model.predict({
    "sensor_1": -0.40198,
    "sensor_2": -0.540689,
    "sensor_3": -0.303094,
    "sensor_4": 0.217714,
    "sensor_5": 0.789202,
    "sensor_6": 1.17467,
    "sensor_7": 1.24529,
    "sensor_8": 1.0077,
    "sensor_9": 0.554976,
    "x": 0,
})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("external_torch_poisson_deeponet").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# external_torch_poisson_deeponet

Original externally trained synthetic research checkpoint. Not approved for production.

**Task:** Dimensionless manufactured one-dimensional Poisson solution operator

## Inputs

| Name | Unit | Description |
|---|---|---|
| `sensor_1` | 1 | forcing at x=0.1 |
| `sensor_2` | 1 | forcing at x=0.2 |
| `sensor_3` | 1 | forcing at x=0.3 |
| `sensor_4` | 1 | forcing at x=0.4 |
| `sensor_5` | 1 | forcing at x=0.5 |
| `sensor_6` | 1 | forcing at x=0.6 |
| `sensor_7` | 1 | forcing at x=0.7 |
| `sensor_8` | 1 | forcing at x=0.8 |
| `sensor_9` | 1 | forcing at x=0.9 |
| `x` | 1 |  |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `u` | 1 |  |

## Validity range

- `sensor_1`: [-3, 3]
- `sensor_2`: [-3, 3]
- `sensor_3`: [-3, 3]
- `sensor_4`: [-3, 3]
- `sensor_5`: [-3, 3]
- `sensor_6`: [-3, 3]
- `sensor_7`: [-3, 3]
- `sensor_8`: [-3, 3]
- `sensor_9`: [-3, 3]
- `x`: [0, 1]
- `forcing_family`: three sine modes with coefficients in [-1,1]; not arbitrary forcing

## Known limitations

- Synthetic manufactured problem, not experimental validation or production approval.
- Only in-domain analytic-reference UQ; no OOD guarantees.
- Inference-only archived research adapter; original trainer is included.

## Architecture
- `Standalone PyTorch DeepONet, branch and trunk 2 hidden tanh layers, width 48, 24 latent channels, bias and hard Dirichlet transform` — `{"n_sensors": 9, "width": 48, "latent": 24, "dtype": "float64", "boundary_transform": "4*x*(1-x)/pi**2", "original_verification": {"research_verdict": "REJECT", "external_status": "fail", "grade_function_decisions": {"REJECT": 48}, "external_coverage": 0.7}, "adapter": "external_torch_poisson_deeponet"}`

## Physics

## Validation
Reference: Manufactured independent analytic forcing functions; native locked grade 48/48 REJECT.

| Metric | Value |
|---|---|
| locked/relative_l2 | 0.026672521985014096 |
| locked/rmse | 0.0011136814114717552 |

## Cost
- trainable_parameters: 7633
- wall_time_s: 0.8448160949999419
- epochs: 320

## Trust
Decision: **REJECT** · score 0.00 · coverage 25%

- Synthetic result only; independent experimental qualification not run.

Published despite REJECT: Archived for research reproduction only; original REJECT is preserved. Not a production approval.

## Training data

- dataset: external_torch_poisson_deeponet_data
- source_archive_sha256: 70177af8b2939582dd7794d2b9b144fd8cc977885ae06a4f0ad0a3757376fe3e
- original_checkpoint_sha256: e9112e58dfa907fa290898bc096e86cc81a5b47164508d4952707090677e5950
- source_training_sha256: 8268f3bd6d2c63bd1b60832fce3d82076219fae91371eb016bcf97a8319732c9
- original_verification: {'research_verdict': 'REJECT', 'external_status': 'fail', 'grade_function_decisions': {'REJECT': 48}, 'external_coverage': 0.7}
- original_veriphysics_result: REJECT
- uq_calibration_observed: {'method': 'PINNeAPPle group-level split conformal max absolute error', 'alpha': 0.1, 'target_nominal': 0.9, 'calibration_groups': 40, 'locked_groups': 48, 'finite_sample_quantile_rank_admissible': True, 'order_statistic_rank': 37, 'half_width': 0.00345281675548071, 'full_width': 0.00690563351096142, 'unit': '1', 'locked_group_grid_covered': 47, 'locked_group_simultaneous_grid_coverage': 0.9791666666666666, 'wilson_95_interval_for_observed_group_coverage': [0.8910078200474814, 0.9963128890224893], 'locked_pointwise_grid_coverage': 0.9993540051679587, 'limitations': 'Same exchangeable manufactured distribution and fixed 129-point grid; not continuous-domain or OOD coverage, no certainty about realized nominal coverage on 48 groups.'}
- catalogue_maturity: REJECT

License: apache-2.0

## Citation
(none provided)

### external_torch_poisson_pinn

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load("external_torch_poisson_pinn")           # weights checked against the manifest's SHA-256
out = model.predict({"x": 0.00194553})

# the design above is a case the release ships; the answer is the one the card was measured on
pp.zoo.info("external_torch_poisson_pinn").to_markdown()          # inputs, range, metrics, limitations
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# external_torch_poisson_pinn

Original externally trained synthetic research checkpoint. Not approved for production.

**Task:** Dimensionless manufactured one-dimensional Poisson PINN trained in PyTorch

## Inputs

| Name | Unit | Description |
|---|---|---|
| `x` | 1 |  |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `u` | 1 |  |

## Validity range

- `x`: [0, 1]

## Known limitations

- Synthetic manufactured problem, not experimental validation or production approval.
- Only in-domain analytic-reference UQ; no OOD guarantees.
- Inference-only archived research adapter; original trainer is included.

## Architecture
- `Standalone 1-32-32-1 float64 tanh MLP` — `{"layers": [1, 32, 32, 1], "dtype": "float64", "original_verification": {"research_verdict": "external PASS (80% measured coverage); no native model grade claimed", "external_status": "pass", "external_coverage": 0.8}, "adapter": "external_torch_poisson_pinn"}`

## Physics

## Validation
Reference: 257 deterministic independent midpoint analytic references; original external PyTorch example.

| Metric | Value |
|---|---|
| locked/relative_l2 | 1.6400239778900655e-05 |
| locked/rmse | 1.159672076074602e-05 |

## Cost
- trainable_parameters: 1153
- wall_time_s: 2.0606638900000007

## Trust
Decision: **REVIEW** · score 1.00 · coverage 25%

- Synthetic result only; independent experimental qualification not run.

## Training data

- dataset: external_torch_poisson_pinn_data
- source_archive_sha256: da6c7283f7894dda25106d43f7848422cdcc1ee478920b3040fd8d3f08b27454
- original_checkpoint_sha256: a77dfd7c04cd02f3ef5df9d0c6c81d2445011413e823d48c968f03abcad131bf
- source_training_sha256: 5ec26cc9a1ba47aeec136109406c55657ba6506f157112ea22d603c3c3a6cf3c
- original_verification: {'research_verdict': 'external PASS (80% measured coverage); no native model grade claimed', 'external_status': 'pass', 'external_coverage': 0.8}
- original_veriphysics_result: PASS
- uq_calibration_observed: {'calibration_n': 128, 'calibration_seed': 1050, 'test_n': 512, 'test_seed': 1051, 'target_marginal': 0.9, 'empirical_coverage': 0.90625, 'half_width': 1.8796142692512063e-05, 'mean_width': 3.759228538502413e-05, 'covered_count': 464, 'api': 'pinneapple_analysis.uncertainty.ConformalPredictor', 'scope': 'iid uniform x within [0,1]; no physical OOD, epistemic or experimental guarantee'}
- catalogue_maturity: REVIEW

License: apache-2.0

## Citation
(none provided)

### campaign_academic_lane_emden_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_academic_lane_emden_data', split='locked')
a = pp.datasets.design('campaign_academic_lane_emden_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_academic_lane_emden_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_academic_lane_emden_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Academic dimensionless Lane–Emden regular centre original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_academic_lane_emden_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 5 file(s), 0.5 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3902

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3902


### campaign_civil_cavity_openfoam_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_cavity_openfoam_data', split='locked')
a = pp.datasets.design('campaign_civil_cavity_openfoam_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_cavity_openfoam_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_cavity_openfoam_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil 3D lid-driven cavity transient OpenFOAM original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_cavity_openfoam_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6eaf185fbc14be36d0b8ee24f02e7a4422dfdcff (Hub not published) · 48 file(s), 12.1 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3904

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3904


### campaign_civil_phasefield_tensile_coupon_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_phasefield_tensile_coupon_data', split='locked')
a = pp.datasets.design('campaign_civil_phasefield_tensile_coupon_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_phasefield_tensile_coupon_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_phasefield_tensile_coupon_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil laboratory diffuse material coupon original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_phasefield_tensile_coupon_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 9 file(s), 2.2 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3908

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3908


### campaign_civil_water_distribution_eps_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_water_distribution_eps_data', split='locked')
a = pp.datasets.design('campaign_civil_water_distribution_eps_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_water_distribution_eps_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_water_distribution_eps_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil looped water district with tank and dual supplies original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_water_distribution_eps_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 8 file(s), 1.4 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3839

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3839


### campaign_fredholm_unit_exp_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_fredholm_unit_exp_data', split='locked')
a = pp.datasets.design('campaign_fredholm_unit_exp_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_fredholm_unit_exp_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_fredholm_unit_exp_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Academic constant-kernel Fredholm exponential Nyström integral original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_fredholm_unit_exp_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 5 file(s), 0.3 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3898

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3898


### campaign_iron_reduction_shaft_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_iron_reduction_shaft_data', split='locked')
a = pp.datasets.design('campaign_iron_reduction_shaft_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_iron_reduction_shaft_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_iron_reduction_shaft_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil iron reduction shaft: cross-section-averaged transient fields original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_iron_reduction_shaft_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 5 file(s), 0.5 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 3 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 2 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3795

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3795


### campaign_native_geometry_variants_data

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("campaign_native_geometry_variants_data")            # {split: DatasetSplit}
reservoir_corner_point = every["reservoir_corner_point"]                    # 702 rows, 8 columns
reservoir_corner_point["vertices_m"].shape, reservoir_corner_point["hex_cells"].shape

# splits: reservoir_corner_point (702), furnace_lining (7488), drill_tool_joint (1280), civil_stiffened_hull_panel (1131), automotive_crash_box (1008), elastoplastic_profiled_coupon (435)
pp.datasets.info("campaign_native_geometry_variants_data").to_markdown()      # schema, provenance, verification
```

# Original industrial generated geometry/input variants

Generated input geometry only; no native fields, no LPM training, no production approval Six numerical meshes and one generated blockMesh input; no new field labels.

`campaign_native_geometry_variants_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 3 file(s), 0.7 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `reservoir_corner_point` | 702 | original numerical array(s); not a training split |
| `furnace_lining` | 7488 | original numerical array(s); not a training split |
| `drill_tool_joint` | 1280 | original numerical array(s); not a training split |
| `civil_stiffened_hull_panel` | 1131 | original numerical array(s); not a training split |
| `automotive_crash_box` | 1008 | original numerical array(s); not a training split |
| `elastoplastic_profiled_coupon` | 435 | original numerical array(s); not a training split |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `vertices_m` | m | float64 | exact original array; non-tabular axis layout |
| `hex_cells` | original simulation units / indices | int64 | exact original array; non-tabular axis layout |
| `surface_quad_faces` | original simulation units / indices | int64 | exact original array; non-tabular axis layout |
| `surface_triangles` | original simulation units / indices | int64 | exact original array; non-tabular axis layout |
| `surface_owner` | original simulation units / indices | int64 | exact original array; non-tabular axis layout |
| `points_m` | m | float64 | exact original array; non-tabular axis layout |
| `normals` | original simulation units / indices | float64 | exact original array; non-tabular axis layout |
| `cell_volumes_m3` | m^3 | float64 | exact original array; non-tabular axis layout |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3793

## Verification

Original numerical demonstration or generated input; not independent experimental qualification.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3793


### campaign_native_particle_methods_data

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("campaign_native_particle_methods_data")            # {split: DatasetSplit}
wcsph = every["wcsph"]                    # 11 rows, 2 columns
wcsph["trajectory_or_history"].shape, wcsph["positions_m"].shape

# splits: wcsph (11), dfsph (11), isph (11), differentiable_sph (11), mpm (2), geo_mpm (5), dem (2), settling (26), granular_coupling_final (1), md_energy (301), md_final (8), charged_trajectory (201), water (11), beads (12)
pp.datasets.info("campaign_native_particle_methods_data").to_markdown()      # schema, provenance, verification
```

# Native particle-method research demos

11 original numerical checks and two interacting process demos; no trained model.

`campaign_native_particle_methods_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 3 file(s), 0.1 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `wcsph` | 11 | original numerical array(s); not a training split |
| `dfsph` | 11 | original numerical array(s); not a training split |
| `isph` | 11 | original numerical array(s); not a training split |
| `differentiable_sph` | 11 | original numerical array(s); not a training split |
| `mpm` | 2 | original numerical array(s); not a training split |
| `geo_mpm` | 5 | original numerical array(s); not a training split |
| `dem` | 2 | original numerical array(s); not a training split |
| `settling` | 26 | original numerical array(s); not a training split |
| `granular_coupling_final` | 1 | original numerical array(s); not a training split |
| `md_energy` | 301 | original numerical array(s); not a training split |
| `md_final` | 8 | original numerical array(s); not a training split |
| `charged_trajectory` | 201 | original numerical array(s); not a training split |
| `water` | 11 | original numerical array(s); not a training split |
| `beads` | 12 | original numerical array(s); not a training split |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `trajectory_or_history` | original simulation units / indices | float64 | exact original array; non-tabular axis layout |
| `positions_m` | m | float64 | exact original array; non-tabular axis layout |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3847

## Verification

Original numerical demonstration or generated input; not independent experimental qualification.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3847


### campaign_native_pic_flip_tank_data

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("campaign_native_pic_flip_tank_data")            # {split: DatasetSplit}
tank = every["tank"]                    # 3 rows, 3 columns
tank["positions"].shape, tank["speed"].shape

# or straight to the one split: pp.datasets.load("campaign_native_pic_flip_tank_data", split="tank")
pp.datasets.info("campaign_native_pic_flip_tank_data").to_markdown()      # schema, provenance, verification
```

# Native 2D PIC/FLIP stationary tank

Original 468 particles, three snapshots, published numerical screens only; not a trained model or experimental sloshing validation.

`campaign_native_pic_flip_tank_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 3 file(s), 0.1 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `tank` | 3 | original numerical array(s); not a training split |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `positions` | original simulation units / indices | float64 | exact original array; non-tabular axis layout |
| `speed` | original simulation units / indices | float64 | exact original array; non-tabular axis layout |
| `times_s` | s | float64 | exact original array; non-tabular axis layout |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3846

## Verification

Original numerical demonstration or generated input; not independent experimental qualification.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3846


### campaign_reservoir_history_match_fv_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_reservoir_history_match_fv_data', split='locked')
a = pp.datasets.design('campaign_reservoir_history_match_fv_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_reservoir_history_match_fv_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_reservoir_history_match_fv_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Heterogeneous 2-D two-phase reference for history matching original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_reservoir_history_match_fv_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 5 file(s), 0.3 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 3 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 2 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3805

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3805


### campaign_steel_footbridge_frame_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_steel_footbridge_frame_data', split='locked')
a = pp.datasets.design('campaign_steel_footbridge_frame_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_steel_footbridge_frame_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_steel_footbridge_frame_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil steel pedestrian bridge twin-girder frame original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_steel_footbridge_frame_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 6 file(s), 0.7 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3842

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3842


### campaign_volterra_unit_exp_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_volterra_unit_exp_data', split='locked')
a = pp.datasets.design('campaign_volterra_unit_exp_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_volterra_unit_exp_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_volterra_unit_exp_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Academic causal Volterra exponential Nyström integral original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_volterra_unit_exp_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 5 file(s), 0.3 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3900

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3900


### external_jax_poisson_pinn_data

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("external_jax_poisson_pinn_data")            # {split: DatasetSplit}
collocation = every["collocation"]                    # 128 rows, 7 columns
collocation["x"].shape, collocation["source"].shape

# splits: collocation (128), boundary (2), locked (401), calibration (256), uq_test (1024)
pp.datasets.info("external_jax_poisson_pinn_data").to_markdown()      # schema, provenance, verification
```

# Dimensionless manufactured one-dimensional Poisson PINN trained in JAX data

Original synthetic coordinates, independent analytic labels and split data; exact source archive members retained separately in evidence.zip.

`external_jax_poisson_pinn_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 3 file(s), 0.2 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `collocation` | 128 | original collocation coordinates |
| `boundary` | 2 | original boundary coordinates |
| `locked` | 401 | original locked coordinates |
| `calibration` | 256 | original calibration coordinates |
| `uq_test` | 1024 | original uq_test coordinates |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `x` | 1 | float64 | original x array |
| `source` | 1 | float64 | original source array |
| `u` | 1 | float64 | original u array |
| `prediction` | 1 | float64 | original prediction array |
| `pde_residual` | 1 | float64 | original pde_residual array |
| `lo` | 1 | float64 | original lo array |
| `hi` | 1 | float64 | original hi array |

## Provenance

Standalone synthetic analytic experiment; verifier commit 5eccf5a5b305a9a2f78e153fe89d7146980f25db

## Verification

Synthetic research only, not independently qualified; original report in evidence.zip.

Split rule: Original collocation, endpoint conditions, independent locked, uncertainty calibration and independent uncertainty test coordinates; no interior reference labels used in training. No additional splits or labels invented.

## Citation

(none)


### external_torch_poisson_deeponet_data

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("external_torch_poisson_deeponet_data")            # {split: DatasetSplit}
train = every["train"]                    # 160 rows, 8 columns
train["coeff"].shape, train["sensors"].shape

# splits: train (160), validation (32), calibration (40), locked (48)
pp.datasets.info("external_torch_poisson_deeponet_data").to_markdown()      # schema, provenance, verification
```

# Dimensionless manufactured one-dimensional Poisson solution operator data

Original synthetic coordinates, independent analytic labels and split data; exact source archive members retained separately in evidence.zip.

`external_torch_poisson_deeponet_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 3 file(s), 1.9 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 160 | original train forcing groups |
| `validation` | 32 | original validation forcing groups |
| `calibration` | 40 | original calibration forcing groups |
| `locked` | 48 | original locked forcing groups |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `coeff` | 1 | float64 | original coeff array |
| `sensors` | 1 | float64 | original sensors array |
| `u_train` | 1 | float64 | original u_train array |
| `u_eval` | 1 | float64 | original u_eval array |
| `f_eval` | 1 | float64 | original f_eval array |
| `sensor_coords` | 1 | float64 | original sensor_coords array |
| `x_train` | 1 | float64 | original x_train array |
| `x_eval` | 1 | float64 | original x_eval array |

## Provenance

Standalone synthetic analytic experiment; verifier commit 5eccf5a5b305a9a2f78e153fe89d7146980f25db

## Verification

Synthetic research only, not independently qualified; original report in evidence.zip.

Split rule: Independent fixed groups: 160 train, 32 development validation, 40 calibration, 48 locked; each row a distinct forcing function; 49 training and 129 evaluation coordinates. No group reuse or locked selection.

## Citation

(none)


### external_torch_poisson_pinn_data

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("external_torch_poisson_pinn_data")            # {split: DatasetSplit}
collocation = every["collocation"]                    # 128 rows, 6 columns
collocation["x"].shape, collocation["u"].shape

# splits: collocation (128), boundary (2), locked (257), calibration (128), uq_test (512)
pp.datasets.info("external_torch_poisson_pinn_data").to_markdown()      # schema, provenance, verification
```

# Dimensionless manufactured one-dimensional Poisson PINN trained in PyTorch data

Original synthetic coordinates, independent analytic labels and split data; exact source archive members retained separately in evidence.zip.

`external_torch_poisson_pinn_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 3 file(s), 0.1 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `collocation` | 128 | original collocation coordinates |
| `boundary` | 2 | original boundary coordinates |
| `locked` | 257 | original locked coordinates |
| `calibration` | 128 | original calibration coordinates |
| `uq_test` | 512 | original uq_test coordinates |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `x` | 1 | float64 | original x array |
| `u` | 1 | float64 | original u array |
| `prediction` | 1 | float64 | original prediction array |
| `pde_residual` | 1 | float64 | original pde_residual array |
| `lo` | 1 | float64 | original lo array |
| `hi` | 1 | float64 | original hi array |

## Provenance

Standalone synthetic analytic experiment; verifier commit 5eccf5a5b305a9a2f78e153fe89d7146980f25db

## Verification

Synthetic research only, not independently qualified; original report in evidence.zip.

Split rule: Original collocation, endpoint conditions, independent locked, uncertainty calibration and independent uncertainty test coordinates; no interior reference labels used in training. No additional splits or labels invented.

## Citation

(none)

## Additional experimental research (December 24–25)

This Markdown appendix is current; the historical PDF is not regenerated. REJECT is retained.

### campaign_abstract_two_compartment_transfer

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_abstract_two_compartment_transfer')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_abstract_two_compartment_transfer'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_abstract_two_compartment_transfer

Actual original native research checkpoint, unqualified for deployment.

**Task:** Abstract dimensionless two-state exchange and sink

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `state_a` | 1 |  |
| `state_b` | 1 |  |
| `sink` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'duration': [2.0, 4.0]}
- `operating`: {'k_ab': [0.3, 0.9], 'k_ba': [0.2, 0.7], 'k_sink': [0.1, 0.5], 'initial_a': [0.6, 0.95]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 3, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.10269857763932062 |
| locked/relative_l2 | 0.1748254423256417 |

## Cost
- trainable_parameters: 65076
- wall_time_s: 2.056

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_abstract_two_compartment_transfer_data
- source_commit: 666057922847186f8e4e25e8352bf074c7e6c4c6
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3914
- runtime_commit: 52c20c4
- checkpoint_sha256: 5ece2d4d82b0fba2df78ef0efd3d6116df9ac7ec91d140580844f251f60d0a1b
- dataset_manifest_sha256: deed3a5bc31361c5ab7f6481197e45f16feae1f15ef1c5021c33ad369f0c9929
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3914
```

### campaign_academic_nfw_radial

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_academic_nfw_radial')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_academic_nfw_radial'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_academic_nfw_radial

Actual original native research checkpoint, unqualified for deployment.

**Task:** Academic normalized spherical NFW radial Poisson

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `potential` | dimensionless |  |
| `enclosed_mass` | dimensionless |  |
| `radial_derivative` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'radius': [3.5, 8.5], 'rs': [0.75, 1.6]}
- `operating`: {'rho_s': [0.7, 1.4], 'G': [0.85, 1.15]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 3, "n_params": 4, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.1754541378667284 |
| locked/relative_l2 | 0.5786422987737371 |

## Cost
- trainable_parameters: 29916
- wall_time_s: 1.254

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_academic_nfw_radial_data
- source_commit: 28e4efda75f370999b8604cf0cfd1bc996a54647
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3909
- runtime_commit: 0c52d48
- checkpoint_sha256: 74055e6ce34ae49a0beca94727bd388bc27425ef29519840fa528d57c58977b2
- dataset_manifest_sha256: 9b093a8ae7379493013aa53ff86845ecc4fa62df5f53244965757c8bcac7c132
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'academic_nfw_radial', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3909
```

### campaign_civil_plane_strain_hole

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_plane_strain_hole')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_plane_strain_hole'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_plane_strain_hole

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil plane-strain elastic section with circular opening

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux_m` | m |  |
| `uy_m` | m |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'width_m': [0.65, 1.0], 'height_m': [0.35, 0.55], 'radius_m': [0.055, 0.1]}
- `operating`: {'E': [50000000000.0, 100000000000.0], 'nu': [0.2, 0.36], 'traction_pa': [400000.0, 1500000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.36799013526851876 |
| locked/relative_l2 | 0.3145752498970325 |

## Cost
- trainable_parameters: 29848
- wall_time_s: 1.71

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_plane_strain_hole_data
- source_commit: f4e61fe45a92100d123cee54db1e66afbdd1e8a9
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3915
- runtime_commit: 4eaa0bc
- checkpoint_sha256: 414e33b2d5f1871db43dcbc5ec5aa00ad6fe7317fd002544171a1b38b8d1d8dc
- dataset_manifest_sha256: 769b157472235f8b739d29575d6c604d322d63bada31d07ae5f328a33710cb19
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_plane_strain_hole', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3915
```

### campaign_drill_pipe_smoke

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_drill_pipe_smoke')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_drill_pipe_smoke'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_drill_pipe_smoke

Actual original native research checkpoint, unqualified for deployment.

**Task:** Axially loaded hollow drill-pipe segment

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `uy` | m |  |
| `uz` | m |  |
| `sigma_zz` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'inner_radius_m': [0.035, 0.045], 'outer_radius_m': [0.052, 0.065], 'length_m': [0.3, 0.55]}
- `operating`: {'young_modulus_pa': [195000000000.0, 215000000000.0], 'poisson_ratio': [0.25, 0.32], 'axial_force_n': [50000.0, 100000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.4061017154364607 |
| locked/relative_l2 | 0.28089434398347063 |

## Cost
- trainable_parameters: 30112
- wall_time_s: 1.017

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_drill_pipe_smoke_data
- source_commit: ad86be18a66b4764b3b30f5b8217481046a232ed
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
- runtime_commit: 90303a133
- checkpoint_sha256: b7ec7a1772a1185fbf518c52f52a6156bcf50408b0273f62d66e8658b2137e4b
- dataset_manifest_sha256: 1545e4f8d62babbdf2967dc8e657a71aa2a3256f70df337c4c63183cd4296118
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'drill_pipe', '--out', '../industrial-lpm-results/structural/drill_pipe', '--geometries', '6', '--conditions', '2', '--epochs', '20']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000008', 'custom-0000009'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: structural/drill_pipe/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
```

### campaign_furnace_wall_expanded

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_furnace_wall_expanded')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_furnace_wall_expanded'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_furnace_wall_expanded

Actual original native research checkpoint, unqualified for deployment.

**Task:** Industrial furnace: transient refractory wall conduction

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'thickness_m': [0.18, 0.32], 'width_m': [0.4, 0.6], 'height_m': [0.6, 0.8]}
- `operating`: {'conductivity_w_m_k': [1.5, 2.5], 'capacity_j_m3_k': [1600000.0, 2400000.0], 'hot_bulk_k': [1350.0, 1550.0], 'cold_bulk_k': [295.0, 320.0], 'hot_film_w_m2_k': [50.0, 90.0], 'cold_film_w_m2_k': [8.0, 20.0], 'report_time_s': [1800.0, 7200.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 64, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.07257843191775627 |
| locked/relative_l2 | 0.06265474275375567 |

## Cost
- trainable_parameters: 70356
- wall_time_s: 23.029

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_furnace_wall_expanded_data
- source_commit: ad86be18a66b4764b3b30f5b8217481046a232ed
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
- runtime_commit: 3285a0e54
- checkpoint_sha256: 3554d41cf93435a5931d4434b40196f5ec8638f2980bb804d1945fcbaa3c10e1
- dataset_manifest_sha256: 1b0715574af9c01fbd871994476f94ceeb2f54cf7219e408cbb485dd14881d4b
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'furnace_wall', '--out', '[RUNTIME_LOCATOR_REDACTED]', '--geometries', '24', '--conditions', '2', '--epochs', '240', '--seed', '20270124', '--width', '64']}
- split: {'labels': {'train': ['custom-0000008', 'custom-0000009', 'custom-0000010', 'custom-0000011', 'custom-0000012', 'custom-0000013', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000020', 'custom-0000021', 'custom-0000028', 'custom-0000029', 'custom-0000030', 'custom-0000031', 'custom-0000032', 'custom-0000033', 'custom-0000038', 'custom-0000039', 'custom-0000044', 'custom-0000045', 'custom-0000046', 'custom-0000047'], 'validation': ['custom-0000000', 'custom-0000001', 'custom-0000024', 'custom-0000025', 'custom-0000026', 'custom-0000027', 'custom-0000034', 'custom-0000035', 'custom-0000036', 'custom-0000037', 'custom-0000042', 'custom-0000043'], 'locked': ['custom-0000002', 'custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000007', 'custom-0000018', 'custom-0000019', 'custom-0000022', 'custom-0000023', 'custom-0000040', 'custom-0000041']}, 'geometry_ids': {'train': [4, 5, 6, 7, 8, 10, 14, 15, 16, 19, 22, 23], 'validation': [0, 12, 13, 17, 18, 21], 'locked': [1, 2, 3, 9, 11, 20]}, 'design_count': {'train': 24, 'validation': 12, 'locked': 12}, 'geometry_count': {'train': 12, 'validation': 6, 'locked': 6}, 'locked_used_for_selection': False}
- archive_prefix: furnace_expanded_q1/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
```

### campaign_furnace_wall_smoke

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_furnace_wall_smoke')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_furnace_wall_smoke'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_furnace_wall_smoke

Actual original native research checkpoint, unqualified for deployment.

**Task:** Industrial furnace: transient refractory wall conduction

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'thickness_m': [0.18, 0.32], 'width_m': [0.4, 0.6], 'height_m': [0.6, 0.8]}
- `operating`: {'conductivity_w_m_k': [1.5, 2.5], 'capacity_j_m3_k': [1600000.0, 2400000.0], 'hot_bulk_k': [1350.0, 1550.0], 'cold_bulk_k': [295.0, 320.0], 'hot_film_w_m2_k': [50.0, 90.0], 'cold_film_w_m2_k': [8.0, 20.0], 'report_time_s': [1800.0, 7200.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.4003177512752346 |
| locked/relative_l2 | 0.5181651770117508 |

## Cost
- trainable_parameters: 29844
- wall_time_s: 0.958

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_furnace_wall_smoke_data
- source_commit: ad86be18a66b4764b3b30f5b8217481046a232ed
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
- runtime_commit: 90303a133
- checkpoint_sha256: d9beb2ec1da19ed0205e807f6f867a049106c02538605d1615336a2f60e5c4b1
- dataset_manifest_sha256: 570a04ce7903d5d8e27f6f6a5e7a0c7d135feec95e4d3a795b62d02b78498cf2
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'furnace_wall', '--out', '[RUNTIME_LOCATOR_REDACTED]', '--geometries', '6', '--conditions', '2', '--epochs', '20']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000008', 'custom-0000009'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: furnace/
- original_summary_verdict: None

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
```

### campaign_oil_reservoir_expanded

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_oil_reservoir_expanded')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_oil_reservoir_expanded'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_oil_reservoir_expanded

Actual original native research checkpoint, unqualified for deployment.

**Task:** Layered reservoir waterflood at day 15

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_pa` | Pa |  |
| `water_saturation` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [80.0, 120.0], 'width_m': [24.0, 48.0], 'thickness_m': [8.0, 16.0], 'top_layer_fraction': [0.32, 0.58]}
- `operating`: {'base_permx_md': [80.0, 160.0], 'bottom_layer_perm_multiplier': [1.8, 3.2], 'injection_rate_m3_day': [18.0, 40.0], 'producer_bhp_bar': [188.0, 196.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 8, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.0379582261328772 |
| locked/relative_l2 | 0.033039779180474585 |

## Cost
- trainable_parameters: 29912
- wall_time_s: 3.37

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_oil_reservoir_expanded_data
- source_commit: ad86be18a66b4764b3b30f5b8217481046a232ed
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
- runtime_commit: 90303a133
- checkpoint_sha256: ddfa74c8dc036b7c6e9d66366279e3bd4f488562efcb917072c8d1929ba6be84
- dataset_manifest_sha256: 7ffa2fc71cbc9409daaf74b8ecb8a760abeae656be3b0d095616bf6ae6d9790e
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'oil_reservoir', '--out', '[RUNTIME_LOCATOR_REDACTED]', '--geometries', '24', '--conditions', '2', '--epochs', '200', '--seed', '1042', '--architecture', 'attention', '--width', '32', '--lr', '.002', '--holdout-fraction', '.5', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000006', 'custom-0000007', 'custom-0000012', 'custom-0000013', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019', 'custom-0000024', 'custom-0000025', 'custom-0000026', 'custom-0000027', 'custom-0000028', 'custom-0000029', 'custom-0000034', 'custom-0000035', 'custom-0000036', 'custom-0000037', 'custom-0000038', 'custom-0000039', 'custom-0000046', 'custom-0000047'], 'validation': ['custom-0000004', 'custom-0000005', 'custom-0000008', 'custom-0000009', 'custom-0000020', 'custom-0000021', 'custom-0000032', 'custom-0000033', 'custom-0000040', 'custom-0000041', 'custom-0000044', 'custom-0000045'], 'locked': ['custom-0000002', 'custom-0000003', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000022', 'custom-0000023', 'custom-0000030', 'custom-0000031', 'custom-0000042', 'custom-0000043']}, 'geometry_ids': {'train': [0, 3, 6, 8, 9, 12, 13, 14, 17, 18, 19, 23], 'validation': [2, 4, 10, 16, 20, 22], 'locked': [1, 5, 7, 11, 15, 21]}, 'design_count': {'train': 24, 'validation': 12, 'locked': 12}, 'geometry_count': {'train': 12, 'validation': 6, 'locked': 6}, 'locked_used_for_selection': False}
- archive_prefix: reservoir-expanded/
- original_summary_verdict: None

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
```

### campaign_oil_reservoir_smoke

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_oil_reservoir_smoke')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_oil_reservoir_smoke'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_oil_reservoir_smoke

Actual original native research checkpoint, unqualified for deployment.

**Task:** Layered reservoir waterflood at day 15

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_pa` | Pa |  |
| `water_saturation` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [80.0, 120.0], 'width_m': [24.0, 48.0], 'thickness_m': [8.0, 16.0], 'top_layer_fraction': [0.32, 0.58]}
- `operating`: {'base_permx_md': [80.0, 160.0], 'bottom_layer_perm_multiplier': [1.8, 3.2], 'injection_rate_m3_day': [18.0, 40.0], 'producer_bhp_bar': [188.0, 196.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 8, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.09828776810114916 |
| locked/relative_l2 | 0.15677925704056975 |

## Cost
- trainable_parameters: 29912
- wall_time_s: 0.819

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_oil_reservoir_smoke_data
- source_commit: ad86be18a66b4764b3b30f5b8217481046a232ed
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
- runtime_commit: 90303a133
- checkpoint_sha256: 2e8ac0d70fee9a1979e0e6dff06654273be481ae6d462861247c6dcc90078d73
- dataset_manifest_sha256: 2301ec0f7dc03325dfdd3e9b444146f2a94bd29817ce5c58b984949a66690ec2
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'oil_reservoir', '--out', '[RUNTIME_LOCATOR_REDACTED]', '--geometries', '6', '--conditions', '2', '--epochs', '20']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000008', 'custom-0000009'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: reservoir/
- original_summary_verdict: None

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
```

### campaign_abstract_two_compartment_transfer_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_abstract_two_compartment_transfer_data', split='locked')
a = pp.datasets.design('campaign_abstract_two_compartment_transfer_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_abstract_two_compartment_transfer_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_abstract_two_compartment_transfer_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Abstract dimensionless two-state exchange and sink original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_abstract_two_compartment_transfer_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 6 file(s), 0.4 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3914

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3914


### campaign_academic_nfw_radial_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_academic_nfw_radial_data', split='locked')
a = pp.datasets.design('campaign_academic_nfw_radial_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_academic_nfw_radial_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_academic_nfw_radial_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Academic normalized spherical NFW radial Poisson original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_academic_nfw_radial_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 6 file(s), 0.9 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3909

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3909


### campaign_civil_plane_strain_hole_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_plane_strain_hole_data', split='locked')
a = pp.datasets.design('campaign_civil_plane_strain_hole_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_plane_strain_hole_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_plane_strain_hole_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil plane-strain elastic section with circular opening original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_plane_strain_hole_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 11 file(s), 2.8 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3915

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3915


### campaign_drill_pipe_smoke_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_drill_pipe_smoke_data', split='locked')
a = pp.datasets.design('campaign_drill_pipe_smoke_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_drill_pipe_smoke_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_drill_pipe_smoke_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Axially loaded hollow drill-pipe segment original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_drill_pipe_smoke_data` v0.1.0 · licence apache-2.0 · GitHub raw @ baac077a185693ccd497233e595e49d09bdf1ea2 (Hub not published) · 9 file(s), 0.8 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790


### campaign_furnace_wall_expanded_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_furnace_wall_expanded_data', split='locked')
a = pp.datasets.design('campaign_furnace_wall_expanded_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_furnace_wall_expanded_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_furnace_wall_expanded_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Industrial furnace: transient refractory wall conduction original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_furnace_wall_expanded_data` v0.1.0 · licence apache-2.0 · GitHub raw @ baac077a185693ccd497233e595e49d09bdf1ea2 (Hub not published) · 17 file(s), 5.5 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 24 | original grouped train designs |
| `validation` | 12 | original grouped validation designs |
| `locked` | 12 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790


### campaign_furnace_wall_smoke_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_furnace_wall_smoke_data', split='locked')
a = pp.datasets.design('campaign_furnace_wall_smoke_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_furnace_wall_smoke_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_furnace_wall_smoke_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Industrial furnace: transient refractory wall conduction original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_furnace_wall_smoke_data` v0.1.0 · licence apache-2.0 · GitHub raw @ baac077a185693ccd497233e595e49d09bdf1ea2 (Hub not published) · 9 file(s), 2.1 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790


### campaign_native_educational_boris_data

**Load it**

```python
import pinneapple as pp

every = pp.datasets.load("campaign_native_educational_boris_data")            # {split: DatasetSplit}
trajectories = every["trajectories"]                    # 1601 rows, 8 columns
trajectories["t_s"].shape, trajectories["positions_m"].shape

# or straight to the one split: pp.datasets.load("campaign_native_educational_boris_data", split="trajectories")
pp.datasets.info("campaign_native_educational_boris_data").to_markdown()      # schema, provenance, verification
```

# Educational low-energy test-electron numerical trajectories

Nine independent low-energy numerical test particles, analytic comparison only; decorative Blender scene, no device or accelerator design, no trained model.

`campaign_native_educational_boris_data` v0.1.0 · licence apache-2.0 · GitHub raw @ baac077a185693ccd497233e595e49d09bdf1ea2 (Hub not published) · 3 file(s), 3.9 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `trajectories` | 1601 | original numerical array(s); not a training split |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `t_s` | s | float64 | exact original array; non-tabular axis layout |
| `positions_m` | m | float64 | exact original array; non-tabular axis layout |
| `velocities_m_s` | m/s | float64 | exact original array; non-tabular axis layout |
| `kinetic_energy_eV` | eV | float64 | exact original array; non-tabular axis layout |
| `exact_positions_m` | m | float64 | exact original array; non-tabular axis layout |
| `exact_velocities_m_s` | m/s | float64 | exact original array; non-tabular axis layout |
| `exact_energy_eV` | eV | float64 | exact original array; non-tabular axis layout |
| `work_eV` | eV | float64 | exact original array; non-tabular axis layout |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3849

## Verification

Original numerical demonstration or generated input; not independent experimental qualification.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3849


### campaign_oil_reservoir_expanded_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_oil_reservoir_expanded_data', split='locked')
a = pp.datasets.design('campaign_oil_reservoir_expanded_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_oil_reservoir_expanded_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_oil_reservoir_expanded_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Layered reservoir waterflood at day 15 original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_oil_reservoir_expanded_data` v0.1.0 · licence apache-2.0 · GitHub raw @ baac077a185693ccd497233e595e49d09bdf1ea2 (Hub not published) · 15 file(s), 1.7 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 24 | original grouped train designs |
| `validation` | 12 | original grouped validation designs |
| `locked` | 12 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790


### campaign_oil_reservoir_smoke_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_oil_reservoir_smoke_data', split='locked')
a = pp.datasets.design('campaign_oil_reservoir_smoke_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_oil_reservoir_smoke_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_oil_reservoir_smoke_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Layered reservoir waterflood at day 15 original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_oil_reservoir_smoke_data` v0.1.0 · licence apache-2.0 · GitHub raw @ baac077a185693ccd497233e595e49d09bdf1ea2 (Hub not published) · 7 file(s), 0.5 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Earlier native engineering research (batch 3)


### campaign_exchanger_cht_smoke

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_exchanger_cht_smoke')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_exchanger_cht_smoke'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_exchanger_cht_smoke

Actual original native research checkpoint, unqualified for deployment.

**Task:** Concentric exchanger: transient conjugate heat transfer

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'inner_radius_m': [0.008, 0.012], 'wall_thickness_m': [0.0015, 0.0025], 'cold_gap_m': [0.01, 0.014], 'length_m': [0.06, 0.1]}
- `operating`: {'hot_mass_kg_s': [0.0025, 0.0035], 'cold_mass_kg_s': [0.004, 0.007], 'hot_inlet_k': [318.0, 330.0], 'cold_inlet_k': [288.0, 300.0], 'wall_conductivity_w_m_k': [12.0, 20.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 9, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.551697637602553 |
| locked/relative_l2 | 0.5546988435795122 |

## Cost
- trainable_parameters: 29812
- wall_time_s: 1.225

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_exchanger_cht_smoke_data
- source_commit: ad86be18a66b4764b3b30f5b8217481046a232ed
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
- runtime_commit: 90303a133
- checkpoint_sha256: d56aff4fe5c650d38f431243d2e28dbfb3f91cea0f7071b201ef186832132575
- dataset_manifest_sha256: 8bd4eb84ec54096a7c5bcd96005e970727845535596742a62b01a42cc88f6efd
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'exchanger_cht', '--out', '[RUNTIME_LOCATOR_REDACTED]', '--geometries', '6', '--conditions', '2', '--epochs', '20']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000008', 'custom-0000009'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: exchanger/
- original_summary_verdict: None

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
```

### campaign_drill_pipe_expanded

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_drill_pipe_expanded')
out = model.predict_case('custom-0000006', split='locked')
print(pp.zoo.evaluate('campaign_drill_pipe_expanded'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_drill_pipe_expanded

Actual original native research checkpoint, unqualified for deployment.

**Task:** Axially loaded hollow drill-pipe segment

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `uy` | m |  |
| `uz` | m |  |
| `sigma_zz` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'inner_radius_m': [0.035, 0.045], 'outer_radius_m': [0.052, 0.065], 'length_m': [0.3, 0.55]}
- `operating`: {'young_modulus_pa': [195000000000.0, 215000000000.0], 'poisson_ratio': [0.25, 0.32], 'axial_force_n': [50000.0, 100000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 64, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.16210307565591497 |
| locked/relative_l2 | 0.0809031267498323 |

## Cost
- trainable_parameters: 70880
- wall_time_s: 20.077

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_drill_pipe_expanded_data
- source_commit: ad86be18a66b4764b3b30f5b8217481046a232ed
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
- runtime_commit: 3285a0e54
- checkpoint_sha256: 8580f4e6816540ae3adbb9e78811a1c3d890d84378de52d90e531674d70aeba0
- dataset_manifest_sha256: 7b8ed6c9b083034e7ca45251a82518953ad321ee8036eaa02445c2f1080144cb
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'drill_pipe', '--out', '../industrial-lpm-results/structural/expanded/drill_pipe', '--geometries', '24', '--conditions', '2', '--epochs', '200', '--seed', '7301', '--width', '64']}
- split: {'labels': {'train': ['custom-0000002', 'custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000028', 'custom-0000029', 'custom-0000030', 'custom-0000031', 'custom-0000032', 'custom-0000033', 'custom-0000034', 'custom-0000035', 'custom-0000036', 'custom-0000037', 'custom-0000038', 'custom-0000039', 'custom-0000040', 'custom-0000041', 'custom-0000042', 'custom-0000043', 'custom-0000044', 'custom-0000045', 'custom-0000046', 'custom-0000047'], 'validation': ['custom-0000000', 'custom-0000001', 'custom-0000012', 'custom-0000013', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000024', 'custom-0000025', 'custom-0000026', 'custom-0000027'], 'locked': ['custom-0000006', 'custom-0000007', 'custom-0000008', 'custom-0000009', 'custom-0000010', 'custom-0000011', 'custom-0000018', 'custom-0000019', 'custom-0000020', 'custom-0000021', 'custom-0000022', 'custom-0000023']}, 'geometry_ids': {'train': [1, 2, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23], 'validation': [0, 6, 7, 8, 12, 13], 'locked': [3, 4, 5, 9, 10, 11]}, 'design_count': {'train': 24, 'validation': 12, 'locked': 12}, 'geometry_count': {'train': 12, 'validation': 6, 'locked': 6}, 'locked_used_for_selection': False}
- archive_prefix: structural/expanded/drill_pipe/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
```

### campaign_civil_hull_panel_smoke

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_hull_panel_smoke')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_civil_hull_panel_smoke'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_hull_panel_smoke

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil ship hydrostatic plating panel

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `uy` | m |  |
| `uz` | m |  |
| `von_mises` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [1.0, 1.3], 'height_m': [0.5, 0.7], 'thickness_m': [0.02, 0.028]}
- `operating`: {'depth_top_m': [1.0, 3.0], 'water_density_kg_m3': [1000.0, 1030.0], 'young_modulus_pa': [190000000000.0, 210000000000.0], 'poisson': [0.28, 0.32]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.6351777302287179 |
| locked/relative_l2 | 0.9300162049216966 |

## Cost
- trainable_parameters: 30144
- wall_time_s: 1.21

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_hull_panel_smoke_data
- source_commit: a8fbd1c5898826bc7b2fdbf58c2fba67883e4f66
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791
- runtime_commit: 3285a0e54
- checkpoint_sha256: efc4be340743f6c55b9d975c75e46737e063bfb552aecd87672c274cb232418b
- dataset_manifest_sha256: 9f112efc2b966e9d3f1fd289be4708d61dc899509c69534645dd3db40eedacba
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': []}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000008', 'custom-0000009'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: ship/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791
```

### campaign_civil_hull_panel_expanded

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_hull_panel_expanded')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_civil_hull_panel_expanded'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_hull_panel_expanded

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil ship hydrostatic plating panel

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `uy` | m |  |
| `uz` | m |  |
| `von_mises` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [1.0, 1.3], 'height_m': [0.5, 0.7], 'thickness_m': [0.02, 0.028]}
- `operating`: {'depth_top_m': [1.0, 3.0], 'water_density_kg_m3': [1000.0, 1030.0], 'young_modulus_pa': [190000000000.0, 210000000000.0], 'poisson': [0.28, 0.32]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.19658403594649837 |
| locked/relative_l2 | 0.2072202518932103 |

## Cost
- trainable_parameters: 30144
- wall_time_s: 13.471

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_hull_panel_expanded_data
- source_commit: a8fbd1c5898826bc7b2fdbf58c2fba67883e4f66
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791
- runtime_commit: 60e280850
- checkpoint_sha256: aaa8e21b8ba8924456293243e7b9f747f2271d56c0cdcd3d4c068c7399a822fb
- dataset_manifest_sha256: 1e5700f1b227490ab5e2203341eaa7852b5a10ce0d345af1994ce576a725fbf0
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': []}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019', 'custom-0000022', 'custom-0000023', 'custom-0000030', 'custom-0000031', 'custom-0000032', 'custom-0000033', 'custom-0000034', 'custom-0000035', 'custom-0000040', 'custom-0000041', 'custom-0000044', 'custom-0000045', 'custom-0000046', 'custom-0000047'], 'validation': ['custom-0000014', 'custom-0000015', 'custom-0000020', 'custom-0000021', 'custom-0000028', 'custom-0000029', 'custom-0000036', 'custom-0000037', 'custom-0000038', 'custom-0000039', 'custom-0000042', 'custom-0000043'], 'locked': ['custom-0000002', 'custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000008', 'custom-0000009', 'custom-0000012', 'custom-0000013', 'custom-0000024', 'custom-0000025', 'custom-0000026', 'custom-0000027']}, 'geometry_ids': {'train': [0, 3, 5, 8, 9, 11, 15, 16, 17, 20, 22, 23], 'validation': [7, 10, 14, 18, 19, 21], 'locked': [1, 2, 4, 6, 12, 13]}, 'design_count': {'train': 24, 'validation': 12, 'locked': 12}, 'geometry_count': {'train': 12, 'validation': 6, 'locked': 6}, 'locked_used_for_selection': False}
- archive_prefix: ship_expanded/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791
```

### campaign_elastoplastic_coupon_smoke

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_elastoplastic_coupon_smoke')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_elastoplastic_coupon_smoke'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_elastoplastic_coupon_smoke

Actual original native research checkpoint, unqualified for deployment.

**Task:** Controlled implicit dynamic elastoplastic coupon, final free unloaded state

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `equivalent_plastic_strain` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.045, 0.055], 'width': [0.009, 0.011], 'depth': [0.009, 0.011]}
- `operating`: {'young_modulus': [1800000000.0, 2200000000.0], 'yield_stress': [9000000.0, 11000000.0], 'hardening_modulus': [80000000.0, 120000000.0], 'peak_compression': [0.014, 0.016]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.149853867552791 |
| locked/relative_l2 | 0.15368324316631496 |

## Cost
- trainable_parameters: 29880
- wall_time_s: 0.95

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_elastoplastic_coupon_smoke_data
- source_commit: a8fbd1c5898826bc7b2fdbf58c2fba67883e4f66
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791
- runtime_commit: 55fd39e1c
- checkpoint_sha256: 232f339d5771422bc18398d4db6fdbd733a6de622f40c52fdd3e0730bb66674e
- dataset_manifest_sha256: 150d670fefd9ba3369c7f551945c3f41ba71bb73ffc2e67663253b2211fd9c0a
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--out', '/tmp/lpm-elastoplastic-smoke']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000008', 'custom-0000009'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: elastoplastic/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791
```

### campaign_civil_aerospace_ground_storage_smoke

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_aerospace_ground_storage_smoke')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_civil_aerospace_ground_storage_smoke'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_aerospace_ground_storage_smoke

Actual original native research checkpoint, unqualified for deployment.

**Task:** Stationary civilian aerospace ground cargo thermal storage

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'height_m': [3.0, 5.0], 'inner_radius_m': [0.8, 1.2], 'insulation_m': [0.12, 0.25]}
- `operating`: {'inside_k': [290.0, 298.0], 'outside_k': [310.0, 325.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 16, "code": 16, "n_heads": 2, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.9389679627541199 |
| locked/relative_l2 | 0.9397687106299645 |

## Cost
- trainable_parameters: 18146
- wall_time_s: 1.518

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_aerospace_ground_storage_smoke_data
- source_commit: 6d284703940e5a136af1f6e606512293ec71bdd1
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
- runtime_commit: 6891dda
- checkpoint_sha256: 45eb4624c340acb63016b796f72d2baec7479fde37d26d6f82b18a079d5d2691
- dataset_manifest_sha256: d2360b89f150630fd4a3d4540522d816c3f7ae09c6f27086ed5a6bb6204a41d4
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': []}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000008', 'custom-0000009'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: ground/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
```

### campaign_civil_aerospace_ground_storage_80epochs

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_aerospace_ground_storage_80epochs')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_aerospace_ground_storage_80epochs'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_aerospace_ground_storage_80epochs

Actual original native research checkpoint, unqualified for deployment.

**Task:** Stationary civilian aerospace ground cargo thermal storage

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'height_m': [3.0, 5.0], 'inner_radius_m': [0.8, 1.2], 'insulation_m': [0.12, 0.25]}
- `operating`: {'inside_k': [290.0, 298.0], 'outside_k': [310.0, 325.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.028711132251155812 |
| locked/relative_l2 | 0.032230634113037046 |

## Cost
- trainable_parameters: 29684
- wall_time_s: 20.023

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_aerospace_ground_storage_80epochs_data
- source_commit: 6d284703940e5a136af1f6e606512293ec71bdd1
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
- runtime_commit: 6891dda
- checkpoint_sha256: fa500879bfb7b060aea33dcc3fc966e5475024715f33ff424b507aea6b424a8e
- dataset_manifest_sha256: a9e0fe59642f906608d511a3a7d2b16de50abda16438f4e791c201f6af67bbcb
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': []}
- split: {'labels': {'train': ['custom-0000006', 'custom-0000007', 'custom-0000008', 'custom-0000009', 'custom-0000010', 'custom-0000011'], 'validation': ['custom-0000002', 'custom-0000003'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000004', 'custom-0000005']}, 'geometry_ids': {'train': [3, 4, 5], 'validation': [1], 'locked': [0, 2]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: ground_long/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
```

### campaign_drill_tool_joint

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_drill_tool_joint')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_drill_tool_joint'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_drill_tool_joint

Actual original native research checkpoint, unqualified for deployment.

**Task:** drill tool joint

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `uy` | m |  |
| `uz` | m |  |
| `sigma_zz` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [0.45, 0.65], 'inner_radius_m': [0.035, 0.042], 'outer_radius_m': [0.055, 0.065], 'upset_ratio': [1.2, 1.45]}
- `operating`: {'young_modulus_pa': [195000000000.0, 215000000000.0], 'poisson_ratio': [0.25, 0.32], 'axial_force_n': [50000.0, 100000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.3258412010291266 |
| locked/relative_l2 | 0.40768700215291165 |

## Cost
- trainable_parameters: 30144
- wall_time_s: 3.735

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_drill_tool_joint_data
- source_commit: 6d284703940e5a136af1f6e606512293ec71bdd1
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
- runtime_commit: 6891dda
- checkpoint_sha256: 316df1f30384ecb6997e7b25ac661cf52b7259fa342cdaf38f1aae4e5856dc37
- dataset_manifest_sha256: 00afcb7cbc8a97d8c5d0e137331e172021d168c4ea8406b5683712844ad85f1b
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': []}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000008', 'custom-0000009'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: drill_tool_joint/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
```

### campaign_exchanger_cht_smoke_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_exchanger_cht_smoke_data', split='locked')
a = pp.datasets.design('campaign_exchanger_cht_smoke_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_exchanger_cht_smoke_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_exchanger_cht_smoke_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Concentric exchanger: transient conjugate heat transfer original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_exchanger_cht_smoke_data` v0.1.0 · licence apache-2.0 · GitHub raw @ ccbbf9f4317d5b4d5a9c4b44e75a1c53ec1702df (Hub not published) · 11 file(s), 3.3 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790


### campaign_drill_pipe_expanded_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_drill_pipe_expanded_data', split='locked')
a = pp.datasets.design('campaign_drill_pipe_expanded_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_drill_pipe_expanded_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_drill_pipe_expanded_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Axially loaded hollow drill-pipe segment original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_drill_pipe_expanded_data` v0.1.0 · licence apache-2.0 · GitHub raw @ ccbbf9f4317d5b4d5a9c4b44e75a1c53ec1702df (Hub not published) · 21 file(s), 3.0 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 24 | original grouped train designs |
| `validation` | 12 | original grouped validation designs |
| `locked` | 12 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790


### campaign_civil_hull_panel_smoke_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_hull_panel_smoke_data', split='locked')
a = pp.datasets.design('campaign_civil_hull_panel_smoke_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_hull_panel_smoke_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_hull_panel_smoke_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil ship hydrostatic plating panel original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_hull_panel_smoke_data` v0.1.0 · licence apache-2.0 · GitHub raw @ ccbbf9f4317d5b4d5a9c4b44e75a1c53ec1702df (Hub not published) · 10 file(s), 1.3 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791


### campaign_civil_hull_panel_expanded_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_hull_panel_expanded_data', split='locked')
a = pp.datasets.design('campaign_civil_hull_panel_expanded_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_hull_panel_expanded_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_hull_panel_expanded_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil ship hydrostatic plating panel original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_hull_panel_expanded_data` v0.1.0 · licence apache-2.0 · GitHub raw @ ccbbf9f4317d5b4d5a9c4b44e75a1c53ec1702df (Hub not published) · 26 file(s), 5.0 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 24 | original grouped train designs |
| `validation` | 12 | original grouped validation designs |
| `locked` | 12 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791


### campaign_elastoplastic_coupon_smoke_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_elastoplastic_coupon_smoke_data', split='locked')
a = pp.datasets.design('campaign_elastoplastic_coupon_smoke_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_elastoplastic_coupon_smoke_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_elastoplastic_coupon_smoke_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Controlled implicit dynamic elastoplastic coupon, final free unloaded state original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_elastoplastic_coupon_smoke_data` v0.1.0 · licence apache-2.0 · GitHub raw @ ccbbf9f4317d5b4d5a9c4b44e75a1c53ec1702df (Hub not published) · 53 file(s), 5.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791


### campaign_civil_aerospace_ground_storage_smoke_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_aerospace_ground_storage_smoke_data', split='locked')
a = pp.datasets.design('campaign_civil_aerospace_ground_storage_smoke_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_aerospace_ground_storage_smoke_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_aerospace_ground_storage_smoke_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Stationary civilian aerospace ground cargo thermal storage original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_aerospace_ground_storage_smoke_data` v0.1.0 · licence apache-2.0 · GitHub raw @ ccbbf9f4317d5b4d5a9c4b44e75a1c53ec1702df (Hub not published) · 35 file(s), 4.5 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794


### campaign_civil_aerospace_ground_storage_80epochs_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_aerospace_ground_storage_80epochs_data', split='locked')
a = pp.datasets.design('campaign_civil_aerospace_ground_storage_80epochs_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_aerospace_ground_storage_80epochs_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_aerospace_ground_storage_80epochs_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Stationary civilian aerospace ground cargo thermal storage original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_aerospace_ground_storage_80epochs_data` v0.1.0 · licence apache-2.0 · GitHub raw @ ccbbf9f4317d5b4d5a9c4b44e75a1c53ec1702df (Hub not published) · 35 file(s), 4.5 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794


### campaign_drill_tool_joint_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_drill_tool_joint_data', split='locked')
a = pp.datasets.design('campaign_drill_tool_joint_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_drill_tool_joint_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_drill_tool_joint_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# drill tool joint original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_drill_tool_joint_data` v0.1.0 · licence apache-2.0 · GitHub raw @ ccbbf9f4317d5b4d5a9c4b44e75a1c53ec1702df (Hub not published) · 24 file(s), 3.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794

## Original industrial research and mathematical presets (batch 4)


### campaign_metal_rolling_bite

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_metal_rolling_bite')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_metal_rolling_bite'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_metal_rolling_bite

Actual original native research checkpoint, unqualified for deployment.

**Task:** Localized thermomechanical roll-bite

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |
| `uz` | m |  |
| `equivalent_plastic_strain` | 1 |  |
| `sigma_zz` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'half_length_m': [0.025, 0.035], 'half_width_m': [0.012, 0.018], 'half_thickness_m': [0.004, 0.006], 'roll_radius_m': [0.16, 0.25]}
- `operating`: {'initial_temperature_k': [700.0, 1300.0], 'roll_temperature_k': [300.0, 400.0], 'cooling_duration_s': [0.1, 0.4], 'heat_transfer_w_m2k': [3000.0, 7000.0], 'reduction_fraction': [0.08, 0.15]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 9, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 16, "code": 8, "n_heads": 2, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.9895395652981129 |
| locked/relative_l2 | 0.9864180846908721 |

## Cost
- trainable_parameters: 17664
- wall_time_s: 0.602

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_metal_rolling_bite_data
- source_commit: c8851296661dd932bbe7d7d39edcf7d288ffff0e
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3796
- runtime_commit: 29ea762f
- checkpoint_sha256: 9d769d74b451a1ea38573e6f399fa99fa59005d19bfc4aa8367d1b190ecc4f11
- dataset_manifest_sha256: 32e8964d83214778a973b8abe21ea99e044e7972b17ef4b49ff3628f71e3dafc
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'metal_rolling_bite', '--out', '../smoke-final', '--geometries', '6', '--conditions', '1', '--epochs', '3', '--width', '16', '--code', '8', '--attention-layers', '1', '--ensemble-heads', '2', '--holdout-fraction', '.4', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004', 'custom-0000005'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002']}, 'geometry_ids': {'train': [0, 1, 4, 5], 'validation': [3], 'locked': [2]}, 'design_count': {'train': 4, 'validation': 1, 'locked': 1}, 'geometry_count': {'train': 4, 'validation': 1, 'locked': 1}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3796
```

### campaign_steel_continuous_casting

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_steel_continuous_casting')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_steel_continuous_casting'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_steel_continuous_casting

Actual original native research checkpoint, unqualified for deployment.

**Task:** 3-D steel billet transient phase-change thermal transport

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |
| `liquid_fraction` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'width_m': [0.13, 0.2], 'thickness_m': [0.1, 0.17], 'length_m': [2.0, 3.0]}
- `operating`: {'speed_m_s': [0.012, 0.025], 'duration_s': [85.0, 140.0], 'inlet_temperature_k': [1785.0, 1840.0], 'mould_end_fraction': [0.2, 0.3], 'secondary_end_fraction': [0.65, 0.8], 'mould_film_w_m2_k': [650.0, 1050.0], 'spray_film_w_m2_k': [180.0, 350.0], 'downstream_film_w_m2_k': [20.0, 55.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 11, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.4163111302948778 |
| locked/relative_l2 | 0.413093808685136 |

## Cost
- trainable_parameters: 23324
- wall_time_s: 1.538

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_steel_continuous_casting_data
- source_commit: 27c608ab1ecee098425f894374cbbdf07115c6ac
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3797
- runtime_commit: c8851296
- checkpoint_sha256: 6f38d153c5ce18025cd831105b56096cd63552af87aa61022546faccafc18d90
- dataset_manifest_sha256: d91633f5d4930dc90997888fa4f276c4426d2140f0032cc2da9e15adda728dd3
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'steel_continuous_casting', '--profile', 'smoke', '--out', '../smoke', '--geometries', '6', '--conditions', '1', '--epochs', '20', '--width', '24', '--code', '12', '--ensemble-heads', '4']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002', 'custom-0000005']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 3, 'validation': 1, 'locked': 2}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3797
```

### campaign_binary_phase_heat_treatment

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_binary_phase_heat_treatment')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_binary_phase_heat_treatment'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_binary_phase_heat_treatment

Actual original native research checkpoint, unqualified for deployment.

**Task:** Binary solid-state equilibrium and heat treatment

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |
| `alpha_fraction` | 1 |  |
| `beta_fraction` | 1 |  |
| `alpha_b_mole_fraction` | 1 |  |
| `beta_b_mole_fraction` | 1 |  |
| `gibbs_j_mol` | J/mol |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'half_thickness_m': [0.012, 0.03], 'width_m': [0.08, 0.12], 'length_m': [0.15, 0.25]}
- `operating`: {'bulk_b_mole_fraction': [0.22, 0.55], 'peak_furnace_k': [1000.0, 1150.0], 'heat_duration_s': [120.0, 250.0], 'soak_duration_s': [100.0, 220.0], 'cool_duration_s': [200.0, 450.0], 'film_w_m2k': [120.0, 300.0], 'rate_at_reference_per_s': [0.015, 0.065], 'activation_energy_j_mol': [30000.0, 55000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 6, "n_params": 11, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 3, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.1380524472554843 |
| locked/relative_l2 | 0.2763995570167495 |

## Cost
- trainable_parameters: 22974
- wall_time_s: 0.961

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_binary_phase_heat_treatment_data
- source_commit: 159065d03c24aa4e7f5a9a5d27da53cf2e8ace0d
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3798
- runtime_commit:
- checkpoint_sha256: 8484a2bfbd763cf142ca6b988aeb6d1154f95d3ab41cebaca121cb1f52c7e2f9
- dataset_manifest_sha256: 1278fee3390d668b07cdc54da51f742f09198c6950bae06eafa8e1e8f0c46bf0
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'binary_phase_heat_treatment', '--out', '../smoke-final', '--geometries', '8', '--conditions', '2', '--epochs', '80', '--width', '24', '--code', '12', '--attention-layers', '1', '--ensemble-heads', '3', '--holdout-fraction', '.375', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000010', 'custom-0000011', 'custom-0000012', 'custom-0000013', 'custom-0000014', 'custom-0000015'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000008', 'custom-0000009']}, 'geometry_ids': {'train': [0, 1, 5, 6, 7], 'validation': [3], 'locked': [2, 4]}, 'design_count': {'train': 10, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 5, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3798
```

### campaign_refractory_recession_life

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_refractory_recession_life')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_refractory_recession_life'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_refractory_recession_life

Actual original native research checkpoint, unqualified for deployment.

**Task:** Receding refractory lining thermal and material-loss reference

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |
| `recession_m` | m |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'initial_inner_radius_m': [1.2, 1.8], 'working_thickness_m': [0.12, 0.18], 'backing_thickness_m': [0.07, 0.11]}
- `operating`: {'hot_mean_k': [1450.0, 1600.0], 'hot_amplitude_k': [100.0, 220.0], 'cycle_s': [3000.0, 5000.0], 'duration_s': [16000.0, 24000.0], 'chemical_activity': [0.65, 1.3], 'abrasion_index': [0.5, 1.5]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 9, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.20344057448996747 |
| locked/relative_l2 | 0.1954042059244481 |

## Cost
- trainable_parameters: 23276
- wall_time_s: 0.771

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_refractory_recession_life_data
- source_commit: f3a52ed799934f2ad70161b87a9109b667b51f23
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3799
- runtime_commit: 159065d0
- checkpoint_sha256: 94572149074a92f913223ba9dbf579bea7acb59f3d9fe80fa29723674ac47fc5
- dataset_manifest_sha256: ada1dea98b3e62818bb988930cbb66c833ad26a655886dd2a3b79c1b0fd197de
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'refractory_recession_life', '--profile', 'smoke', '--out', '../smoke', '--geometries', '6', '--conditions', '1', '--epochs', '20', '--width', '24', '--code', '12', '--ensemble-heads', '4']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002', 'custom-0000005']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 3, 'validation': 1, 'locked': 2}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3799
```

### campaign_metal_layerwise_additive

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_metal_layerwise_additive')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_metal_layerwise_additive'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_metal_layerwise_additive

Actual original native research checkpoint, unqualified for deployment.

**Task:** Activated layerwise additive coupon

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |
| `peak_temperature_k` | K |  |
| `liquid_fraction` | 1 |  |
| `peak_liquid_fraction` | 1 |  |
| `liquid_time_s` | s |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [0.009, 0.012], 'width_m': [0.003, 0.004], 'layer_height_m': [0.00035, 0.00045], 'layer_count_code': [2.0, 3.99]}
- `operating`: {'laser_power_w': [330.0, 450.0], 'absorptivity': [0.35, 0.45], 'spot_radius_m': [0.00055, 0.00075], 'scan_speed_m_s': [0.05, 0.07], 'feed_k': [450.0, 650.0], 'interlayer_dwell_s': [0.025, 0.055]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 5, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 3, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.28947127076779045 |
| locked/relative_l2 | 0.27164496363915863 |

## Cost
- trainable_parameters: 22875
- wall_time_s: 2.341

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_metal_layerwise_additive_data
- source_commit: 9359d1f4745e76bb8c051bcadf97eacd0bbde9b3
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3802
- runtime_commit: 9359d1f
- checkpoint_sha256: bebde809f74a683544ca0831c2428560e8619b16d3621a7f914b1d64c329a447
- dataset_manifest_sha256: 989380da66b472bc856b1ced4f4153cbd2c5e8307e27a3d8e1816a9184975bcb
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'metal_layerwise_additive', '--out', '../smoke-final', '--geometries', '6', '--conditions', '1', '--epochs', '60', '--width', '24', '--code', '12', '--attention-layers', '1', '--ensemble-heads', '3', '--holdout-fraction', '.4', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004', 'custom-0000005'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002']}, 'geometry_ids': {'train': [0, 1, 4, 5], 'validation': [3], 'locked': [2]}, 'design_count': {'train': 4, 'validation': 1, 'locked': 1}, 'geometry_count': {'train': 4, 'validation': 1, 'locked': 1}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3802
```

### campaign_machining_tool_wear

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_machining_tool_wear')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_machining_tool_wear'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_machining_tool_wear

Actual original native research checkpoint, unqualified for deployment.

**Task:** Cyclic machining insert thermal/wear research

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |
| `peak_temperature_k` | K |  |
| `wear_depth_m` | m |  |
| `holder_temperature_k` | K |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'thickness_m': [0.005, 0.0075], 'width_m': [0.01, 0.014], 'height_m': [0.008, 0.011]}
- `operating`: {'cutting_force_n': [170.0, 270.0], 'sliding_speed_m_s': [1.3, 2.0], 'tool_heat_fraction': [0.13, 0.2], 'cut_s': [12.0, 18.0], 'idle_s': [8.0, 14.0], 'cut_face_film_w_m2_k': [80.0, 200.0], 'idle_face_film_w_m2_k': [300.0, 700.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.4616652468831404 |
| locked/relative_l2 | 0.45504403832352014 |

## Cost
- trainable_parameters: 23500
- wall_time_s: 0.784

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_machining_tool_wear_data
- source_commit: 95a727f0f0fce88472e8b88647354117d20975f8
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3803
- runtime_commit: b1af6b0
- checkpoint_sha256: a8078c94cb7f13d3c716abd60a5e1a480f5a028799d31dc4d8289b1b543ada70
- dataset_manifest_sha256: d636fbdfa6bd514502e99e64267797768d5125e82e93b542a4b210b64a40c2f9
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'machining_tool_wear', '--profile', 'smoke', '--out', '../smoke', '--geometries', '6', '--conditions', '1', '--epochs', '20', '--width', '24', '--code', '12', '--ensemble-heads', '4']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002', 'custom-0000005']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 3, 'validation': 1, 'locked': 2}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3803
```

### campaign_binary_compositional_displacement

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_binary_compositional_displacement')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_binary_compositional_displacement'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_binary_compositional_displacement

Actual original native research checkpoint, unqualified for deployment.

**Task:** Binary compositional displacement and sensible thermal transport

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_pa` | Pa |  |
| `temperature_k` | K |  |
| `co2_mole_fraction` | 1 |  |
| `vapor_fraction` | 1 |  |
| `liquid_co2_mole_fraction` | 1 |  |
| `vapor_co2_mole_fraction` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [60.0, 90.0], 'cross_section_m2': [15.0, 25.0], 'porosity': [0.18, 0.28], 'permeability_m2': [6e-13, 1.2e-12]}
- `operating`: {'outlet_pressure_pa': [8000000.0, 10000000.0], 'darcy_speed_m_s': [1.8e-06, 3e-06], 'injected_pore_volumes': [0.45, 0.8], 'injection_co2_mole_fraction': [0.75, 0.95], 'injection_temperature_k': [310.0, 335.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 6, "n_params": 9, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 3, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.05358569681097145 |
| locked/relative_l2 | 0.01936458040168246 |

## Cost
- trainable_parameters: 22926
- wall_time_s: 1.151

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_binary_compositional_displacement_data
- source_commit: 5c9025599f58d128997f6d6d018d19793734b7e2
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3806
- runtime_commit: e7ca3fd
- checkpoint_sha256: bff3a1540d03ba9dd9c1cf47dcbc83f561e24ff958d7cff7b95cbc516afd879b
- dataset_manifest_sha256: 3841fa495974c85f559aa9e3c1cbc1734d0213a19a5e585aaf93bae7dde66d37
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'binary_compositional_displacement', '--out', '../../industrial15_12/smoke', '--geometries', '6', '--conditions', '1', '--epochs', '60', '--width', '24', '--code', '12', '--attention-layers', '1', '--ensemble-heads', '3', '--holdout-fraction', '.4', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004', 'custom-0000005'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002']}, 'geometry_ids': {'train': [0, 1, 4, 5], 'validation': [3], 'locked': [2]}, 'design_count': {'train': 4, 'validation': 1, 'locked': 1}, 'geometry_count': {'train': 4, 'validation': 1, 'locked': 1}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3806
```

### campaign_transient_gas_liquid_flowline

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_transient_gas_liquid_flowline')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_transient_gas_liquid_flowline'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_transient_gas_liquid_flowline

Actual original native research checkpoint, unqualified for deployment.

**Task:** Transient isothermal gas-liquid flowline

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_pa` | Pa |  |
| `gas_volume_fraction` | fraction |  |
| `axial_velocity_m_s` | m/s |  |
| `sampled_peak_pressure_pa` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [280.0, 360.0], 'diameter_m': [0.15, 0.22], 'incline_sine': [0.01, 0.025]}
- `operating`: {'initial_gas_fraction': [0.24, 0.42], 'inlet_head_pa': [25000.0, 45000.0], 'inlet_pulse_pa': [15000.0, 35000.0], 'gas_fraction_pulse': [0.05, 0.14], 'outlet_pulse_pa': [18000.0, 35000.0], 'darcy_friction': [0.018, 0.035], 'duration_s': [42.0, 58.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.3398448611987579 |
| locked/relative_l2 | 0.34465563210233413 |

## Cost
- trainable_parameters: 23500
- wall_time_s: 0.827

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_transient_gas_liquid_flowline_data
- source_commit: a8da8f03b613bc74afdf464c99be1e7a33faad4d
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3808
- runtime_commit: a53fcea
- checkpoint_sha256: 86bae7045705923f73955ade29306361a3b88d21f13c26e252ef8878c5fd26d2
- dataset_manifest_sha256: 59b8fb207b4d129d8a1918819cf5b27c9e0e8572d07088253e1d9d7c892ed431
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'transient_gas_liquid_flowline', '--profile', 'smoke', '--out', '../smoke', '--geometries', '6', '--conditions', '1', '--epochs', '20', '--width', '24', '--code', '12', '--ensemble-heads', '4']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002', 'custom-0000005']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 3, 'validation': 1, 'locked': 2}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3808
```

### campaign_layered_biot_consolidation

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_layered_biot_consolidation')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_layered_biot_consolidation'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_layered_biot_consolidation

Actual original native research checkpoint, unqualified for deployment.

**Task:** Layered oedometric Biot reservoir consolidation

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_pa` | Pa |  |
| `vertical_displacement_m` | m |  |
| `vertical_strain` | 1 |  |
| `effective_compression_increment_pa` | Pa |  |
| `fluid_content_increment` | 1 |  |
| `peak_compaction_m` | m |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'thickness_m': [40.0, 60.0], 'area_m2': [300.0, 500.0], 'lower_fraction': [0.4, 0.65], 'lower_modulus_pa': [2000000000.0, 3000000000.0], 'upper_modulus_pa': [1500000000.0, 2200000000.0], 'lower_permeability_m2': [5e-16, 9e-16], 'upper_permeability_m2': [1.2e-15, 2e-15]}
- `operating`: {'initial_pressure_pa': [11000000.0, 13000000.0], 'depletion_pa': [2000000.0, 4000000.0], 'load_increment_pa': [400000.0, 1000000.0], 'hold_s': [1296000.0, 2419200.0], 'recovery_overpressure_fraction': [0.1, 0.3]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 6, "n_params": 12, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 3, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.07136064402328499 |
| locked/relative_l2 | 0.0694389823506188 |

## Cost
- trainable_parameters: 22998
- wall_time_s: 0.687

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_layered_biot_consolidation_data
- source_commit: 15585df8ecab498cff20e11d7fb5b097c5a5eeaf
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3809
- runtime_commit: d00f7cb
- checkpoint_sha256: aab46949bc8f87a00bd4f14546e22c18c0b0f146f259aa504116b979638c3194
- dataset_manifest_sha256: 57f80f32e6b5c47e41977d11732e63346dda24d4388e0196aa502d01b3e70ae0
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'layered_biot_consolidation', '--out', '../../industrial15_14/smoke', '--geometries', '6', '--conditions', '1', '--epochs', '60', '--width', '24', '--code', '12', '--attention-layers', '1', '--ensemble-heads', '3', '--holdout-fraction', '.4', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004', 'custom-0000005'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002']}, 'geometry_ids': {'train': [0, 1, 4, 5], 'validation': [3], 'locked': [2]}, 'design_count': {'train': 4, 'validation': 1, 'locked': 1}, 'geometry_count': {'train': 4, 'validation': 1, 'locked': 1}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3809
```

### campaign_integrated_pipe_integrity

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_integrated_pipe_integrity')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_integrated_pipe_integrity'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_integrated_pipe_integrity

Actual original native research checkpoint, unqualified for deployment.

**Task:** Integrated civil pipe thermal-hydraulic corrosion and pressure-cycle monitoring

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_pa` | Pa |  |
| `fluid_temperature_k` | K |  |
| `inner_wall_cell_temperature_k` | K |  |
| `remaining_thickness_m` | m |  |
| `inner_hoop_pa` | Pa |  |
| `damage_index` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [200.0, 280.0], 'inner_radius_m': [0.032, 0.038], 'wall_thickness_m': [0.01, 0.014]}
- `operating`: {'pressure_amplitude_pa': [600000.0, 1000000.0], 'pressure_head_pa': [20000.0, 40000.0], 'fluid_viscosity_pa_s': [1.0, 1.8], 'inlet_mean_k': [395.0, 420.0], 'inlet_amplitude_k': [12.0, 25.0], 'corrosion_activity': [0.65, 1.35], 'external_pressure_pa': [1500000.0, 2500000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 6, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.5569973056889388 |
| locked/relative_l2 | 0.4596777167373825 |

## Cost
- trainable_parameters: 23700
- wall_time_s: 0.555

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_integrated_pipe_integrity_data
- source_commit: a842957b69f7505f79031eafa29d795be5b84700
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3810
- runtime_commit: 860229c
- checkpoint_sha256: 271b20cf904269fcbb94c47daebe5a88ebfd17be891178b4cf6d975714c5fb62
- dataset_manifest_sha256: a558d0f2b43740f372a29712cec8912056f994707cbf631192e3484e5f4d2227
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'integrated_pipe_integrity', '--profile', 'smoke', '--out', '../smoke', '--geometries', '6', '--conditions', '1', '--epochs', '20', '--width', '24', '--code', '12', '--ensemble-heads', '4']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002', 'custom-0000005']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 3, 'validation': 1, 'locked': 2}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3810
```

### campaign_civil_plane_stress_tapered_coupon

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_plane_stress_tapered_coupon')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_civil_plane_stress_tapered_coupon'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_plane_stress_tapered_coupon

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil thin tapered laboratory tensile coupon

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux_m` | m |  |
| `uy_m` | m |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.3, 0.45], 'grip_width': [0.085, 0.13], 'gauge_ratio': [0.6, 0.8], 'thickness': [0.0015, 0.003]}
- `operating`: {'E': [50000000000.0, 100000000000.0], 'nu': [0.18, 0.32], 'traction_pa': [1000000.0, 2000000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.07182197284777744 |
| locked/relative_l2 | 0.2172481048704869 |

## Cost
- trainable_parameters: 64976
- wall_time_s: 3.533

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_plane_stress_tapered_coupon_data
- source_commit: a45ca5feddf20ccbd5c89339e3122d6590e7d673
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3916
- runtime_commit: 10b9a19
- checkpoint_sha256: 1c60b6ef4d9c8836880ff7f0b9d23e90b64b9b190b6ee96434a12f9857f2bfed
- dataset_manifest_sha256: 5d2cd7512716827143ff48e655fffaae18ad9c68b794dc6f7b2d0ad06822f01e
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3916
```

### campaign_academic_poisson_mixed

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_academic_poisson_mixed')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_academic_poisson_mixed'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_academic_poisson_mixed

Actual original native research checkpoint, unqualified for deployment.

**Task:** Academic mixed-boundary manufactured Poisson rectangle

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `scalar` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'Lx': [0.85, 1.4], 'Ly': [0.85, 1.4]}
- `operating`: {'amplitude': [0.6, 1.15], 'harmonic': [-0.25, 0.3], 'curvature': [-0.2, 0.3], 'offset': [-0.15, 0.2], 'contrast': [-0.2, 0.2]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.5580419194261789 |
| locked/relative_l2 | 0.46587423652206217 |

## Cost
- trainable_parameters: 29748
- wall_time_s: 1.844

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_academic_poisson_mixed_data
- source_commit: b90f0b6216b8c77bebf12965fe5cc432d485467e
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3917
- runtime_commit: a11c9b4
- checkpoint_sha256: 5aadae95d429cba276b55d5fda0071e39257f2697bc4e9dc1f72a6d67adcdaf6
- dataset_manifest_sha256: 7f52fcb9cf13bd28e801a866f7d6db908ff40438668d0f2e21a03853a49fe091
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'academic_poisson_mixed', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3917
```

### campaign_fredholm_separable_exp

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_fredholm_separable_exp')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_fredholm_separable_exp'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_fredholm_separable_exp

Actual original native research checkpoint, unqualified for deployment.

**Task:** Academic rank-one Fredholm exponential Nyström integral

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `scalar` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.85, 1.12], 'amplitude': [0.8, 1.3], 'exponent': [0.65, 1.35]}
- `operating`: {'lam': [-1.4, 1.9], 'perturbation': [-0.08, 0.08]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.1261794766824416 |
| locked/relative_l2 | 0.1685815498435792 |

## Cost
- trainable_parameters: 64684
- wall_time_s: 2.034

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_fredholm_separable_exp_data
- source_commit: ef476ad3e3058bd1d0d58bd346ffd4a7809a1e9b
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3897
- runtime_commit: 961834c
- checkpoint_sha256: 283835cd7673527339ed0ee9b81e67c36cec131ede9e2e663c722e7a4175028f
- dataset_manifest_sha256: 7a4fb89aa652eb6ac4d20f499496d01f9d803f7b22652d727fd549b129d2e902
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3897
```

### campaign_log_fredholm_product_integration

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_log_fredholm_product_integration')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_log_fredholm_product_integration'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_log_fredholm_product_integration

Actual original native research checkpoint, unqualified for deployment.

**Task:** Academic weakly singular logarithmic Fredholm product integration

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `scalar` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.8, 1.18], 'a': [0.8, 1.3], 'b': [0.18, 0.75]}
- `operating`: {'lam': [0.1, 0.7], 'curvature': [0.03, 0.28]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.08636623446121341 |
| locked/relative_l2 | 0.12205480137105 |

## Cost
- trainable_parameters: 64684
- wall_time_s: 1.91

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_log_fredholm_product_integration_data
- source_commit: 31466073d080b73620a66427c3ba46b05fa310d1
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3899
- runtime_commit: 3146607
- checkpoint_sha256: 2c793f20a631090b6ab6d6c048b9a30f9adf91bce6ba9c930581f027de72fd3f
- dataset_manifest_sha256: 9d075fbdb2f58878afe7d07bf7293da0257d9960205d2ef028905eaf3da6f7b8
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3899
```

### campaign_academic_harmonic_rectangle

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_academic_harmonic_rectangle')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_academic_harmonic_rectangle'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_academic_harmonic_rectangle

Actual original native research checkpoint, unqualified for deployment.

**Task:** Academic dimensionless harmonic Dirichlet rectangle

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `scalar` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.8, 1.5], 'height': [0.7, 1.3]}
- `operating`: {'amplitude': [0.4, 0.9], 'contrast': [-0.2, 0.3], 'offset': [-0.1, 0.15]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.468782677210025 |
| locked/relative_l2 | 0.6131331463941238 |

## Cost
- trainable_parameters: 64684
- wall_time_s: 5.623

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_academic_harmonic_rectangle_data
- source_commit: 86903b89c6711e03483bd93e4e550fadfff15bd7
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3903
- runtime_commit: 86903b8
- checkpoint_sha256: 29287becc56d16155a148537f302dd6e56b7f1e9d8af0e0b252965b4df309125
- dataset_manifest_sha256: 858a7f88595eafc681ea1d01320f7752825cc7acb4fda8aa39b3c0ded8d54885
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3903
```

### campaign_metal_rolling_bite_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_metal_rolling_bite_data', split='locked')
a = pp.datasets.design('campaign_metal_rolling_bite_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_metal_rolling_bite_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_metal_rolling_bite_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Localized thermomechanical roll-bite original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_metal_rolling_bite_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 26 file(s), 4.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 4 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 1 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3796

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3796


### campaign_steel_continuous_casting_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_steel_continuous_casting_data', split='locked')
a = pp.datasets.design('campaign_steel_continuous_casting_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_steel_continuous_casting_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_steel_continuous_casting_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# 3-D steel billet transient phase-change thermal transport original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_steel_continuous_casting_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 9 file(s), 1.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 3 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 2 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3797

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3797


### campaign_binary_phase_heat_treatment_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_binary_phase_heat_treatment_data', split='locked')
a = pp.datasets.design('campaign_binary_phase_heat_treatment_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_binary_phase_heat_treatment_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_binary_phase_heat_treatment_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Binary solid-state equilibrium and heat treatment original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_binary_phase_heat_treatment_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 12 file(s), 4.6 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 10 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3798

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3798


### campaign_refractory_recession_life_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_refractory_recession_life_data', split='locked')
a = pp.datasets.design('campaign_refractory_recession_life_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_refractory_recession_life_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_refractory_recession_life_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Receding refractory lining thermal and material-loss reference original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_refractory_recession_life_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 11 file(s), 3.1 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 3 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 2 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3799

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3799


### campaign_metal_layerwise_additive_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_metal_layerwise_additive_data', split='locked')
a = pp.datasets.design('campaign_metal_layerwise_additive_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_metal_layerwise_additive_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_metal_layerwise_additive_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Activated layerwise additive coupon original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_metal_layerwise_additive_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 17 file(s), 4.8 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 4 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 1 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3802

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3802


### campaign_machining_tool_wear_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_machining_tool_wear_data', split='locked')
a = pp.datasets.design('campaign_machining_tool_wear_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_machining_tool_wear_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_machining_tool_wear_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Cyclic machining insert thermal/wear research original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_machining_tool_wear_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 7 file(s), 1.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 3 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 2 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3803

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3803


### campaign_binary_compositional_displacement_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_binary_compositional_displacement_data', split='locked')
a = pp.datasets.design('campaign_binary_compositional_displacement_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_binary_compositional_displacement_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_binary_compositional_displacement_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Binary compositional displacement and sensible thermal transport original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_binary_compositional_displacement_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 13 file(s), 3.7 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 4 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 1 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3806

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3806


### campaign_transient_gas_liquid_flowline_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_transient_gas_liquid_flowline_data', split='locked')
a = pp.datasets.design('campaign_transient_gas_liquid_flowline_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_transient_gas_liquid_flowline_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_transient_gas_liquid_flowline_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Transient isothermal gas-liquid flowline original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_transient_gas_liquid_flowline_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 9 file(s), 1.9 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 3 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 2 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3808

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3808


### campaign_layered_biot_consolidation_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_layered_biot_consolidation_data', split='locked')
a = pp.datasets.design('campaign_layered_biot_consolidation_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_layered_biot_consolidation_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_layered_biot_consolidation_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Layered oedometric Biot reservoir consolidation original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_layered_biot_consolidation_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 10 file(s), 2.7 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 4 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 1 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3809

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3809


### campaign_integrated_pipe_integrity_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_integrated_pipe_integrity_data', split='locked')
a = pp.datasets.design('campaign_integrated_pipe_integrity_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_integrated_pipe_integrity_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_integrated_pipe_integrity_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Integrated civil pipe thermal-hydraulic corrosion and pressure-cycle monitoring original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_integrated_pipe_integrity_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 11 file(s), 3.0 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 3 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 2 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3810

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3810


### campaign_civil_plane_stress_tapered_coupon_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_plane_stress_tapered_coupon_data', split='locked')
a = pp.datasets.design('campaign_civil_plane_stress_tapered_coupon_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_plane_stress_tapered_coupon_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_plane_stress_tapered_coupon_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil thin tapered laboratory tensile coupon original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_plane_stress_tapered_coupon_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 9 file(s), 1.7 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3916

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3916


### campaign_academic_poisson_mixed_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_academic_poisson_mixed_data', split='locked')
a = pp.datasets.design('campaign_academic_poisson_mixed_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_academic_poisson_mixed_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_academic_poisson_mixed_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Academic mixed-boundary manufactured Poisson rectangle original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_academic_poisson_mixed_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 9 file(s), 1.8 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3917

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3917


### campaign_fredholm_separable_exp_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_fredholm_separable_exp_data', split='locked')
a = pp.datasets.design('campaign_fredholm_separable_exp_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_fredholm_separable_exp_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_fredholm_separable_exp_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Academic rank-one Fredholm exponential Nyström integral original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_fredholm_separable_exp_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 5 file(s), 0.3 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3897

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3897


### campaign_log_fredholm_product_integration_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_log_fredholm_product_integration_data', split='locked')
a = pp.datasets.design('campaign_log_fredholm_product_integration_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_log_fredholm_product_integration_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_log_fredholm_product_integration_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Academic weakly singular logarithmic Fredholm product integration original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_log_fredholm_product_integration_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 6 file(s), 0.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3899

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3899


### campaign_academic_harmonic_rectangle_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_academic_harmonic_rectangle_data', split='locked')
a = pp.datasets.design('campaign_academic_harmonic_rectangle_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_academic_harmonic_rectangle_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_academic_harmonic_rectangle_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Academic dimensionless harmonic Dirichlet rectangle original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_academic_harmonic_rectangle_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 2e9fddf414898743f6ba4a378e868973ac2f4611 (Hub not published) · 7 file(s), 1.0 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3903

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3903

## Additional preset research and compact oversized native evidence (batches 5–6)


### campaign_abstract_three_body_equilibrium

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_abstract_three_body_equilibrium')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_abstract_three_body_equilibrium'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_abstract_three_body_equilibrium

Actual original native research checkpoint, unqualified for deployment.

**Task:** Abstract dimensionless three-body equilibrium perturbation exercise

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `dx` | 1 |  |
| `dy` | 1 |  |
| `vx` | 1 |  |
| `vy` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'mass_fraction': [0.02, 0.035], 'dx': [0.006, 0.018], 'dy': [-0.018, -0.006]}
- `operating`: {'duration': [1.5, 2.5]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 4, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.5454554698965477 |
| locked/relative_l2 | 0.5734345651302872 |

## Cost
- trainable_parameters: 30048
- wall_time_s: 1.283

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_abstract_three_body_equilibrium_data
- source_commit: bf523a262132e436389c8c0100329c1456b42381
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3877
- runtime_commit: 4f22e24
- checkpoint_sha256: 95facea75523e3cc20e89f82cd7029e229ad495f6a244982ebfd9b06f99d0de2
- dataset_manifest_sha256: e78ab912bca1bc968ce7054fc4c0c256958e9b48cfb9cbdbb04c597145515e02
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'abstract_three_body_equilibrium', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3877
```

### campaign_heterogeneous_darcy3d

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_heterogeneous_darcy3d')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_heterogeneous_darcy3d'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_heterogeneous_darcy3d

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil heterogeneous aligned-anisotropic 3D Darcy pressure block

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_pa` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [10.0, 14.0], 'width_m': [5.0, 7.0], 'height_m': [3.0, 5.0], 'permeability_m2': [1.5e-13, 2.5e-13], 'contrast': [2.0, 4.0], 'anisotropy_y': [0.4, 0.7], 'anisotropy_z': [0.18, 0.35]}
- `operating`: {'viscosity_pa_s': [0.0008, 0.0012], 'pressure_drop_pa': [150000.0, 250000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 9, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.17088635120408124 |
| locked/relative_l2 | 0.1515284731864091 |

## Cost
- trainable_parameters: 29812
- wall_time_s: 3.489

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_heterogeneous_darcy3d_data
- source_commit: f162c9203a4500b4e958136c093716644b08ce15
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3879
- runtime_commit: 42e1508
- checkpoint_sha256: 2d42d506a53a21d1ac4e466391120bd7f769224e4bff11fe3517caf577522180
- dataset_manifest_sha256: eabc0347d1fe1ef01bc1e4fe3af9b9e78c57081db2152279dcc29cc223873022
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'heterogeneous_darcy3d', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3879
```

### campaign_civil_round_ac_conductor

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_round_ac_conductor')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_round_ac_conductor'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_round_ac_conductor

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil low-frequency AC round conductor internal RMS losses

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `current_real_a_m2` | A/m² |  |
| `current_imag_a_m2` | A/m² |  |
| `joule_w_m3` | W/m³ |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'radius_m': [0.006, 0.016], 'length_m': [0.3, 0.55], 'sigma_s_m': [35000000.0, 60000000.0]}
- `operating`: {'frequency_hz': [45.0, 65.0], 'current_rms_a': [3.0, 8.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 3, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.602997346568454 |
| locked/relative_l2 | 0.6736762785456644 |

## Cost
- trainable_parameters: 29948
- wall_time_s: 1.667

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_round_ac_conductor_data
- source_commit: 7a076327a952a5866829a30300aa1cb9a4c55181
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3885
- runtime_commit: d414141
- checkpoint_sha256: 1f9e5a127a618378a4097c861bff7d31e501ad769436a9ad2852c0c68cdffbd0
- dataset_manifest_sha256: 7c04b448a30793e3cf7b793e76862310321ce3c131126a65b9b2e90a926cdc1e
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_round_ac_conductor', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3885
```

### campaign_abstract_weak_integral_elliptic

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_abstract_weak_integral_elliptic')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_abstract_weak_integral_elliptic'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_abstract_weak_integral_elliptic

Actual original native research checkpoint, unqualified for deployment.

**Task:** Dimensionless academic scalar weak-integral elliptic exercise

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `scalar` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [1.0, 1.4], 'width': [0.7, 1.0], 'variation': [0.12, 0.28]}
- `operating`: {'amplitude': [0.65, 0.95], 'slope': [0.2, 0.4], 'reaction': [0.4, 1.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.19642279168904211 |
| locked/relative_l2 | 0.15639475408205814 |

## Cost
- trainable_parameters: 29716
- wall_time_s: 1.698

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_abstract_weak_integral_elliptic_data
- source_commit: 69c2044e0b097c8cdf1e06bcc811111f1e15bc29
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3887
- runtime_commit: 1bb48a5
- checkpoint_sha256: 4014d84a3be43930e429f7029b2fcf3604b3c1401a42b20f2e07c2ae851b5072
- dataset_manifest_sha256: 9ed29ecc755c00bee5a5f2a7cc9d0c1f01e9f850f0329ab410250682b812f67c
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'abstract_weak_integral_elliptic', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3887
```

### campaign_classroom_dielectric_differential

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_classroom_dielectric_differential')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_classroom_dielectric_differential'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_classroom_dielectric_differential

Actual original native research checkpoint, unqualified for deployment.

**Task:** Classroom static low-voltage differential dielectric scalar

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `potential_v` | V |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.85, 1.15], 'width': [0.65, 0.85], 'interface_fraction': [0.32, 0.67], 'eps_left': [1.5, 3.0], 'eps_right': [3.5, 6.0]}
- `operating`: {'voltage_v': [0.55, 1.0], 'perturbation': [0.03, 0.08]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.1326064816469555 |
| locked/relative_l2 | 0.2245026939221163 |

## Cost
- trainable_parameters: 29748
- wall_time_s: 2.87

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_classroom_dielectric_differential_data
- source_commit: f460d8a5a62dd974d40e7be58d5141dd2ced7d73
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3889
- runtime_commit: cb6b892
- checkpoint_sha256: d1b1c0cfd47d1854381d6d789e90ffa024786ee7de053c9d84e725eec4854613
- dataset_manifest_sha256: 723ae077e2b76e0bd37890f729f4bf5ad93a0e5692f15fc8a1b76284fbc5be85
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'classroom_dielectric_differential', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3889
```

### campaign_civil_rack_ventilation

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_rack_ventilation')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_civil_rack_ventilation'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_rack_ventilation

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil contained rack row reduced ventilation

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `u_m_s` | m/s |  |
| `v_m_s` | m/s |  |
| `pressure_pa` | Pa |  |
| `peak_temperature_rise_k` | K |  |
| `end_temperature_rise_k` | K |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'cold_width_m': [1.0, 1.4], 'hot_width_m': [0.9, 1.3], 'rack_depth_m': [0.85, 1.15], 'rack_pitch_width_m': [0.58, 0.72], 'bypass_m': [0.07, 0.14]}
- `operating`: {'supply_m3_s': [3.8, 5.2], 'rack_power_w': [10000.0, 15000.0], 'rack_alpha_pa_s_m2': [24.0, 36.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 5, "n_params": 8, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.1751748703575362 |
| locked/relative_l2 | 0.18398119637086546 |

## Cost
- trainable_parameters: 65612
- wall_time_s: 3.0

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_rack_ventilation_data
- source_commit: 7203f861abce8b2568530cc67c77d3ffdd955e18
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3880
- runtime_commit: 09231a2
- checkpoint_sha256: 38688ef7a517438b813bab4cece4278c116270a8e425ef5670a6b50b37f61e88
- dataset_manifest_sha256: 53956339ffee91d5bf800f367c57296f42341a7cd995f42c5211289c4ab3056d
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3880
```

### campaign_abstract_two_body_hamiltonian

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_abstract_two_body_hamiltonian')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_abstract_two_body_hamiltonian'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_abstract_two_body_hamiltonian

Actual original native research checkpoint, unqualified for deployment.

**Task:** Abstract isolated dimensionless two-mass Hamiltonian

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `x1` | dimensionless |  |
| `y1` | dimensionless |  |
| `vx1` | dimensionless |  |
| `vy1` | dimensionless |  |
| `x2` | dimensionless |  |
| `y2` | dimensionless |  |
| `vx2` | dimensionless |  |
| `vy2` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'scale': [0.8, 1.2], 'eccentricity': [0.08, 0.32]}
- `operating`: {'mass_fraction': [0.3, 0.48], 'angle': [-0.3, 0.3]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 8, "n_params": 4, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.23688018802892688 |
| locked/relative_l2 | 0.24776227070138657 |

## Cost
- trainable_parameters: 66008
- wall_time_s: 1.973

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_abstract_two_body_hamiltonian_data
- source_commit: 22c4891f3d884d2acc60c423d71c57d579316f70
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3901
- runtime_commit: 34c34dd
- checkpoint_sha256: 49cb1dcd9395f945dd94dc2b33b348e7cacce661c700ebfbb5fd67c6b7e9ad3c
- dataset_manifest_sha256: bb2671ffd9ef25a9bf5da10ca9070c6409d813c562bc5ab0f768fd8382ecc917
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3901
```

### campaign_classroom_static_wire

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_classroom_static_wire')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_classroom_static_wire'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_classroom_static_wire

Actual original native research checkpoint, unqualified for deployment.

**Task:** Low-current DC classroom scalar wire reference

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `az_wb_m` | Wb/m |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'radius_m': [0.0055, 0.0095], 'reference_radius_m': [0.027, 0.038]}
- `operating`: {'current_a': [0.08, 0.45]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 3, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.10324179186051502 |
| locked/relative_l2 | 0.10574175756648119 |

## Cost
- trainable_parameters: 64588
- wall_time_s: 8.096

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_classroom_static_wire_data
- source_commit: 16749ee37fa2deeed42984181151731a9dcfef4b
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3890
- runtime_commit: 1e9ef89
- checkpoint_sha256: 1bce1c724a3e5f08d30cc406dcfc719a606e1b43c946cd3fcabb3f6ba54a97dd
- dataset_manifest_sha256: 2cad20ce015cbed2a00e5cb974ba8d34ddf6f0a67a206a708dfa5b85aa1c6ada
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3890
```

### campaign_low_voltage_layered_dielectric

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_low_voltage_layered_dielectric')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_low_voltage_layered_dielectric'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_low_voltage_layered_dielectric

Actual original native research checkpoint, unqualified for deployment.

**Task:** Static classroom low-voltage two-layer scalar dielectric

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `potential_v` | V |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'width': [0.8, 1.2], 'interface': [0.3, 0.7]}
- `operating`: {'eps1': [1.2, 2.7], 'eps2': [2.8, 4.8], 'voltage': [0.2, 0.95]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.29493160731127105 |
| locked/relative_l2 | 0.44533567975953114 |

## Cost
- trainable_parameters: 64684
- wall_time_s: 8.092

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_low_voltage_layered_dielectric_data
- source_commit: 4651474c8b93dfb069fa9e183a5f0c70d304aebf
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3888
- runtime_commit: 2eac7a8
- checkpoint_sha256: 9fe0d76df0e8df11f470cb4dfc4b3b5dfec83ff8381a1dbef01c7e78f708734d
- dataset_manifest_sha256: 67bd39989ad48fecc4faf65eb40ea05517e908891dcf88244c7850681b0e444c
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3888
```

### campaign_abstract_rectangular_eigenvalues

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_abstract_rectangular_eigenvalues')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_abstract_rectangular_eigenvalues'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_abstract_rectangular_eigenvalues

Actual original native research checkpoint, unqualified for deployment.

**Task:** Pure dimensionless rectangular Dirichlet Laplacian eigenproblem

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `fundamental` | dimensionless |  |
| `lambda1` | dimensionless |  |
| `lambda2` | dimensionless |  |
| `lambda3` | dimensionless |  |
| `pair_density` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'width': [0.9, 1.1], 'height': [0.9, 1.1]}
- `operating`: {'height_scale': [0.95, 1.05]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 5, "n_params": 3, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.07361360224770339 |
| locked/relative_l2 | 0.09123828827223826 |

## Cost
- trainable_parameters: 65372
- wall_time_s: 8.558

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_abstract_rectangular_eigenvalues_data
- source_commit: aba10ff9b5cc4a881856f2ba333e95c41c48094e
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3886
- runtime_commit: 492ca80
- checkpoint_sha256: 16bbcfeab5a155de213e3ec5f30960c9d0809788329aa079ad26eaed71e21468
- dataset_manifest_sha256: 28b0cfe40d41585a1fa6ce0d466e72718a531ad58c47b82941f1d9dea1370347
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3886
```

### campaign_civil_stationary_building_box

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_stationary_building_box')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_civil_stationary_building_box'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_stationary_building_box

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil stationary hollow building structural coupon

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux_m` | m |  |
| `uy_m` | m |  |
| `uz_m` | m |  |
| `displacement_m` | m |  |
| `von_mises_pa` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [1.4, 1.8], 'width_m': [0.1, 0.14], 'height_m': [0.14, 0.18], 'wall_m': [0.007, 0.01]}
- `operating`: {'young_pa': [65000000000.0, 75000000000.0], 'poisson': [0.27, 0.33], 'distributed_load_n_m': [200.0, 450.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 5, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.35066047326245486 |
| locked/relative_l2 | 0.588072555604427 |

## Cost
- trainable_parameters: 65564
- wall_time_s: 15.622

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_stationary_building_box_data
- source_commit: 526c824e285c0900200a3efa0c0742e46cf0b4cc
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3851
- runtime_commit: df5b3af
- checkpoint_sha256: 2ee7d0341f9095baa117b9323aa4e327cd29ffe062bb51d67899e6eb1b86d9e4
- dataset_manifest_sha256: 0cc1ff9774caa28033925e7d9dac947d8e0e44687cb87e837b229bd817b08ca8
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_stationary_building_box', '--out', '../campaign', '--geometries', '10', '--conditions', '2', '--epochs', '80', '--width', '48', '--code', '24', '--attention-layers', '2', '--ensemble-heads', '4', '--holdout-fraction', '.3', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3851
```

### campaign_civil_stationary_air_utility

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_stationary_air_utility')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_civil_stationary_air_utility'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_stationary_air_utility

Actual original native research checkpoint, unqualified for deployment.

**Task:** Stationary civil compressed-air utility (time-encoded query)

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `receiver_pressure_pa` | Pa |  |
| `receiver_gas_temperature_k` | K |  |
| `mean_wall_temperature_k` | K |  |
| `receiver_mass_kg` | kg |  |
| `cumulative_compressor_work_j` | J |  |
| `cumulative_aftercooler_heat_j` | J |  |
| `cumulative_wall_heat_j` | J |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'barrel_length_m': [1.0, 1.4], 'inner_radius_m': [0.31, 0.36], 'wall_m': [0.005, 0.008]}
- `operating`: {'ambient_k': [290.0, 300.0], 'inlet_kg_s': [0.0034, 0.0042], 'demand_kg_s': [0.0016, 0.002], 'compressor_efficiency': [0.7, 0.8], 'cooler_ua_w_k': [5.0, 9.0], 'inner_h_w_m2_k': [5.0, 9.0], 'outer_h_w_m2_k': [4.0, 7.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 7, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.035714814127290447 |
| locked/relative_l2 | 0.04987301962228658 |

## Cost
- trainable_parameters: 66100
- wall_time_s: 3.767

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_stationary_air_utility_data
- source_commit: 4371e8253f8b92d39476397c2a1435331be1765f
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3854
- runtime_commit: 6c263ec
- checkpoint_sha256: 5dc05a02de2f86eb50ef941485c24e370d2b164931966bd5ff31029862ac64a3
- dataset_manifest_sha256: 08f47aa4345f043c19d0a3b7016d6fdc453a2328293ec9c37a220cb679925d12
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_stationary_air_utility', '--out', '../campaign', '--geometries', '10', '--conditions', '2', '--epochs', '80', '--width', '48', '--code', '24', '--attention-layers', '2', '--ensemble-heads', '4', '--holdout-fraction', '.3', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3854
```

### campaign_plate_fin_heatsink_conjugate

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_plate_fin_heatsink_conjugate')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_plate_fin_heatsink_conjugate'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_plate_fin_heatsink_conjugate

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil electronic power module conjugate plate-fin heatsink

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |
| `temperature_rise_k` | K |  |
| `axial_velocity_m_s` | m/s |  |
| `channel_pressure_drop_pa` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [0.075, 0.105], 'gap_m': [0.004, 0.006], 'fin_thickness_m': [0.0012, 0.0018], 'fin_height_m': [0.02, 0.032], 'base_thickness_m': [0.004, 0.007], 'heater_m': [0.02, 0.028]}
- `operating`: {'power_w': [15.0, 30.0], 'air_inlet_k': [293.0, 313.0], 'mean_velocity_m_s': [1.5, 2.5], 'metal_k_w_mk': [170.0, 215.0], 'tim_m2k_w': [5e-06, 2e-05], 'fin_contact_m2k_w': [0.0, 1e-05], 'ambient_h_w_m2k': [2.0, 8.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 13, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.06637084154023953 |
| locked/relative_l2 | 0.0725816070639521 |

## Cost
- trainable_parameters: 65656
- wall_time_s: 32.192

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_plate_fin_heatsink_conjugate_data
- source_commit: e8558117e5eebd2ec51fc5decb5841fc0c656841
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3840
- runtime_commit: d934f27
- checkpoint_sha256: 9446070e5be039bed950542a3ec841827e05200b1b66cfee840eb5c67f785c0c
- dataset_manifest_sha256: 71e9036c73c7368ef658be37f69aa70bf0e7282804e5041a90d8374529ae2b83
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'plate_fin_heatsink_conjugate', '--out', '../campaign', '--geometries', '10', '--conditions', '2', '--epochs', '80', '--width', '48', '--code', '24', '--attention-layers', '2', '--ensemble-heads', '4', '--holdout-fraction', '.3', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3840
```

### campaign_civil_stationary_duct_coupon

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_stationary_duct_coupon')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_stationary_duct_coupon'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_stationary_duct_coupon

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil stationary laboratory finite-span rectangular coupon

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `velocity_x_m_s` | m/s |  |
| `velocity_y_m_s` | m/s |  |
| `velocity_z_m_s` | m/s |  |
| `speed_m_s` | m/s |  |
| `pressure_gauge_pa` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [0.11, 0.14], 'height_m': [0.075, 0.095], 'width_m': [0.08, 0.105]}
- `operating`: {'inlet_speed_m_s': [0.0005, 0.001], 'density_kg_m3': [950.0, 1050.0], 'viscosity_pa_s': [1.8, 2.5]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 5, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.19832428743462197 |
| locked/relative_l2 | 0.18434444027047528 |

## Cost
- trainable_parameters: 30244
- wall_time_s: 4.162

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_stationary_duct_coupon_data
- source_commit: 8f7da1503663d797299a1cacda190e0d6755113a
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3850
- runtime_commit: 8f7da15
- checkpoint_sha256: 7089c49d0dc39dd00e2ba1fdbea0936f79212b8a98561b25882016d9e9d19c2b
- dataset_manifest_sha256: 6245d809151972a8470834fac699dd0dd4bd05e4f1b1bae373ad5872fc9b7a8b
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_stationary_duct_coupon', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3850
```

### campaign_civil_porous_screen_bank

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_porous_screen_bank')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_porous_screen_bank'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_porous_screen_bank

Actual original native research checkpoint, unqualified for deployment.

**Task:** Stationary civil porous ventilation screen specimen

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_gauge_pa` | Pa |  |
| `velocity_x_m_s` | m/s |  |
| `velocity_y_m_s` | m/s |  |
| `speed_m_s` | m/s |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [0.5, 0.7], 'height_m': [0.2, 0.3], 'depth_m': [0.08, 0.12]}
- `operating`: {'inlet_gauge_pa': [7.0, 15.0], 'bulk_permeability_m2': [8e-10, 1.2e-09], 'screen_permeability_m2': [8e-11, 1.2e-10], 'viscosity_pa_s': [1.6e-05, 2e-05]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.23571095288973695 |
| locked/relative_l2 | 0.2187062768750026 |

## Cost
- trainable_parameters: 30144
- wall_time_s: 2.74

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_porous_screen_bank_data
- source_commit: e7da1668bff1a3b0453ffd9dd797f8f760ee7c12
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3852
- runtime_commit: 754ecbd
- checkpoint_sha256: 6bc6bf43794f690b6da78a2681d49f2b82b09f4a1408252779abe2e3104165af
- dataset_manifest_sha256: 2387c4570d15d4301ae707f5855df6f2491cd5135283137e76f4c54b359d28e0
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_porous_screen_bank', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3852
```

### campaign_civil_stationary_flow_distributor

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_stationary_flow_distributor')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_stationary_flow_distributor'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_stationary_flow_distributor

Actual original native research checkpoint, unqualified for deployment.

**Task:** Stationary civil viscous laboratory flow distributor

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_pa` | Pa |  |
| `velocity_x_m_s` | m/s |  |
| `velocity_y_m_s` | m/s |  |
| `velocity_z_m_s` | m/s |  |
| `speed_m_s` | m/s |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [0.11, 0.14], 'height_m': [0.075, 0.1], 'width_m': [0.075, 0.1]}
- `operating`: {'inlet_pressure_pa': [0.003, 0.006], 'viscosity_pa_s': [1.8, 2.4], 'density_kg_m3': [950.0, 1050.0], 'upper_outlet_fraction': [0.05, 0.2]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 5, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.17386218660961833 |
| locked/relative_l2 | 0.20285678101450136 |

## Cost
- trainable_parameters: 30276
- wall_time_s: 7.31

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_stationary_flow_distributor_data
- source_commit: 7f789c11d6625e13c648f4bb5d1f0b89d4164e29
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3855
- runtime_commit: 3fc70c2
- checkpoint_sha256: 3c259b214950948e34e4b110c70db99347be3bc8e768a54385be48399672a708
- dataset_manifest_sha256: 5bc956112df60160f8111e86b32485b34023cce641e1edd498ad3628dbebc2a2
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_stationary_flow_distributor', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3855
```

### campaign_civil_agricultural_soil_bin

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_agricultural_soil_bin')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_agricultural_soil_bin'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_agricultural_soil_bin

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil agricultural smooth-wheel soil-bin contact

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_pa` | Pa |  |
| `shear_pa` | Pa |  |
| `horizontal_reaction_n` | N |  |
| `vertical_reaction_n` | N |  |
| `moment_nm` | N m |  |
| `shear_power_w` | W |  |
| `normal_traction_power_w` | W |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'radius_m': [0.23, 0.32], 'width_m': [0.12, 0.19]}
- `operating`: {'sinkage_fraction': [0.055, 0.13], 'slip': [0.05, 0.2], 'rotation_rad_s': [0.55, 0.85], 'cohesion_pa': [800.0, 1400.0], 'friction_deg': [23.0, 32.0], 'shear_length_m': [0.02, 0.035], 'cohesion_modulus_n_m2': [1000.0, 1500.0], 'friction_modulus_n_m3': [200000.0, 300000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 7, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.33870920636801416 |
| locked/relative_l2 | 0.3904207018134571 |

## Cost
- trainable_parameters: 30636
- wall_time_s: 4.835

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_agricultural_soil_bin_data
- source_commit: 102c39150386fb77c09894ff99d5bfc0ac21022e
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3867
- runtime_commit: 06315c2
- checkpoint_sha256: 6652afc2d461ab6daa0572102466dd748f3688bedc1c307b876a62633566d797
- dataset_manifest_sha256: c115992a9fb29058f88ebe7b974be783792272c85b7415d4fa2354f1284a9e5d
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_agricultural_soil_bin', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3867
```

### campaign_civil_shelf_bracket

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_shelf_bracket')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_shelf_bracket'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_shelf_bracket

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil static L-shaped shelf support elasticity

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux_m` | m |  |
| `uy_m` | m |  |
| `uz_m` | m |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'span_m': [0.3, 0.55], 'mount_m': [0.08, 0.12], 'arm_m': [0.065, 0.11], 'upright_m': [0.18, 0.32], 'depth_m': [0.09, 0.16]}
- `operating`: {'E': [60000000000.0, 110000000000.0], 'nu': [0.23, 0.34], 'traction_pa': [200000.0, 700000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 3, "n_params": 8, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.17780737880502215 |
| locked/relative_l2 | 0.3106295095947049 |

## Cost
- trainable_parameters: 30044
- wall_time_s: 1.966

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_shelf_bracket_data
- source_commit: a54fbb51f74c2e7b1f316d98c309f5a698ff9a6d
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3906
- runtime_commit: eafe560
- checkpoint_sha256: cc56a764a5b7f3f0b6c7fefc9acef7e2d78156b5041366984e1e3a323e5f79b2
- dataset_manifest_sha256: 4ab8713b9bb4d591159a3d63741550d1305c69937f09aa1c6fbe9e0cb3979f9d
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_shelf_bracket', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3906
```

### campaign_civil_lining_thermal_bridges

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_lining_thermal_bridges')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_lining_thermal_bridges'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_lining_thermal_bridges

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil multilayer refractory lining with staggered thermal bridges

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'width_m': [0.85, 1.2], 'thickness_m': [0.35, 0.55], 'seam_fraction': [0.025, 0.075]}
- `operating`: {'seam_ratio': [1.5, 7.0], 'T_hot': [1100.0, 1500.0], 'T_cold': [300.0, 400.0], 'conductivity_scale': [0.8, 1.2]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.1338661578162907 |
| locked/relative_l2 | 0.1293505977712249 |

## Cost
- trainable_parameters: 29748
- wall_time_s: 2.658

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_lining_thermal_bridges_data
- source_commit: 82445ff580575e3690b0de56462f921ed91356bf
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3919
- runtime_commit: 4912754
- checkpoint_sha256: e8470c939c99b79b414fdb96920c7c705dc1db4fdfff8494b1a423cd9bb22639
- dataset_manifest_sha256: aa844eb89a80e12537ffb9eef15675e10742c52e63fc2ba97282130335df679b
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_lining_thermal_bridges', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3919
```

### campaign_academic_annular_harmonic

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_academic_annular_harmonic')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_academic_annular_harmonic'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_academic_annular_harmonic

Actual original native research checkpoint, unqualified for deployment.

**Task:** Abstract bounded planar annular scalar harmonic exercise

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `scalar` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'inner': [0.65, 1.15], 'ratio': [1.5, 2.6]}
- `operating`: {'amplitude': [0.65, 1.25], 'outer_wave': [-0.5, 0.6], 'offset': [-0.3, 0.3], 'third': [-0.25, 0.25]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.6227747572474601 |
| locked/relative_l2 | 0.4872881007396947 |

## Cost
- trainable_parameters: 29716
- wall_time_s: 2.524

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_academic_annular_harmonic_data
- source_commit: e25f3dc345f63f94b9d1453b3bb5f5bcc312d473
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3921
- runtime_commit: ee74ed8
- checkpoint_sha256: c2effce8382e7142b1d5ad36482d63e7790de2a41a841dde9b70c9594b74dded
- dataset_manifest_sha256: 3ffbe6326ef99ac77f1901df01ff79109ef9f3d0334fb0bad668e8df9d32ba01
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'academic_annular_harmonic', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3921
```

### campaign_exchanger_cht_expanded

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_exchanger_cht_expanded')
out = model.predict_case('custom-0000008', split='locked')
print(pp.zoo.evaluate('campaign_exchanger_cht_expanded'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_exchanger_cht_expanded

Actual original native research checkpoint, unqualified for deployment.

**Task:** Concentric exchanger: transient conjugate heat transfer

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'inner_radius_m': [0.008, 0.012], 'wall_thickness_m': [0.0015, 0.0025], 'cold_gap_m': [0.01, 0.014], 'length_m': [0.06, 0.1]}
- `operating`: {'hot_mass_kg_s': [0.0025, 0.0035], 'cold_mass_kg_s': [0.004, 0.007], 'hot_inlet_k': [318.0, 330.0], 'cold_inlet_k': [288.0, 300.0], 'wall_conductivity_w_m_k': [12.0, 20.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 1, "n_params": 9, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 64, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.01521976770197103 |
| locked/relative_l2 | 0.01637869876600926 |

## Cost
- trainable_parameters: 70292
- wall_time_s: 29.395

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_exchanger_cht_expanded_data
- source_commit: ad86be18a66b4764b3b30f5b8217481046a232ed
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
- runtime_commit: 3285a0e54
- checkpoint_sha256: 9674c4ccd6d4c2b0be710128ee52ad6c4fee9b3e374f5fd9b20fa388b82451b3
- dataset_manifest_sha256: 8b108c5ea7227cf37633a1337769b252eec6cb6da7b017cf4f22d9af62548d86
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'exchanger_cht', '--out', '[RUNTIME_LOCATOR_REDACTED]', '--geometries', '24', '--conditions', '2', '--epochs', '240', '--seed', '20270123', '--width', '64']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000018', 'custom-0000019', 'custom-0000022', 'custom-0000023', 'custom-0000024', 'custom-0000025', 'custom-0000030', 'custom-0000031', 'custom-0000036', 'custom-0000037', 'custom-0000038', 'custom-0000039', 'custom-0000042', 'custom-0000043'], 'validation': ['custom-0000012', 'custom-0000013', 'custom-0000014', 'custom-0000015', 'custom-0000020', 'custom-0000021', 'custom-0000028', 'custom-0000029', 'custom-0000040', 'custom-0000041', 'custom-0000044', 'custom-0000045'], 'locked': ['custom-0000008', 'custom-0000009', 'custom-0000016', 'custom-0000017', 'custom-0000026', 'custom-0000027', 'custom-0000032', 'custom-0000033', 'custom-0000034', 'custom-0000035', 'custom-0000046', 'custom-0000047']}, 'geometry_ids': {'train': [0, 1, 2, 3, 5, 9, 11, 12, 15, 18, 19, 21], 'validation': [6, 7, 10, 14, 20, 22], 'locked': [4, 8, 13, 16, 17, 23]}, 'design_count': {'train': 24, 'validation': 12, 'locked': 12}, 'geometry_count': {'train': 12, 'validation': 6, 'locked': 6}, 'locked_used_for_selection': False}
- archive_prefix: exchanger_expanded/
- original_summary_verdict: REVIEW

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
```

### campaign_automotive_impact_smoke

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_automotive_impact_smoke')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_automotive_impact_smoke'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_automotive_impact_smoke

Actual original native research checkpoint, unqualified for deployment.

**Task:** Guided elastic automotive coupon impact, fixed normalized snapshot

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `vx` | m/s |  |
| `sigma_xx` | Pa |  |
| `kinetic_energy_density` | J/m^3 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.08, 0.12], 'width': [0.018, 0.024], 'depth': [0.018, 0.024]}
- `operating`: {'young_modulus': [80000000.0, 120000000.0], 'density': [900.0, 1100.0], 'speed': [1.5, 2.5]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.6132421331467888 |
| locked/relative_l2 | 0.5694603832425376 |

## Cost
- trainable_parameters: 30112
- wall_time_s: 0.943

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_automotive_impact_smoke_data
- source_commit: ad86be18a66b4764b3b30f5b8217481046a232ed
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
- runtime_commit: 90303a133
- checkpoint_sha256: 5847652161ed68890f28c4e286c9002dee86f712fbbfe078ab92edd801b25a71
- dataset_manifest_sha256: d4a8e522a451232ec766d4ee6cc00da4b1a5a038145fee710be31437fd5cbc64
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'automotive_impact', '--out', '../industrial-lpm-results/structural/automotive_impact', '--geometries', '6', '--conditions', '2', '--epochs', '20']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000008', 'custom-0000009'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: structural/automotive_impact/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
```

### campaign_automotive_impact_expanded

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_automotive_impact_expanded')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_automotive_impact_expanded'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_automotive_impact_expanded

Actual original native research checkpoint, unqualified for deployment.

**Task:** Guided elastic automotive coupon impact, fixed normalized snapshot

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `vx` | m/s |  |
| `sigma_xx` | Pa |  |
| `kinetic_energy_density` | J/m^3 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.08, 0.12], 'width': [0.018, 0.024], 'depth': [0.018, 0.024]}
- `operating`: {'young_modulus': [80000000.0, 120000000.0], 'density': [900.0, 1100.0], 'speed': [1.5, 2.5]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 6, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 64, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.13336441277123795 |
| locked/relative_l2 | 0.16195245864060204 |

## Cost
- trainable_parameters: 70880
- wall_time_s: 5.439

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_automotive_impact_expanded_data
- source_commit: ad86be18a66b4764b3b30f5b8217481046a232ed
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
- runtime_commit: 3285a0e54
- checkpoint_sha256: 7987373de755bf136cba1a30a180b23daeab25d55e0144ed32f09e9218ab0dec
- dataset_manifest_sha256: d476b390757fd82401dc007ca24cf8a3d545dcaa5813d548f13cbc0d90e37471
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'automotive_impact', '--out', '../industrial-lpm-results/structural/expanded/automotive_impact', '--geometries', '24', '--conditions', '2', '--epochs', '200', '--seed', '7302', '--width', '64']}
- split: {'labels': {'train': ['custom-0000002', 'custom-0000003', 'custom-0000010', 'custom-0000011', 'custom-0000012', 'custom-0000013', 'custom-0000018', 'custom-0000019', 'custom-0000020', 'custom-0000021', 'custom-0000026', 'custom-0000027', 'custom-0000028', 'custom-0000029', 'custom-0000030', 'custom-0000031', 'custom-0000032', 'custom-0000033', 'custom-0000034', 'custom-0000035', 'custom-0000042', 'custom-0000043', 'custom-0000046', 'custom-0000047'], 'validation': ['custom-0000004', 'custom-0000005', 'custom-0000008', 'custom-0000009', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000036', 'custom-0000037', 'custom-0000044', 'custom-0000045'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000006', 'custom-0000007', 'custom-0000022', 'custom-0000023', 'custom-0000024', 'custom-0000025', 'custom-0000038', 'custom-0000039', 'custom-0000040', 'custom-0000041']}, 'geometry_ids': {'train': [1, 5, 6, 9, 10, 13, 14, 15, 16, 17, 21, 23], 'validation': [2, 4, 7, 8, 18, 22], 'locked': [0, 3, 11, 12, 19, 20]}, 'design_count': {'train': 24, 'validation': 12, 'locked': 12}, 'geometry_count': {'train': 12, 'validation': 6, 'locked': 6}, 'locked_used_for_selection': False}
- archive_prefix: structural/expanded/automotive_impact/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790
```

### campaign_elastoplastic_coupon_expanded

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_elastoplastic_coupon_expanded')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_elastoplastic_coupon_expanded'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_elastoplastic_coupon_expanded

Actual original native research checkpoint, unqualified for deployment.

**Task:** Controlled implicit dynamic elastoplastic coupon, final free unloaded state

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `equivalent_plastic_strain` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.045, 0.055], 'width': [0.009, 0.011], 'depth': [0.009, 0.011]}
- `operating`: {'young_modulus': [1800000000.0, 2200000000.0], 'yield_stress': [9000000.0, 11000000.0], 'hardening_modulus': [80000000.0, 120000000.0], 'peak_compression': [0.014, 0.016]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 7, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.07623050671249344 |
| locked/relative_l2 | 0.06137469249563483 |

## Cost
- trainable_parameters: 29880
- wall_time_s: 2.62

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_elastoplastic_coupon_expanded_data
- source_commit: a8fbd1c5898826bc7b2fdbf58c2fba67883e4f66
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791
- runtime_commit: eab950794
- checkpoint_sha256: b1cd6e11057c5d915fad2095b88a3d76fb4f72f430d85587ea6b2d29c1ca214c
- dataset_manifest_sha256: a1ab733a2f0c3c43d64629ad3350866b6f979090b5e4b76b8d746f246304d722
- environment: {'python': '3.13.5', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'openfoam': 'v1912', 'calculix': 'This is Version 2.20'}, 'argv': ['--case', 'elastoplastic_coupon', '--out', '[RUNTIME_LOCATOR_REDACTED]', '--geometries', '24', '--conditions', '2', '--epochs', '200', '--seed', '2028', '--width', '32']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000012', 'custom-0000013', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019', 'custom-0000020', 'custom-0000021', 'custom-0000026', 'custom-0000027', 'custom-0000032', 'custom-0000033', 'custom-0000034', 'custom-0000035', 'custom-0000044', 'custom-0000045', 'custom-0000046', 'custom-0000047'], 'validation': ['custom-0000006', 'custom-0000007', 'custom-0000008', 'custom-0000009', 'custom-0000022', 'custom-0000023', 'custom-0000024', 'custom-0000025', 'custom-0000038', 'custom-0000039', 'custom-0000040', 'custom-0000041'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011', 'custom-0000028', 'custom-0000029', 'custom-0000030', 'custom-0000031', 'custom-0000036', 'custom-0000037', 'custom-0000042', 'custom-0000043']}, 'geometry_ids': {'train': [0, 1, 6, 7, 8, 9, 10, 13, 16, 17, 22, 23], 'validation': [3, 4, 11, 12, 19, 20], 'locked': [2, 5, 14, 15, 18, 21]}, 'design_count': {'train': 24, 'validation': 12, 'locked': 12}, 'geometry_count': {'train': 12, 'validation': 6, 'locked': 6}, 'locked_used_for_selection': False}
- archive_prefix: elastoplastic_expanded/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791
```

### campaign_civil_full_ship_smoke

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_full_ship_smoke')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_civil_full_ship_smoke'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_full_ship_smoke

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil full cargo ship supported hull

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `uy` | m |  |
| `uz` | m |  |
| `von_mises` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [90.0, 110.0], 'beam_m': [14.0, 18.0], 'depth_m': [8.0, 10.0], 'effective_plate_thickness_m': [0.045, 0.065], 'bow_rise_m': [1.1, 2.0], 'deckhouse_height_m': [3.5, 5.0]}
- `operating`: {'young_modulus_pa': [195000000000.0, 215000000000.0], 'poisson_ratio': [0.26, 0.31], 'draft_m': [4.0, 6.0], 'deck_cargo_pressure_pa': [10000.0, 25000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 16, "code": 16, "n_heads": 2, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 1.3518673015729392 |
| locked/relative_l2 | 1.216650199175007 |

## Cost
- trainable_parameters: 18328
- wall_time_s: 6.732

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_full_ship_smoke_data
- source_commit: 6d284703940e5a136af1f6e606512293ec71bdd1
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
- runtime_commit: 6891dda
- checkpoint_sha256: 798e68b862b82f0b82d3c06ad3f8d2c82935de71af29b9d92ceddda9bbfac756
- dataset_manifest_sha256: 6bc08ed5846b261d6e7c2119d5d62033427948e745c1e22375192b4a184ebed9
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'calculix': 'This is Version 2.20'}, 'argv': []}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000008', 'custom-0000009'], 'validation': ['custom-0000006', 'custom-0000007'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000010', 'custom-0000011']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: lpm_ship/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
```

### campaign_civil_full_ship_80epochs

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_full_ship_80epochs')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_civil_full_ship_80epochs'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_full_ship_80epochs

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil full cargo ship supported hull

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `uy` | m |  |
| `uz` | m |  |
| `von_mises` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [90.0, 110.0], 'beam_m': [14.0, 18.0], 'depth_m': [8.0, 10.0], 'effective_plate_thickness_m': [0.045, 0.065], 'bow_rise_m': [1.1, 2.0], 'deckhouse_height_m': [3.5, 5.0]}
- `operating`: {'young_modulus_pa': [195000000000.0, 215000000000.0], 'poisson_ratio': [0.26, 0.31], 'draft_m': [4.0, 6.0], 'deck_cargo_pressure_pa': [10000.0, 25000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.755390551275874 |
| locked/relative_l2 | 0.6932220304970623 |

## Cost
- trainable_parameters: 30240
- wall_time_s: 94.852

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_full_ship_80epochs_data
- source_commit: 6d284703940e5a136af1f6e606512293ec71bdd1
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
- runtime_commit: 6891dda
- checkpoint_sha256: 27f94684a5e59edcb80f0dc40bf40e34abd84f396acb521861486b41166480b1
- dataset_manifest_sha256: 7ac648854ab32ad7536c4bfdf905a556d70311cf348eb430fbdf07a101fefea1
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': []}
- split: {'labels': {'train': ['custom-0000006', 'custom-0000007', 'custom-0000008', 'custom-0000009', 'custom-0000010', 'custom-0000011'], 'validation': ['custom-0000002', 'custom-0000003'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000004', 'custom-0000005']}, 'geometry_ids': {'train': [3, 4, 5], 'validation': [1], 'locked': [0, 2]}, 'design_count': {'train': 6, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
```

### campaign_automotive_full_car_impact

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_automotive_full_car_impact')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_automotive_full_car_impact'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_automotive_full_car_impact

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil full-length passenger-car equivalent body early-contact low-speed impact

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `ux` | m |  |
| `uy` | m |  |
| `uz` | m |  |
| `vx` | m/s |  |
| `von_mises` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [4.15, 4.55], 'width_m': [1.72, 1.92], 'height_m': [1.38, 1.55], 'equivalent_skin_m': [0.026, 0.032], 'cabin_ratio': [0.96, 1.04]}
- `operating`: {'young_modulus_pa': [2000000000.0, 4000000000.0], 'density_kg_m3': [1700.0, 2500.0], 'speed_m_s': [1.5, 2.5]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 5, "n_params": 8, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 16, "code": 16, "n_heads": 2, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.9469029391793959 |
| locked/relative_l2 | 0.9493879061049632 |

## Cost
- trainable_parameters: 18330
- wall_time_s: 1.136

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_automotive_full_car_impact_data
- source_commit: 6d284703940e5a136af1f6e606512293ec71bdd1
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
- runtime_commit: 6891dda
- checkpoint_sha256: eefdb46d66ffcfdbb93310ab37d52ddfefd295328f01a13251c618232efcf336
- dataset_manifest_sha256: aebc5efe92b4f95ce059c4ceb329354f8ca6c94ed514dab6d6959e41997e84ac
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {'calculix': 'This is Version 2.20'}, 'argv': ['artifacts/lpm-campaign-resumed/native', 'artifacts/lpm-parallel', 'artifacts/lpm-final']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002', 'custom-0000005']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 3, 'validation': 1, 'locked': 2}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794
```

### campaign_sheet_punch_springback

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_sheet_punch_springback')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_sheet_punch_springback'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_sheet_punch_springback

Actual original native research checkpoint, unqualified for deployment.

**Task:** Local sheet bending and springback

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `uz_loaded_m` | m |  |
| `uz_residual_m` | m |  |
| `equivalent_plastic_strain` | 1 |  |
| `sigma_xx` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [0.035, 0.045], 'width_m': [0.01, 0.014], 'thickness_m': [0.0018, 0.0024], 'punch_radius_m': [0.014, 0.02]}
- `operating`: {'young_modulus_pa': [185000000000.0, 210000000000.0], 'poisson_ratio': [0.27, 0.32], 'yield_stress_pa': [250000000.0, 350000000.0], 'hardening_modulus_pa': [700000000.0, 1500000000.0], 'punch_travel_fraction': [0.075, 0.1]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 9, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 3, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 1.0173909449154126 |
| locked/relative_l2 | 1.0108768218127375 |

## Cost
- trainable_parameters: 22776
- wall_time_s: 1.328

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_sheet_punch_springback_data
- source_commit: 55522ae7419e0f3d3b4d34cf0cca23618233deee
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3800
- runtime_commit: 55522ae
- checkpoint_sha256: e79f7d9eb6a0738ab7edb3213362cfb43ff6a95294936783a333e495abd437a7
- dataset_manifest_sha256: 11f3776547db703a15ee9196e58328b2b14ddb090f88269c0f63f2a017a4db24
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'sheet_punch_springback', '--out', '../../industrial15_06/smoke', '--geometries', '6', '--conditions', '1', '--epochs', '60', '--width', '24', '--code', '12', '--attention-layers', '1', '--ensemble-heads', '3', '--holdout-fraction', '.4', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004', 'custom-0000005'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002']}, 'geometry_ids': {'train': [0, 1, 4, 5], 'validation': [3], 'locked': [2]}, 'design_count': {'train': 4, 'validation': 1, 'locked': 1}, 'geometry_count': {'train': 4, 'validation': 1, 'locked': 1}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3800
```

### campaign_civil_virtual_pulse_echo

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_virtual_pulse_echo')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_civil_virtual_pulse_echo'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_virtual_pulse_echo

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil virtual pulse-echo coupon

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `echo_peak_pa` | Pa |  |
| `echo_peak_time_s` | s |  |
| `echo_rms_pa` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'width_m': [0.054, 0.066], 'depth_m': [0.027, 0.033], 'defect_x_fraction': [0.38, 0.62], 'defect_depth_fraction': [0.4, 0.58], 'defect_radius_m': [0.0025, 0.0038]}
- `operating`: {'background_speed_m_s': [4800.0, 5200.0], 'inclusion_speed_ratio': [0.68, 0.85], 'inclusion_density_ratio': [0.35, 0.65], 'frequency_hz': [650000.0, 750000.0], 'source_amplitude_pa': [80000.0, 120000.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 2, "n_fields": 3, "n_params": 10, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 3, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.9532863921602986 |
| locked/relative_l2 | 1.47002319365316 |

## Cost
- trainable_parameters: 22093
- wall_time_s: 0.964

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_virtual_pulse_echo_data
- source_commit: ec17efd8c9c06a894d25121344009a10d264086d
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3804
- runtime_commit: 7e88053
- checkpoint_sha256: 5b306fcd1c6441b467853c5b2e2faba9457ed658060628d4d5beb5a727d0ad34
- dataset_manifest_sha256: 2b53810c88f917b70741f1fa8c5f738b286aa153ebf2a00ede636b863daa0633
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_virtual_pulse_echo', '--out', '../../industrial15_10/smoke', '--geometries', '6', '--conditions', '1', '--epochs', '60', '--width', '24', '--code', '12', '--attention-layers', '1', '--ensemble-heads', '3', '--holdout-fraction', '.4', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004', 'custom-0000005'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002']}, 'geometry_ids': {'train': [0, 1, 4, 5], 'validation': [3], 'locked': [2]}, 'design_count': {'train': 4, 'validation': 1, 'locked': 1}, 'geometry_count': {'train': 4, 'validation': 1, 'locked': 1}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3804
```

### campaign_multipass_welding_section

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_multipass_welding_section')
out = model.predict_case('custom-0000002', split='locked')
print(pp.zoo.evaluate('campaign_multipass_welding_section'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_multipass_welding_section

Actual original native research checkpoint, unqualified for deployment.

**Task:** Multipass moving heat-source and longitudinal section plasticity

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `peak_temperature_k` | K |  |
| `above_threshold_s` | s |  |
| `section_sigma_xx_pa` | Pa |  |
| `accumulated_plastic_strain` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [0.16, 0.2], 'width_m': [0.07, 0.09], 'thickness_m': [0.007, 0.01]}
- `operating`: {'electrical_power_w': [3000.0, 4000.0], 'speed_m_s': [0.004, 0.007], 'interpass_s': [10.0, 25.0], 'pass_spacing_m': [0.007, 0.013], 'cooling_s': [1400.0, 1750.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 8, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 24, "code": 12, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.9834553827851693 |
| locked/relative_l2 | 0.9837398533808123 |

## Cost
- trainable_parameters: 23452
- wall_time_s: 0.804

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_multipass_welding_section_data
- source_commit: 192a7556a27a8ecbce34d763e23309b808dc8504
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3801
- runtime_commit: a0cbe4a
- checkpoint_sha256: b51df3b4952da823785621491a663b1cf82544d93aebc4d6e989160173f285e9
- dataset_manifest_sha256: 59078613023b61d659192b1f1da9fd23b8cfeb43d52fca7b527f20138e1bdc80
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'multipass_welding_section', '--profile', 'smoke', '--out', '../smoke', '--geometries', '6', '--conditions', '1', '--epochs', '20', '--width', '24', '--code', '12', '--ensemble-heads', '4']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000004'], 'validation': ['custom-0000003'], 'locked': ['custom-0000002', 'custom-0000005']}, 'geometry_ids': {'train': [0, 1, 4], 'validation': [3], 'locked': [2, 5]}, 'design_count': {'train': 3, 'validation': 1, 'locked': 2}, 'geometry_count': {'train': 3, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: smoke/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3801
```

### campaign_shell_tube_cooler_baffled

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_shell_tube_cooler_baffled')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_shell_tube_cooler_baffled'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_shell_tube_cooler_baffled

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil baffled two-pass shell-and-tube cooler

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `temperature_k` | K |  |
| `startup_temperature_k` | K |  |
| `path_pressure_loss_pa` | Pa |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'shell_id_m': [0.49, 0.55], 'tube_od_m': [0.018, 0.0195], 'tube_wall_m': [0.0014, 0.0018], 'pitch_ratio': [1.22, 1.29], 'length_m': [4.2, 5.0], 'baffle_cut': [0.22, 0.28]}
- `operating`: {'hot_mass_kg_s': [16.0, 24.0], 'cold_mass_kg_s': [20.0, 28.0], 'hot_inlet_k': [316.0, 330.0], 'cold_inlet_k': [296.0, 307.0], 'wall_k_w_mk': [40.0, 60.0], 'hot_fouling_m2k_w': [4e-05, 0.00015], 'cold_fouling_m2k_w': [8e-05, 0.00024]}

## Known limitations

- Native conservative row-mixed finite-volume thermal network plus Bell-Delaware/Darcy hydraulic closures; no resolved 3-D CFD or plant calibration. Cumulative allocated path pressure estimate poorly predicted, surrogate rejected.
- standard deviation between the bagged ensemble heads, not a confidence level
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 3, "n_params": 13, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.7360149417609272 |
| locked/relative_l2 | 0.7524750000927258 |

## Cost
- trainable_parameters: 65460
- wall_time_s: 21.095

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_shell_tube_cooler_baffled_data
- source_commit: f8d2cb87fe0e3af007a04d942d466407437c91f6
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3831
- runtime_commit: d0ee38d
- checkpoint_sha256: 3d16f78555a3812334837793b44d07e2d4c1e6237cb70aaefae2acf4940ea330
- dataset_manifest_sha256: b803477952c89d72b8ab4fc3107439c8ed27ff1dd95ffb0a5433e99e417c6f00
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign_stratified']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign_stratified/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3831
```

### campaign_civil_water_main_transient

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_civil_water_main_transient')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_civil_water_main_transient'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_civil_water_main_transient

Actual original native research checkpoint, unqualified for deployment.

**Task:** Civil elevated elastic water-main valve transient

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `pressure_abs_pa` | Pa |  |
| `minimum_pressure_abs_pa` | Pa |  |
| `maximum_pressure_abs_pa` | Pa |  |
| `final_flow_m3_s` | m3/s |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length_m': [900.0, 1500.0], 'diameter_m': [0.42, 0.56], 'thickness_m': [0.008, 0.011], 'rise_m': [3.0, 13.0], 'elevation_amplitude_m': [4.0, 12.0], 'lateral_amplitude_m': [22.0, 42.0]}
- `operating`: {'initial_velocity_m_s': [0.45, 0.8], 'friction_factor': [0.014, 0.022], 'upstream_head_m': [80.0, 110.0], 'downstream_head_m': [15.0, 30.0], 'closure_time_s': [6.0, 10.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 4, "n_params": 11, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.10233418334872753 |
| locked/relative_l2 | 0.09535237018903979 |

## Cost
- trainable_parameters: 65560
- wall_time_s: 4.119

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_civil_water_main_transient_data
- source_commit: c910304d620d137728e57eea86280d7246ec99b0
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3833
- runtime_commit: 3a55acf
- checkpoint_sha256: 1baafbcdd5771a0c1be8c94da96b8a503c5e63248f9b726453345d56093bb47b
- dataset_manifest_sha256: cc3946cc4977850a801d38d906fdf7bd252c16a3c44f5566df7440d37955d01e
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'civil_water_main_transient', '--out', '../campaign', '--geometries', '10', '--conditions', '2', '--epochs', '80', '--width', '48', '--code', '24', '--attention-layers', '2', '--ensemble-heads', '4', '--holdout-fraction', '.3', '--locked-fraction', '.5']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: campaign/
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3833
```

### campaign_abstract_bounded_weak_parameter_integral

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_abstract_bounded_weak_parameter_integral')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_abstract_bounded_weak_parameter_integral'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_abstract_bounded_weak_parameter_integral

Actual original native research checkpoint, unqualified for deployment.

**Task:** Abstract bounded weak-parameter scalar integral

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `integral` | 1 |  |
| `remainder` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'length': [0.8, 1.3]}
- `operating`: {'alpha': [0.08, 0.24], 'amplitude': [0.6, 1.0]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 3, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.09752092427247303 |
| locked/relative_l2 | 0.12042870209763931 |

## Cost
- trainable_parameters: 64784
- wall_time_s: 1.917

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_abstract_bounded_weak_parameter_integral_data
- source_commit: 9e12184f453bf6796e16e5458e6157aa1b38cfa1
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3922
- runtime_commit: c1ebfbc
- checkpoint_sha256: 8814561fdef0776594cffcc5c397d4f3a2a193cc42b49b7339b68bcd86f151fd
- dataset_manifest_sha256: 3dc3846614d56d144d1dabe39e1b97551e3bc1a649688c640fd61756022e0018
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3922
```

### campaign_academic_disk_radial

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_academic_disk_radial')
out = model.predict_case('custom-0000000', split='locked')
print(pp.zoo.evaluate('campaign_academic_disk_radial'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_academic_disk_radial

Actual original native research checkpoint, unqualified for deployment.

**Task:** Academic normalized radial thin-disc profile

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `flux` | dimensionless |  |
| `temperature` | dimensionless |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'outer': [4.0, 25.0]}
- `operating`: {'source_scale': [0.75, 1.25], 'inner_flux': [0.0, 0.025]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 2, "n_params": 3, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 32, "code": 16, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 1, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.13692182406532663 |
| locked/relative_l2 | 0.10855550694307549 |

## Cost
- trainable_parameters: 29752
- wall_time_s: 1.509

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_academic_disk_radial_data
- source_commit: f14b5e842a7d95da538c2c6f694e625f9f7d9a91
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3923
- runtime_commit: 05441cc
- checkpoint_sha256: b6e84eea06c5de398dd798f7db6d5325fc9ec03968f0cd234e80ea1860a77075
- dataset_manifest_sha256: b6dc7532a89c1438c29517607aebda9cf8bdfc80a34e6e458a19c89a39ae0a3a
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--case', 'academic_disk_radial', '--profile', 'smoke', '--out', '../model', '--geometries', '16', '--conditions', '1', '--epochs', '80', '--width', '32', '--code', '16', '--ensemble-heads', '4', '--seed', '1729', '--batch-designs', '2']}
- split: {'labels': {'train': ['custom-0000003', 'custom-0000004', 'custom-0000005', 'custom-0000006', 'custom-0000009', 'custom-0000011', 'custom-0000013', 'custom-0000015'], 'validation': ['custom-0000007', 'custom-0000008', 'custom-0000010', 'custom-0000014'], 'locked': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000012']}, 'geometry_ids': {'train': [3, 4, 5, 6, 9, 11, 13, 15], 'validation': [7, 8, 10, 14], 'locked': [0, 1, 2, 12]}, 'design_count': {'train': 8, 'validation': 4, 'locked': 4}, 'geometry_count': {'train': 8, 'validation': 4, 'locked': 4}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3923
```

### campaign_abstract_three_state_bilinear_exchange

**Call it**

```python
import pinneapple as pp

model = pp.zoo.load('campaign_abstract_three_state_bilinear_exchange')
out = model.predict_case('custom-0000004', split='locked')
print(pp.zoo.evaluate('campaign_abstract_three_state_bilinear_exchange'))
# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW.
```

**Fine-tune it**

```python
# Fine-tuning is not offered through pp.zoo for this research campaign.
# Use its original grouped pipeline, with an independent new locked split.
```

# campaign_abstract_three_state_bilinear_exchange

Actual original native research checkpoint, unqualified for deployment.

**Task:** Abstract dimensionless three-state mathematical exchange

## Inputs

| Name | Unit | Description |
|---|---|---|
| `points` | - | normalized original design array |
| `normals` | - | normalized original design array |
| `query` | - | normalized original design array |
| `params` | - | normalized original design array |

## Outputs

| Name | Unit | Description |
|---|---|---|
| `state_a` | 1 |  |
| `state_b` | 1 |  |
| `state_c` | 1 |  |

## Validity range

- `scope`: not independently qualified
- `geometry`: {'duration': [2.0, 4.0]}
- `operating`: {'interaction': [0.4, 0.9], 'conversion': [0.2, 0.5], 'initial_a': [0.45, 0.65], 'initial_b': [0.15, 0.3]}

## Known limitations

- Sampled native simulation agreement only; no experimental/industrial validation or OOD guarantee.
- Ensemble spread is uncalibrated; not a confidence interval, probability of safety, or approval.
- Original VeriPhysics REJECT; no production approval

## Architecture
- `LargePhysicsModel` — `{"dim": 3, "n_fields": 3, "n_params": 5, "radii": [0.1, 0.4, 1.2], "n_freq": 6, "width": 48, "code": 24, "n_heads": 4, "backbone": "attention", "attn_heads": 4, "attn_layers": 2, "encoder": "deepsets"}`

## Physics

## Validation
Reference: Original held-out numerical labels, not independent experimental measurements

| Metric | Value |
|---|---|
| validation/relative_l2 | 0.15241439025143363 |
| locked/relative_l2 | 0.18262669381611268 |

## Cost
- trainable_parameters: 65076
- wall_time_s: 3.14

## Trust
Decision: **REJECT** · score 0.00 · coverage 50%

- original campaign verdict REJECT: falhou (crítica)
- independent experimental qualification: não executada — não avaliada
- cobertura 50% abaixo do mínimo de 60%
- score 0.00 abaixo do mínimo de 0.80

Published despite REJECT: Experimental research artifact only; original verdict preserved, no deployment approval.

## Training data

- dataset: campaign_abstract_three_state_bilinear_exchange_data
- source_commit: db960e7c8e5d9bdd36a5726323d94dc42cbb7fc7
- source_pr: https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3924
- runtime_commit: 6a786ef
- checkpoint_sha256: f0dc2e723ee3918fc3ba5df62f8ce653f79fdd52afdcf0b27cae3fedc4179991
- dataset_manifest_sha256: 4e47382190a68be64aa2c16ff40240468a471347f0be628fae337a504f0aac17
- environment: {'python': '3.12.16', 'torch': '2.16.0+cpu', 'platform': 'Linux-6.18.64-x86_64-with-glibc2.41', 'device': 'cpu', 'accelerator': 'cpu', 'solvers': {}, 'argv': ['--fit-existing', '../campaign']}
- split: {'labels': {'train': ['custom-0000000', 'custom-0000001', 'custom-0000002', 'custom-0000003', 'custom-0000006', 'custom-0000007', 'custom-0000010', 'custom-0000011', 'custom-0000014', 'custom-0000015', 'custom-0000016', 'custom-0000017', 'custom-0000018', 'custom-0000019'], 'validation': ['custom-0000008', 'custom-0000009'], 'locked': ['custom-0000004', 'custom-0000005', 'custom-0000012', 'custom-0000013']}, 'geometry_ids': {'train': [0, 1, 3, 5, 7, 8, 9], 'validation': [4], 'locked': [2, 6]}, 'design_count': {'train': 14, 'validation': 2, 'locked': 4}, 'geometry_count': {'train': 7, 'validation': 1, 'locked': 2}, 'locked_used_for_selection': False}
- archive_prefix: None
- original_summary_verdict: REJECT

License: apache-2.0

## Citation
```
https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3924
```

### campaign_abstract_three_body_equilibrium_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_abstract_three_body_equilibrium_data', split='locked')
a = pp.datasets.design('campaign_abstract_three_body_equilibrium_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_abstract_three_body_equilibrium_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_abstract_three_body_equilibrium_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Abstract dimensionless three-body equilibrium perturbation exercise original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_abstract_three_body_equilibrium_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 5 file(s), 0.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3877

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3877


### campaign_heterogeneous_darcy3d_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_heterogeneous_darcy3d_data', split='locked')
a = pp.datasets.design('campaign_heterogeneous_darcy3d_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_heterogeneous_darcy3d_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_heterogeneous_darcy3d_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil heterogeneous aligned-anisotropic 3D Darcy pressure block original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_heterogeneous_darcy3d_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 7 file(s), 0.9 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3879

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3879


### campaign_civil_round_ac_conductor_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_round_ac_conductor_data', split='locked')
a = pp.datasets.design('campaign_civil_round_ac_conductor_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_round_ac_conductor_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_round_ac_conductor_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil low-frequency AC round conductor internal RMS losses original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_round_ac_conductor_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 6 file(s), 0.5 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3885

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3885


### campaign_abstract_weak_integral_elliptic_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_abstract_weak_integral_elliptic_data', split='locked')
a = pp.datasets.design('campaign_abstract_weak_integral_elliptic_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_abstract_weak_integral_elliptic_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_abstract_weak_integral_elliptic_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Dimensionless academic scalar weak-integral elliptic exercise original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_abstract_weak_integral_elliptic_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 7 file(s), 1.0 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3887

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3887


### campaign_classroom_dielectric_differential_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_classroom_dielectric_differential_data', split='locked')
a = pp.datasets.design('campaign_classroom_dielectric_differential_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_classroom_dielectric_differential_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_classroom_dielectric_differential_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Classroom static low-voltage differential dielectric scalar original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_classroom_dielectric_differential_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 7 file(s), 1.0 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3889

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3889


### campaign_civil_rack_ventilation_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_rack_ventilation_data', split='locked')
a = pp.datasets.design('campaign_civil_rack_ventilation_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_rack_ventilation_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_rack_ventilation_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil contained rack row reduced ventilation original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_rack_ventilation_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 10 file(s), 2.9 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3880

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3880


### campaign_abstract_two_body_hamiltonian_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_abstract_two_body_hamiltonian_data', split='locked')
a = pp.datasets.design('campaign_abstract_two_body_hamiltonian_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_abstract_two_body_hamiltonian_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_abstract_two_body_hamiltonian_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Abstract isolated dimensionless two-mass Hamiltonian original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_abstract_two_body_hamiltonian_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 7 file(s), 1.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3901

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3901


### campaign_classroom_static_wire_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_classroom_static_wire_data', split='locked')
a = pp.datasets.design('campaign_classroom_static_wire_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_classroom_static_wire_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_classroom_static_wire_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Low-current DC classroom scalar wire reference original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_classroom_static_wire_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 8 file(s), 1.6 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3890

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3890


### campaign_low_voltage_layered_dielectric_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_low_voltage_layered_dielectric_data', split='locked')
a = pp.datasets.design('campaign_low_voltage_layered_dielectric_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_low_voltage_layered_dielectric_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_low_voltage_layered_dielectric_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Static classroom low-voltage two-layer scalar dielectric original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_low_voltage_layered_dielectric_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 8 file(s), 1.1 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3888

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3888


### campaign_abstract_rectangular_eigenvalues_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_abstract_rectangular_eigenvalues_data', split='locked')
a = pp.datasets.design('campaign_abstract_rectangular_eigenvalues_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_abstract_rectangular_eigenvalues_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_abstract_rectangular_eigenvalues_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Pure dimensionless rectangular Dirichlet Laplacian eigenproblem original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_abstract_rectangular_eigenvalues_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 11 file(s), 2.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3886

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3886


### campaign_civil_stationary_building_box_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_stationary_building_box_data', split='locked')
a = pp.datasets.design('campaign_civil_stationary_building_box_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_stationary_building_box_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_stationary_building_box_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil stationary hollow building structural coupon original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_stationary_building_box_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 10 file(s), 2.1 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3851

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3851


### campaign_civil_stationary_air_utility_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_stationary_air_utility_data', split='locked')
a = pp.datasets.design('campaign_civil_stationary_air_utility_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_stationary_air_utility_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_stationary_air_utility_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Stationary civil compressed-air utility (time-encoded query) original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_stationary_air_utility_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 7 file(s), 0.9 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3854

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3854


### campaign_plate_fin_heatsink_conjugate_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_plate_fin_heatsink_conjugate_data', split='locked')
a = pp.datasets.design('campaign_plate_fin_heatsink_conjugate_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_plate_fin_heatsink_conjugate_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_plate_fin_heatsink_conjugate_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil electronic power module conjugate plate-fin heatsink original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_plate_fin_heatsink_conjugate_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 13 file(s), 2.7 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3840

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3840


### campaign_civil_stationary_duct_coupon_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_stationary_duct_coupon_data', split='locked')
a = pp.datasets.design('campaign_civil_stationary_duct_coupon_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_stationary_duct_coupon_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_stationary_duct_coupon_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil stationary laboratory finite-span rectangular coupon original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_stationary_duct_coupon_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 10 file(s), 1.9 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3850

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3850


### campaign_civil_porous_screen_bank_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_porous_screen_bank_data', split='locked')
a = pp.datasets.design('campaign_civil_porous_screen_bank_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_porous_screen_bank_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_porous_screen_bank_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Stationary civil porous ventilation screen specimen original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_porous_screen_bank_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 7 file(s), 1.1 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3852

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3852


### campaign_civil_stationary_flow_distributor_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_stationary_flow_distributor_data', split='locked')
a = pp.datasets.design('campaign_civil_stationary_flow_distributor_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_stationary_flow_distributor_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_stationary_flow_distributor_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Stationary civil viscous laboratory flow distributor original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_stationary_flow_distributor_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 13 file(s), 3.3 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3855

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3855


### campaign_civil_agricultural_soil_bin_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_agricultural_soil_bin_data', split='locked')
a = pp.datasets.design('campaign_civil_agricultural_soil_bin_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_agricultural_soil_bin_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_agricultural_soil_bin_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil agricultural smooth-wheel soil-bin contact original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_agricultural_soil_bin_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 8 file(s), 1.2 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3867

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3867


### campaign_civil_shelf_bracket_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_shelf_bracket_data', split='locked')
a = pp.datasets.design('campaign_civil_shelf_bracket_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_shelf_bracket_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_shelf_bracket_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil static L-shaped shelf support elasticity original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_shelf_bracket_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 10 file(s), 2.7 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3906

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3906


### campaign_civil_lining_thermal_bridges_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_lining_thermal_bridges_data', split='locked')
a = pp.datasets.design('campaign_civil_lining_thermal_bridges_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_lining_thermal_bridges_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_lining_thermal_bridges_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil multilayer refractory lining with staggered thermal bridges original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_lining_thermal_bridges_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 11 file(s), 2.0 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3919

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3919


### campaign_academic_annular_harmonic_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_academic_annular_harmonic_data', split='locked')
a = pp.datasets.design('campaign_academic_annular_harmonic_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_academic_annular_harmonic_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_academic_annular_harmonic_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Abstract bounded planar annular scalar harmonic exercise original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_academic_annular_harmonic_data` v0.1.0 · licence apache-2.0 · GitHub raw @ 6b4ae6942227bd461dfae2af2e73a0243b38814b (Hub not published) · 12 file(s), 3.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3921

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3921


### campaign_exchanger_cht_expanded_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_exchanger_cht_expanded_data', split='locked')
a = pp.datasets.design('campaign_exchanger_cht_expanded_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_exchanger_cht_expanded_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_exchanger_cht_expanded_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Concentric exchanger: transient conjugate heat transfer original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_exchanger_cht_expanded_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 8 file(s), 1.8 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 24 | original grouped train designs |
| `validation` | 12 | original grouped validation designs |
| `locked` | 12 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
109 distributed members / 313 original; 204 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790


### campaign_automotive_impact_smoke_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_automotive_impact_smoke_data', split='locked')
a = pp.datasets.design('campaign_automotive_impact_smoke_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_automotive_impact_smoke_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_automotive_impact_smoke_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Guided elastic automotive coupon impact, fixed normalized snapshot original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_automotive_impact_smoke_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 8 file(s), 0.3 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
62 distributed members / 171 original; 109 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790


### campaign_automotive_impact_expanded_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_automotive_impact_expanded_data', split='locked')
a = pp.datasets.design('campaign_automotive_impact_expanded_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_automotive_impact_expanded_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_automotive_impact_expanded_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Guided elastic automotive coupon impact, fixed normalized snapshot original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_automotive_impact_expanded_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 8 file(s), 0.5 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 24 | original grouped train designs |
| `validation` | 12 | original grouped validation designs |
| `locked` | 12 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
94 distributed members / 647 original; 553 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3790


### campaign_elastoplastic_coupon_expanded_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_elastoplastic_coupon_expanded_data', split='locked')
a = pp.datasets.design('campaign_elastoplastic_coupon_expanded_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_elastoplastic_coupon_expanded_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_elastoplastic_coupon_expanded_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Controlled implicit dynamic elastoplastic coupon, final free unloaded state original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_elastoplastic_coupon_expanded_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 8 file(s), 0.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 24 | original grouped train designs |
| `validation` | 12 | original grouped validation designs |
| `locked` | 12 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
87 distributed members / 695 original; 608 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3791


### campaign_civil_full_ship_smoke_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_full_ship_smoke_data', split='locked')
a = pp.datasets.design('campaign_civil_full_ship_smoke_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_full_ship_smoke_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_full_ship_smoke_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil full cargo ship supported hull original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_full_ship_smoke_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 8 file(s), 3.9 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
45 distributed members / 195 original; 150 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794


### campaign_civil_full_ship_80epochs_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_full_ship_80epochs_data', split='locked')
a = pp.datasets.design('campaign_civil_full_ship_80epochs_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_full_ship_80epochs_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_full_ship_80epochs_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil full cargo ship supported hull original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_full_ship_80epochs_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 8 file(s), 4.0 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 6 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
46 distributed members / 196 original; 150 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794


### campaign_automotive_full_car_impact_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_automotive_full_car_impact_data', split='locked')
a = pp.datasets.design('campaign_automotive_full_car_impact_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_automotive_full_car_impact_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_automotive_full_car_impact_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil full-length passenger-car equivalent body early-contact low-speed impact original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_automotive_full_car_impact_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 8 file(s), 1.8 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 3 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 2 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
35 distributed members / 111 original; 76 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794


### campaign_sheet_punch_springback_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_sheet_punch_springback_data', split='locked')
a = pp.datasets.design('campaign_sheet_punch_springback_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_sheet_punch_springback_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_sheet_punch_springback_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Local sheet bending and springback original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_sheet_punch_springback_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 8 file(s), 0.7 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 4 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 1 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3800

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
69 distributed members / 137 original; 68 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3800


### campaign_civil_virtual_pulse_echo_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_virtual_pulse_echo_data', split='locked')
a = pp.datasets.design('campaign_civil_virtual_pulse_echo_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_virtual_pulse_echo_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_virtual_pulse_echo_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil virtual pulse-echo coupon original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_virtual_pulse_echo_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 5 file(s), 0.1 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 4 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 1 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3804

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
20 distributed members / 41 original; 21 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3804


### campaign_multipass_welding_section_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_multipass_welding_section_data', split='locked')
a = pp.datasets.design('campaign_multipass_welding_section_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_multipass_welding_section_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_multipass_welding_section_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Multipass moving heat-source and longitudinal section plasticity original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_multipass_welding_section_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 6 file(s), 1.7 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 3 | original grouped train designs |
| `validation` | 1 | original grouped validation designs |
| `locked` | 2 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3801

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
27 distributed members / 44 original; 17 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3801


### campaign_shell_tube_cooler_baffled_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_shell_tube_cooler_baffled_data', split='locked')
a = pp.datasets.design('campaign_shell_tube_cooler_baffled_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_shell_tube_cooler_baffled_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_shell_tube_cooler_baffled_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil baffled two-pass shell-and-tube cooler original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_shell_tube_cooler_baffled_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 7 file(s), 2.2 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3831

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
51 distributed members / 103 original; 52 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3831


### campaign_civil_water_main_transient_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_civil_water_main_transient_data', split='locked')
a = pp.datasets.design('campaign_civil_water_main_transient_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_civil_water_main_transient_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_civil_water_main_transient_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Civil elevated elastic water-main valve transient original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_civil_water_main_transient_data` v0.1.0 · licence apache-2.0 · GitHub raw @ d23b6ee029ccb07526ba66657f64d0f0f0bf0e8c (Hub not published) · 5 file(s), 0.4 MB, downloaded on first use

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3833

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

Native evidence distribution: compact subset of exact originals; full original remains staged privately.
58 distributed members / 125 original; 67 original members are not distributed. Exact omission hashes in evidence.json.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3833


### campaign_abstract_bounded_weak_parameter_integral_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_abstract_bounded_weak_parameter_integral_data', split='locked')
a = pp.datasets.design('campaign_abstract_bounded_weak_parameter_integral_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_abstract_bounded_weak_parameter_integral_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_abstract_bounded_weak_parameter_integral_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Abstract bounded weak-parameter scalar integral original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_abstract_bounded_weak_parameter_integral_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 6 file(s), 0.5 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3922

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3922


### campaign_academic_disk_radial_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_academic_disk_radial_data', split='locked')
a = pp.datasets.design('campaign_academic_disk_radial_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_academic_disk_radial_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_academic_disk_radial_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Academic normalized radial thin-disc profile original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_academic_disk_radial_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 6 file(s), 0.6 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 8 | original grouped train designs |
| `validation` | 4 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3923

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3923


### campaign_abstract_three_state_bilinear_exchange_data

**Load it**

```python
import pinneapple as pp
d = pp.datasets.load('campaign_abstract_three_state_bilinear_exchange_data', split='locked')
a = pp.datasets.design('campaign_abstract_three_state_bilinear_exchange_data', str(d['label'][0]), split='locked')
raw = pp.datasets.native_case('campaign_abstract_three_state_bilinear_exchange_data', str(d['label'][0]))
files = pp.datasets.artifacts('campaign_abstract_three_state_bilinear_exchange_data')
# Original normalized model inputs + native geometry/fields/provenance, research-only.
```

# Abstract dimensionless three-state mathematical exchange original native data

Exact original normalized arrays, native evidence and grouped splits; research only.

`campaign_abstract_three_state_bilinear_exchange_data` v0.1.0 · licence apache-2.0 · bundled (Hub not published) · 7 file(s), 0.7 MB, bundled with the package

## Splits

| Split | Rows | Content |
|---|---|---|
| `train` | 14 | original grouped train designs |
| `validation` | 2 | original grouped validation designs |
| `locked` | 4 | original grouped locked designs |

## Columns

| Column | Unit | Type | Description |
|---|---|---|---|
| `label` | - | <U14 | original design label |
| `geometry_id` | - | int64 | original geometry group |
| `conditioning` | - | float32 | original normalized vector |
| `point_offsets` | - | int64 | offsets in geometry/normal arrays |
| `query_offsets` | - | int64 | offsets in query/target/local arrays |
| `points` | - | float32 | normalized geometry coordinates |
| `normals` | - | float32 | original normals |
| `query` | - | float32 | normalized query coordinates |
| `target` | - | float32 | original native normalized target |
| `local` | - | float32 | cached neighborhood features |

## Provenance

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3924

## Verification

Native numerical evidence, not independently qualified

Split rule: Original geometry-group split: no shared groups between train, validation, locked.

## Citation

https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3924
