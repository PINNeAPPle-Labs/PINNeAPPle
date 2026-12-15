# PINNeAPPle with the the GPU vendor stack

Every example puts PINNeAPPle at the centre (the problem, the reference solvers, the geometry checks, the physics
checks and the trust decision) and joins it with a different combination of stacks. The glue lives in
`pinneapple_tools.nvidia`; each example is a thin `run.py` that writes `results/architecture.png` (PINNeAPPle's role
and each stack's role, and what was *not* run here), result figures, `summary.json` and `run_info.json` (versions,
hardware, timings, which components ran).

| Code | Stack | What it is | Runs here |
|---|---|---|---|
| O | the GPU vendor a simulation platform | OpenUSD stages (`usd-core`), validated with `pxr.UsdValidation`; RTX rendering in Kit needs a GPU | USD: yes. Kit RTX: no |
| P | the reference operator framework | `nvidia-physicsnemo` models (FNO, MeshGraphNet, FullyConnected) trained on CPU | yes |
| B | the GPU vendor USD BRep | NURBS B-rep kernel (SMLib), `pip install usd-brep` (CPython 3.12 wheel) | yes |
| I | PINNeAPPle Robot Sim | robot simulation on the GPU vendor Newton (CPU), with an optional a robotics simulator adapter (same interface) | yes (a robotics simulator: no) |
| N | PINNeAPPle Model Services | local, NIM-compatible model microservices (`/v1/health/ready`, `/v1/models`, `/v1/infer`) with a trust report on every answer; the same client talks to the GPU vendor NIM with `NVIDIA_API_KEY` | yes (NIM: no) |
| C | PINNeAPPle World Model | synthetic data and a CPU world model from PINNeAPPle simulations, with physics-consistency checks; optional the GPU vendor Cosmos adapter (same interface) | yes (Cosmos: no) |

| # | Stacks | Example | Decision (recorded run) | Status |
|---|---|---|---|---|
| 01 | O | [Pump and pipeline water-hammer twin](01_omniverse_pump_pipeline/README.md) | APPROVED (60 s closure only) | done |
| 02 | P | [Plume forecast, FNO rollout](02_physicsnemo_plume_rollout/README.md) | REVIEW (10-step horizon) | done |
| 03 | I | [Pick-and-place arm in the robot sim, structural checks](03_robotsim_pick_and_place/README.md) | APPROVED (shoulder motor at 95 %) | done |
| 04 | C | [Physics-consistent synthetic video, a world model judged by physics](04_worldmodel_physics_video/README.md) | REVIEW (checks sound; model rollouts 0/20) | done |
| 05 | B | [Strap with a hole: exact geometry, FEM, Heywood](05_brep_plate_with_hole/README.md) | APPROVED (Kt 2.320 vs 2.296) | done |
| 06 | N | [Zoo surrogates as NIM-style services with a trust report per answer](06_model_services_zoo/README.md) | APPROVED (out-of-range answers flagged) | done |
| 07 | O + P | [Conjugate cold plate: microchannels, coolant and a three-channel FNO](07_omniverse_physicsnemo_coldplate/README.md) | APPROVED (1.9 % fields, conjugate energy balance checked) | done |
| 08 | I + P | [Learned arm dynamics, checked physics](08_robotsim_physicsnemo_learned_dynamics/README.md) | REVIEW (start pose at the envelope edge) | done |
| 09 | C + P | [A world model that keeps the physics: CNN state, the reference operator framework dynamics](09_worldmodel_physicsnemo_state/README.md) | REVIEW (18/20 rollouts physical; encoder worst case) | done |
| 10 | B + P | [Heat-sink design from exact geometry, rated by a network and a 3-D solve](10_brep_physicsnemo_heatsink/README.md) | APPROVED (181 g, 74.2 C, the two models agree to 0.6 %) | done |
| 11 | N + P | [the reference operator framework FNO served with per-answer physics and solver fallback](11_model_services_physicsnemo_operator/README.md) | APPROVED system; no FNO answer approved | done |
| 12 | O + I | [One USD scene for a simulation platform and the robot sim](12_omniverse_robotsim_arm/README.md) | APPROVED (USD = URDF to the bit) | done |
| 13 | O + C | [Synthetic inspection data as USD scene variations](13_omniverse_worldmodel_inspection/README.md) | REVIEW (label check works; detector below baseline) | done |
| 14 | B + O | [Exact CAD into a simulation platform: curvature, wall thickness](14_brep_omniverse_bracket/README.md) | APPROVED (native B-rep layer lacks stage metadata) | done |
| 15 | N + B | [From a sentence to an exact, checked bracket](15_model_services_brep_bracket/README.md) | APPROVED (ambiguous request stopped) | done |
| 16 | O + P + B | [Verified heat sink with its temperature field in USD](16_omniverse_physicsnemo_brep_heatsink/README.md) | APPROVED | done |
| 17 | O + I + C | [Robot perception from synthetic camera data](17_omniverse_robotsim_worldmodel_perception/README.md) | REVIEW (exact labels; CNN 13 deg RMS) | done |
| 18 | all six | [Heat-sink work cell: design, serve, handle, see, one USD scene](18_all_stacks_heatsink_cell/README.md) | APPROVED (200.6 g part, 0.5 s move) | done |
| 19 | P | [Equal budget: the reference operator framework FNO vs PINNeAPPle's own FNO2d](19_physicsnemo_vs_pinneapple/README.md) | REJECT for both (a 2 % field error does not pass the certified physics gate) | done |
| 20 | O + P | [One OpenUSD stage: dataset, model input and receipt](20_usd_is_the_dataset/README.md) | APPROVED on a same-kind held-out scan, REJECT on a wavy path | done |

What runs where: PINNeAPPle, the reference operator framework (CPU), OpenUSD (`usd-core`) and USD BRep run on a laptop and were run for
the numbers in each README. a simulation platform Kit RTX rendering, a robotics simulator, the GPU vendor Cosmos and the GPU vendor NIM need an the GPU vendor GPU
and/or an `NVIDIA_API_KEY`; their adapters are written against the official APIs and drawn hatched in the
architecture figures, and nothing in the results comes from them.

```bash
pip install nvidia-physicsnemo usd-core newton newton-usd-schemas
python3.12 -m venv /opt/brep && /opt/brep/bin/pip install usd-brep numpy   # USD BRep ships a CPython 3.12 wheel
export PINNEAPPLE_BREP_PYTHON=/opt/brep/bin/python
pytest tests/test_nvidia_integrations.py -q
```
