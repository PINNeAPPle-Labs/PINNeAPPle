# Civil laminar water elbow

Complementary native numerical reference for inventory `lab_pipes:bend_90`, not verification of the legacy high-Re turbulent protocol. The existing API and RANS case are unchanged. This new study is ordinary low-speed, incompressible Newtonian water in a fixed smooth 90-degree elbow with straight extensions, steady laminar SIMPLE, no turbulence/erosion/hazardous service or pressure rating, no design optimization or experimental validation.

## Reproduction

Install compatible OpenFOAM v1912 (`blockMesh`, `checkMesh`, `simpleFoam` on PATH with appropriate environment). Actual Debian build `1912.200626-3+b1`, native package hashes 79959979587cae196dc92024e97501dc244768e1a36d75858776cb1fd49d386c (openfoam) and 3ee623d08b2eb38caa06aa1bf608f7df83ef858d79fe010a70be70089a046ce6 (libopenfoam). Official Debian package distribution; not redistributed in this repository.

```sh
python benchmarks/industrial/civil_laminar_elbow/run.py --out ./elbow-results --generate-only
python benchmarks/industrial/civil_laminar_elbow/run.py --out ./elbow-results --fit-existing
pytest -q tests/test_civil_laminar_elbow.py
```

Existing `InternalFlow` swept O-grid, CFD solver and boundary conditions are retained. No solver-like synthetic fields. Four source blobs for internal_flow, external_flow, foam, geometry matched exact base 4c772c108790200932bdfc1f07100b41dc30cf67. The dataset uses 20 new native geometry groups and retains 3 separate elbow meshes and independent straight-pipe control. Native final field files U, p, phi, actual polyMesh, settings and logs are archived. Kinematic pressure m²/s², velocity m/s, face phi m³/s. No standalone CAD file; actual swept volume mesh includes curved geometry.

## Numerical results

- 20/20 real native solves converged (117–139 SIMPLE iterations; steady iterations, not physical time), 20/20 mesh checks OK. Actual face flux global closure max 2.963e-9 and cell net flux over inlet max 1.094e-8. Native wall speed exactly 0. The volume-weighted section average separately differs by up to 7.385%; this is not an exact face integration.
- Three elbow meshes 1,320 / 3,072 / 10,140 cells: normalized section pressure drop 1.10144 / 1.058375 / 1.017987, final relative change 3.9674% below declared 8% threshold. Straight independent Hagen–Poiseuille pressure-gradient comparison 2.9683% relative error at 7,800 cells. Numerical sensitivity only, not experimental validation or general mesh independence.
- 20 native geometry groups, split 12/4/4 before training. MLP 4-64-64-2 GELU, 4,610 parameters and 80 epochs, train-only scaling and train-only spatial mean baseline. Inputs geometry/flow parameters + normalized arc fraction; outputs section mean pressure normalized by straight-pipe reference drop and axial velocity normalized by inlet bulk speed. No 3D flow-field surrogate claim.
- Locked pressure L2 .065959 vs .049092 baseline; velocity .103735 vs .002413 baseline. VeriPhysics **REJECT** 124 passed / 4 failed / 2 not run. Baseline, velocity accuracy, and predicted section-mean consistency failed. Full surrogate face conservation and experimental validation not run. No locked tuning.
- 3 focused tests including actual OpenFOAM pass, Ruff clean. Dataset SHA256 `1dc64b446720f0c0e5dac6224f96b6e462c39bc719b1eeb566d2832cf61fa339`; checkpoint SHA256 `1f2457da3a2105d086f8ad729a196e8cfe4ce572845eac1292a1ab5afadce329`. Native and model evidence archived separately with actual 3D numerical visualization and locked profile plot. No claim validating the original turbulent lab case.
