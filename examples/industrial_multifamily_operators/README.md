# Numerical research: native DeepONet and FNO3D for three civil industrial fixture topologies

This example extends the single-family industrial fixture study into actual independently meshed supports with lug, wall angles and reinforced equipment flanges. Every reference field is calculated using the existing PINNeAPPle generic CAD IR and native P2 tetrahedral shape gradients/strain-displacement assembly, with nominal support and load patches. Loads, dimensions and topologies are varied; material is fixed (linear elastic aluminum-like, E=70 GPa, ν=.33). No bolt/pin contact, preload, nonlinear strain, fatigue, physical experiment or qualification is implied.

Native `pinneapple_neural.architectures.neural_operators.deeponet.DeepONet` and `...fno.FNO3d` are actually trained. The FNO uses a 32³ regular grid and **a binary solid mask from linearized corner-tetra containment**, not a convex hull or a box. Inputs include geometry, signed distance approximation, boundary-condition distances, load direction and characteristic scale. Void has no target or reported value (NaN), masked training loss, and mesh-point projection only from valid solid grid points. Oracle real FEM→grid→mesh mapping error is stored (and is a significant floor for this method). DeepONet branch receives geometry/BC sensors; its trunk receives local normalized coordinates and BC descriptors. Stress scales by nominal F/L². All preprocessor statistics and checkpoint selection use only training/validation geometries.

## Two stages; no opened test re-used

- First cycle: reuse 27 prior training/calibration shapes **only**, exclude all previously opened six mount holdouts, and add 28 actual new independent FEM geometries. Split: 39 train / 8 validation / 8 entirely fresh test. Raw geometry-conditioned MLP, native DeepONet and FNO separately fit; a separate experiment excludes all flange shapes from both training and validation to measure OOD failure. No universal topology claim.
- Second cycle: add another twelve independent real FEM geometries (six train, six entirely fresh/test locked before fitting), exclude *all* first-cycle test shapes from fit/selection; 45 train / 8 validation / 6 fresh test. Interpolate same-family physical reference fields; choose neighbor count/coordinate mode on validation only; actual residual native DeepONet and FNO learn corrections to log stress. Correction blend is selected from {0,.25,.5,.75,1} on validation only. Raw and blended results are both recorded. If no same-family reference exists, decline the query; the raw OOD experiment is diagnostic, not deployable. The FNO residual is projected back to the mesh then added to point-template log stress, avoiding smoothing the entire template through the grid.

## Actual observed results

First cycle mean geometry-relative L2: MLP 49.44%, DeepONet 57.49%, FNO3D 36.45%. Flange excluded from training/validation: DeepONet 63.48%, FNO3D 267.00% (failed cross-topology generalization).

Second fresh cycle mean L2: three-template interpolation 35.71%, residual DeepONet 32.67% (selected α=.5), residual FNO 29.21% (α=.75). FNO mean MAE 0.988 MPa versus interpolation 1.274 MPa; mean p99 relative error 13.66%, mean peak relative error 35.21%. For the two new mount-family tests the frozen previous single-family MLP remains better (23.57% versus residual FNO 25.83%). This is improved relative to the matched interpolation reference, not universal improvement. Do not compare different test sets as an equivalent benchmark.

Actual same-CAD refinement on two development shapes: last weighted displacement changes 0.79%/2.33% (angle/flange) but peak nodal stress changes 14.53%/21.57%; local peaks are still mesh sensitive. The nominal geometry-level uncertainty intervals are very wide (roughly ±117–120 MPa, four/small validation families), not useful for high-stakes design. Both residual operators are **VeriPhysics REJECT** against inherited exploratory thresholds; no threshold was lowered. Native checkpoint replay, mask NaN, OOD guard and three focused unit tests passed. These artifacts are numerical research only; no trained model registered for commercial use.

## Reproduction

In an isolated environment with PINNeAPPle, Python3.12, PyTorch2.16 CPU, CadQuery2.7, Gmsh4.15.2, SciPy1.17, NumPy2.3.5 and PyPardiso (optional), run from this directory. Keep CPU threads bounded.

```shell
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Prior single-family study must already exist; only its train/calibration entries are read.
export PRIOR_FIXTURE_ROOT=/path/to/prior_fixture_study
python families.py --family angle --out preview_angle_retry # if necessary rerun with MESH_OPT=1
python families.py --family flange --out preview_flange
python campaign.py
python preprocess.py --grid 32
python train_operators.py --epochs 40 --fno-epochs 28 --ood-epochs 20
python residual_campaign.py
python cycle2_preprocess.py
python train_residual.py --deep-epochs 30 --fno-epochs 22
python verify_operators.py
pytest -q test_operators_research.py
python refine_families.py
```

Use only trusted generated model artifacts (PyTorch checkpoint loads use pickle). Historical comparison additionally requires the frozen original MLP artifact. Run in a new study directory to avoid overwriting an existing campaign. Binary files are not committed; the scripts generate geometry, meshes, targets, weights and reports. Reproducing the exact prior study requires the prior authorized data and model. Images can be generated with Blender via `render_ops.py` and `panel_ops.py`. Treat the numerical study as REJECT, not a public downloadable/qualified catalog model.
