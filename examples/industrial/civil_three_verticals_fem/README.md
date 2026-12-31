# PINNeAPPle — three civil industrial FEM geometry families

This dataset contains 18 actual independent CAD geometries (6 each) for the 2027 ChordIQ civil verticals:
- Oil & gas: quarter-torus 90° thick-walled pipe elbow, vary bend radius, internal radius, thickness, pressure and elastic material. Fixed inlet, traction-free exterior, pressure on bore, equivalent closed-outlet pressure thrust on end annulus.
- Manufacturing: machine-fixture/support plate with integral annular boss, four webs, central bore and four anchor holes. Vary 12 geometric/material/load parameters. Rigid support underside; explicit downward and horizontal equivalent force applied on top of boss.
- Mining: open U-channel perforated crossmember for conveyor/idler support. Two side webs, four mounting apertures, vary cross-section, span, wall, holes, elastic material and nominal distributed force. Both ends fixed, two top rail caps loaded downward.

All geometries are civilian generic research components. No customer design or real qualification. Homogeneous isotropic, small-strain linear elastic formulation; no contacts, bolts, weld details, corrosion, fatigue, plasticity, vibration or impact. Field peaks are sampled at element/face centroids. Region of interest excludes immediate constraint/load locations as specified in generator. Do not infer certified maximum stress or design safety.

## Actual simulations and verification

Solver: native PINNeAPPle conforming tetrahedral P2 FEM on Gmsh/OpenCASCADE meshes, commit 87eb6da50e2636f6d14485bc57d19c6045f6b37a. 18 successful primary runs, 63,564 TET10 elements and 120,821 nodes total. Inverted curved P2 meshes were rejected (positive determinants verified at all tested quadrature points); retry records remain. Source SHA manifest and exact relevant source are included.

Each primary run includes genuine STEP/NPZ and force balance check, including:
- load resultant independently checked against analytic force/pressure: oil max error 0.0311%, machining/mining effectively zero.
- oil selected pressure area checked against exact toroidal bore area: max error 0.0063%.
- CAD volume vs FEM integrated volume relative error <0.01%.
- force balance max relative error 5.67e-14.
- units audit: every actual `part.step` was rebuilt in millimetres and reimported as a single solid, verifying volume against the original metre-based CAD. `raw_unscaled_diagnostic.step` is original raw inappropriate-unit export preserved solely for investigation; DO NOT use it as physical CAD. NPZ arrays retain SI metres, Pa, N.
- fine mesh comparison in locked case 04 of each family, actual common physical points: oil 1.15% relative L2, ROI surface peak change 0.24%; mining 4.33%, peak change 6.59%; manufacturing 7.11%, peak change 28.08%. Manufacturing requires targeted mesh refinement near rib-to-boss junction and is numerically REVIEW. No experimental field qualification for any family.

Frozen geometry split per family: train IDs 0/1/3/5, validation 2, locked test 4. This is a **pilot** dataset, not sufficient for industrial surrogate performance claims. No new model was trained on these examples; keep them separate from previous plate MLP and independent bracket/flange DeepONet/FNO studies.

## Reproduce
Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Gmsh 4.15.2; optional Matplotlib and Blender 4.3.2 for rendered panel.

```bash
export PYTHONPATH="$PWD/native"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python generate.py 6   # native metre CAD and raw intermediate STEP + FEM arrays; failed meshing attempts preserved
python retry_fixture.py # high-order optimized fallback for case 00 if needed
python refine.py        # locked case 04 fine mesh
python export_step.py   # important: physical mm STEP export, round-trip audit
python catalog.py
python prepare_visual.py
blender -b -t 1 --python render_visual.py
python compose_visual.py
```

Each `cases/<sector>/case_<ID>/`:
- `part.step` physical CAD in mm.
- `fields.npz` params (reported order), actual xyz coordinates/tetrahedra, displacement, 3×3 stress tensor and von Mises Pa at element centers, P2 surface face nodes/centers and sampled face stresses. ROI masks, volume weights.
- `report.json` loads/material/mesh/results/unit metadata.
- `step_audit.json` independent CAD reimport and numerical geometry agreement.
- `failed_*.json` explicit rejected meshing stages when present.

`catalog.json` hash-bound all cases/refinements, numeric and industrial-scope TrustReports. Panel under `visual/PINNeAPPle_3Verticais_FEM.png`. All outputs strictly numerical research/civil engineering examples.

