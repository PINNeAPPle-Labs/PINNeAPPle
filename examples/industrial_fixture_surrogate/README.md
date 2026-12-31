# Industrial equipment mounting-bracket: numerical geometry-conditioned stress surrogate

Research example for a **civil industrial fixture**. Generates a volumetric solid with four mounting bores, a bearing lug, central web and two gussets; varies dimensions and load independently. No external CAD design or dataset is used. All stress references come from separately generated CAD/mesh cases and actual native P2 tetrahedral linear-elastic assembly (PINNeAPPle shape gradients/strain-displacement/sparse assembly). SI-derived mm/N/MPa units; E=70000 MPa, ν=0.33. The mounting condition is four clamped underside washer patches and a *nominal distributed traction* over a selected lower bore surface. This is **not** a detailed bolt/pin/contact/preload or fatigue model.

Run from this directory in a trusted PINNeAPPle environment with CadQuery 2.7, gmsh 4.15, NumPy/SciPy, sklearn 1.8 and joblib:

```shell
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python fixture.py --out preview --size 7
python campaign.py
python retry_failed.py
python train_fixture.py
python finalize_validation.py
python refinement.py preview --sizes 5.5 4.5
python trust_fixture.py
# Real same geometry CAD/mesh identity and field prediction; trusted local joblib only.
python surrogate_query.py dataset/case01
# New same-family geometry, new CAD/mesh, NO structural solve:
python query_new_geometry.py --out new_prediction --params 135 102 10 13 62 28 44.5 3150 0.11
# Optional Blender 4.3+ display of actual mesh or held-out predicted fields
blender -b -t 1 --python render_fixture.py -- "$PWD/dataset/case01"
```

The seeded 36-point geometry design and 26/4/6 split are fixed before fitting. Timeout/invalid cases are retained as failures; no synthesized target field. Any documented retry preserves original failure information and uses its original parameters/split. Training samples actual native nodal-averaged von Mises values. Linear load scaling is explicit; feature scaling and the regressor are fitted only on training geometries. Whole-validation-geometries control model selection. Test geometry predictions are compared to independent FEM reference and nearest-geometry spatial interpolation. Absolute error images use true numerical differences. Report both field errors and peak errors; the peak nodal mean is not integration-point peak.

Uncertainty uses calibration-geometry maximum absolute errors and a finite split-conformal order statistic; nominal confidence only under exchangeability, with very small calibration size. No node-level or industrial confidence claim. Unseen same-topology query is bounded to declared input envelope and observed validation distance; unknown topology or failed numerical gates needs fresh FEA. Query known geometry checks exact file hashes; model file loading is permitted only from trusted artifacts. New query never reports actual FEM reference or certification. Research thresholds in `research_gates.json` were frozen before fitting; actual VeriPhysics report retains REJECT/REVIEW and NOT_RUN physical requirements rather than promoting solver convergence into industrial qualification.

No binary models or data are committed here. Generate and preserve exact STEP, STL, NPZ meshes/fields, reports, model artifact, renders and hashes using the commands above. This is a reproducible example, not a registered publicly downloadable or industrially qualified model.
