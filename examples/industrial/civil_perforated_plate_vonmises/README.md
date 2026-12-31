# PINNeAPPle — experimental civil perforated-plate von Mises surrogate

This study executes 80 separate **civil manufacturing** 3-D perforated plate geometries using the native PINNeAPPle conforming tetrahedral FEM solver at Core commit 87eb6da50e2636f6d14485bc57d19c6045f6b37a. Each geometry has two non-overlapping through holes, varying length/width/thickness, hole radii and offsets, elastic properties, and axial total tensile load. Opposite face clamped. The model assumes homogeneous isotropic small-strain linear elasticity; no plasticity/contact/failure model. Coordinates in metres, forces N, stress Pa. This is a numerical research model, not industrial validation, material certification or structural safety advice.

## Evidence
* 80 geometries, 168,865 isoparametric P2 tetrahedra, 325,176 nodes across independent meshes.
* Split 52 train, 8 validation (model selection), 10 calibration, and 10 locked test geometries. No overlap of geometric parameter rows or split identifiers. 103,989 train point labels selected from element/face centers; full FEM arrays retained.
* Native numerical force balance max 1.07e-13, solve residual max 5.12e-13, CAD volume max relative error 4.55e-5. Independent manufactured affine patch 7 MPa verified, L2 6.58e-15. Three predeclared test geometries at mesh target 12/9/6.5 mm: common physical query medium/fine L2 2.25–2.57%, ~1,790 located points/case; unlocated queries excluded and reported. Sampled surface peak sensitivity max 5.92%; centroid-order percentiles depend on sample distribution, one varied 10.95%.
* Geometry-conditioned coordinate MLP (not DeepONet/GNN) selected on validation mean cell-relative L2 3.78%. Input includes design and geometric distance/angular features computed exclusively from geometry and coordinates. Normalized target stress/Fnom; homogeneous isotropic traction-driven stress is independent of absolute E and scales linearly with F. E is recorded and used in FEM displacement; excluded from MLP stress inputs.
* Locked tests: MLP mean cell-center relative L2 3.34%, worst 5.18%, MAE 0.141 MPa, sampled ROI surface peak mean error 2.25%, worst 6.28%. ExtraTrees mean L2 3.28% (validation-selected MLP remains primary), 2.03% peak; Ridge 11.85%; gross-sectional nominal stress 27.36%. Inference 3.69 ms mean for full centroid+boundary field on this CPU, versus ExtraTrees 79.39 ms. These are same-mesh query metrics, not continuum norms. Sampled peaks exclude x <10% L and x >90% L to avoid endpoint/clamp effects.
* Calibration uses 10 distinct geometries. The simultaneous conformal score yields empirical coverage across all sampled points on 10/10 locked geometries, with half-width 0.73–4.02 MPa; narrower score yields coverage 80.9–97.1% per geometry, not guaranteed physical uncertainty. Small test/calibration groups, no untested topology/shift/experimental coverage claim.
* Native TrustReport numerical scope APPROVED; industrial scope REVIEW, with critical independent experimental evidence NOT_RUN. See results/trust_report_*.json.
* Comparison render shows the first predetermined test geometry #016, not the best case. Boundary-face labels and predictions are actually computed from that geometry; colored subtriangles share each original face-centroid value.

## Reproduce
Use Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Gmsh 4.15.2, Matplotlib, joblib and Blender 4.3.2 (optional). The ZIP includes exact, SHA-verified, Apache-2.0 scoped native FEM source files in native/ so the study is independent of local build layout. Alternatively use the same Core commit and its regular installation.

```bash
export PYTHONPATH="$PWD/native"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python generate.py 80   # skips cases already saved; FEA reference data
python refine.py
python verify.py
python train.py         # fits Ridge, ExtraTrees, MLP; saves full benchmark checkpoint
python export_weights.py
python catalog.py
python visual_prepare.py
blender -b -t 1 --python render_blender.py
python make_panel.py
```

The portable checkpoint is results/implicit_mlp_weights.npz, 71 KB, contains only tensors with no pickle. Inference requires NumPy only:

```python
import numpy as np
from predict import predict_stress
with np.load("dataset/case_016.npz", allow_pickle=False) as case:
    s_pa = predict_stress(case["parameters"], case["center"])
print(s_pa.max()/1e6)  # sampled peak, MPa
```
The portable checkpoint was independently reloaded and matched locked predictions at 20,454 query points, normalized max error 7.15e-7; 30 negative domain cases rejected. Prediction refuses nonfinite input, out-of-bounds parameters, and points outside the material/inside hole voids. A valid parameter box is not independent OOD qualification.

The full scikit-learn checkpoint includes Ridge, ExtraTrees and MLP and is a separate optional archive; joblib files are executable serialization and should be loaded only when trusted. The default portable MLP requires no joblib.

## Files
- dataset/case_NNN.npz: all P2 mesh coordinates/connectivity, displacement, stress tensors, von Mises at tetrahedron/face centers, ROI masks, input parameters; each case has JSON metadata.
- dataset/splits.json: immutable geometry-level split.
- refinement/: fine/coarse mesh fields for 3 cases + common query and analytic patch checks.
- results/: metrics, UQ, actual predictions, portable model, PNG, GLB and .blend.
- catalog/: model card + hash inventory for the 80 complete simulations. Catalog candidate follows existing evidence/metadata convention, but is not a claim that the main package's global `pp.zoo.load` adapter is integrated. Run direct portable inference from this package.
- LICENSE: native scoped library source license. 
