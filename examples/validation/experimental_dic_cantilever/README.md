# Native PINNeAPPle FEM: experimental cantilever bending comparison

Status: **preliminary experimental comparison (research), not certified validation or VeriPhysics PASS**. Native static small-strain isotropic FEM, homogeneous materials; no surrogate, no external static solver, no target fitting.

## Source and separation of prediction inputs from target observations

Loh, T.B.; Wu, Y.; Goh, S.H.; Kong, K.H.; Goh, K.L.; Chong, J.J. (2022), *An Integrated Approach for the Determination of Young’s Modulus of a Cantilever Beam Using Finite Element Analysis and the Digital Image Correlation (DIC) Technique*, Electronics 11(18), 2826. DOI https://doi.org/10.3390/electronics11182826. Published under CC BY 4.0. Sections 3.2–3.4 and Table 4 provide geometry/load and measured results.

Input geometry: rectangular metallic beams, free span 600 mm (650 mm specimen less 50 mm grip), width 19 mm, thickness 3.3 mm; ideal fixed support at x=0. Apply 1.962 N transverse point load at centroid of the end face. The source used a 200 g hanging mass, optical DIC at the free end, and digital dial gauge; the exact contact geometry and clamp compliance are not reported. The simulated displacement is incremental with applied transverse load; self-weight is not reapplied as part of the increment. Poisson ratio 0.3 as in published numerical setup.

Inputs: independently determined dynamic E from the authors' free-vibration frequency and Ansys modal back-analysis, rather than static FEM back-analysis. These moduli are 186.5 GPa (steel, 7.0 Hz), 63.8 GPa (aluminum, 7.2 Hz), 86.3 GPa (brass, 4.8 Hz). Comparison targets: static DIC displacement in Table 4 only, not the static-back-calculated E or published FEM predictions. These are distinct measured observables on the same specimens, not independently characterized coupon material properties. All comparisons are fixed-input; no optimization, calibration, or fitting to these static values occurred. The data availability statement provides no raw repeat-level data; numerical measurement uncertainties cannot be quantified from the available published summary. Three repeats are described without repeat statistics.

## Native execution

Exact solver source: PINNeAPPle-Labs/PINNeAPPle commit `06128b4d8d5b5ef5e18efe0355db8ac3bdd16314`, branch `feat/native-regional-tet-elasticity`. Native function `pinneapple_simulation.numerical_solvers.tet_elasticity.solve_elasticity_regions`, 3D conforming quadratic P2 tetrahedra, native sparse direct assembly/solve, no external solver. Meshes are structured six-tet per rectangular cell and exact shared mid-edge nodes. All material, geometric and loading inputs are fixed across refinements. The final level tests cross-sectional refinement separately after axial refinement. Python 3.12, NumPy 2.3.5, SciPy 1.17.0. The preliminary 15 solves loaded the exact unchanged FEM modules with dependency-light namespace imports. After installing CPU PyTorch 2.16.0 and fetching the complete source packages, all three finest-mesh solves were rerun through the normal public import of `solve_elasticity_regions` with identical displacement, stress, strain and diagnostic values (excluding elapsed time). No solver code was patched. Commands: install ordinary PINNeAPPle dependencies for exact source checkout; `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=/path/to/PINNeAPPle/src python cantilever_dic.py results`.

## Results

| Material | Published DIC [mm] | Native FEM [mm] | Signed relative difference |
|---|---:|---:|---:|
| Steel | 14.162 | 13.26755 | -6.3159% |
| Aluminum | 37.214 | 38.78341 | +4.2173% |
| Brass | 30.251 | 28.67251 | -5.2180% |

Five mesh levels, 15 runs: 576, 2,304, 4,608, 6,912, 20,736 volume tetrahedra; finest 33,813 nodes. Final refinement relative changes 0.02031%, 0.01901%, 0.02178% (steel, aluminum, brass respectively; denominator finest result). Mean absolute displacement difference 1.34745 mm and mean absolute relative difference 5.25036%. Max finest native free residual 1.35e-8, relative force balance 1.09e-7, relative moment balance 5.01e-8, work-balance discrepancy 5.46e-5 and quadrature-energy discrepancy 5.45e-5; calculated native reaction transverse resultants 1.962124 N, 1.962099 N, 1.962171 N (expected +1.962 N). Volume 3.762e-5 m³. Refer to `results.json` for all diagnostics.

## Interpretation and limits

Mesh-dependence at the finest levels is much smaller than the experimental discrepancy, but observed stabilization is not a proof of asymptotic convergence or a statistical uncertainty interval. Real experimental uncertainty cannot be established without repeats/uncertainty or raw DIC calibrations. Dynamic E differs from static E (source discusses approximately 4–6% discrepancy), and the change in elastic modulus method, clamp/contact idealizations, exact DIC marker location and geometric nonlinearity are plausible contributors to difference; no attempt to assign causal shares. Deflection is approximately 2.2–6.5% of the beam span: kinematics are linearized and the largest value motivates geometric-nonlinearity sensitivity, not raising a pass threshold. Point-load singularity makes local peak stress unsuitable as a validation observable. No measured stress field is available, so no stress field agreement claim. No formal acceptance threshold was supplied, no engineering qualification asserted. This is one benchmark setup tested across three material specimens.

`PINNeAPPle_FEM_DIC.png` compares published DIC displacement with computed displacement and depicts finite-element mesh refinement. `*_nodal_finest.npz` preserve solver-native geometry/connectivity, displacement, applied loads and reactions. The command above saves the full quadrature strain/stress result from the finest mesh, not merely derived curves. `results.json` contains all 15 measured and computed comparisons and numerical diagnostics. `public_entrypoint_repeat.json` contains the 3 independent execution repeats confirming the normal import. `plot_results.py` regenerates the plot from results JSON.
