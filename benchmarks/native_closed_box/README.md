# Native three-dimensional, closed rectangular lid-driven water cavity

This benchmark compares the native PINNeAPPle 3D finite-volume solver with independent, published water-laboratory velocity measurements. It is not industrial qualification, a turbulence benchmark, or a validation of pressure or spanwise velocity against measurements.

## Experimental provenance and match
Guermond, J.-L., Migeon, C., Pineau, G., Quartapelle, L. (2002), "Start-up flows in a three-dimensional rectangular driven cavity of aspect ratio 1:1:2 at Re=1000", Journal of Fluid Mechanics 450, 169–199. [Author-hosted publication](https://people.tamu.edu/~guermond/PUBLICATIONS/guermond_migeon_quartapelle_JFM_2002.pdf). SHA-256 f881f04e0bc1a22774069a30f4c709fe9750bf1bc065f5823ac368fafd463fb5. Smooth unperturbed water-cavity case, B=62 mm and span 2B=124 mm, U=18 mm/s, Re=1000. Fluid at rest initially, lower wall translates in negative x, other walls fixed; a linear start-up ramp to U over nondimensional 0.0146 approximates the short experimental belt acceleration. Use nondimensional coordinates B, speed U, time B/U, viscosity 1/Re. Shift the paper's span coordinate z by +1.

Figures 11–13 on printed pp.186–188 (PDF pp.18–20) contain both experimental X markers and numerical solid curves. Only the markers were extracted manually at 180 dpi, four clearly distinguishable coordinates per component per panel for each of three planes and three times: 72 observations, not 72 independent runs. Digitized marker centers and axis bounds are included; their inversion in digitize.py is reproducible. No original PDF or figure copied here; factual sampled coordinates with attribution are not asserted to be openly licensed raw PIV data. The author PDF is publicly readable; paper copyright remains with its owners. The authors report measurement precision better than 3% and repeated observations, but do not provide a formal uncertainty distribution or raw data. Assumed conservative manual marker-center extraction ±4 pixels gives ±0.011B and ±0.022U, roughly; plots include the extraction allowance plus 3% relative precision as an illustrative bound, not confidence intervals. The CSV is SHA-256 locked before numerical comparison; no parameter fitting or model training uses these observations.

## Numerical method and evidence
Native NumPy/SciPy 3D staggered finite-volume MAC, conservative centered momentum flux with a predeclared 0.05 upwind stabilization fraction, no-penetration and tangential no-slip using ghost interpolation at solid walls (moving face prescribed); projected explicit midpoint update, exact separable discrete Neumann pressure projection with cosine transforms. All three components and spanwise variation are evolved; no external CFD solver or 2D reduction. Pressure output is the final discrete projection correction divided by dt, not a validated physical pressure reference. Closed-box scope only; it does not implement generic unstructured features, compressibility, turbulence closure, inlets/outlets, free surfaces, or all engineering conditions.

Run from this directory with PINNeAPPle installed (or PYTHONPATH pointing to its src):
```sh
mkdir -p outputs
python run_native.py 16
python run_native.py 24
python run_native.py 32
python run_native.py 40
python run_native.py 48
python run_native.py 32 2
python compare.py
```
Dependencies: NumPy, SciPy, Matplotlib. Independent refinement doubles span cells; record times 0,2,4,6,8,10,12. Time sensitivity compares fixed mesh 32×32×64 with half time step. Comparisons are at the locked experimental marker locations and on common physical volume points; no extrapolation. Results in outputs/comparison_metrics.json and measured_predicted.csv; NPZ contains coordinates, seven transient velocity fields, final faces and pressure correction. Diagnostics include wall-normal velocity, divergence, CFL, runtime and arithmetic momentum update consistency (not a physical force balance). Run focused unittest discover in repository tests using pattern test_native_closed_box.py.

A decreasing discrepancy is evidence for this particular flow rather than a universal validation. The current study still has spatial discretization sensitivity, digitization uncertainty, idealized acceleration, and no measurement comparison for w or pressure. No claim of formal uncertainty, asymptotic convergence, certification, industrial fidelity, or a trained model.
