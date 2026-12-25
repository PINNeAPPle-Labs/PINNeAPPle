# Civilian low-temperature bench cooling inverse audit

Independent synthetic laboratory Newton-cooling experiment related to `inverse:cooling_h` and `inverse:cooling_h_C`. Retains existing API and original area 0.012 m², 31 temperature samples over 0–1800 s, eight future samples 1900–3650 s, Gaussian sensor error standard deviation 0.3°C. Uses ordinary low-temperature illustrative material and still-air heat transfer; no operational, high-energy or industrial qualification. Lumped uniform-temperature assumption; no measured Biot number, spatial fields, temperature-dependent properties, or actual specimen calibration.

```sh
python run.py --out evidence --generate-only
python run.py --out evidence --fit-existing
python -m pytest test_run.py -q
```

Temperature depends on rate `lambda=h*A/C` (1/s), initial temperature and ambient temperature. Twenty separately drawn synthetic cases with h 7–15 W/m²K, C 250–450 J/K, T0 45–75°C, ambient 20–25°C; groups 12/4/4 train/dev/locked. Analytic forward truth independently checked using DOP853, maximum 5.052e-10°C error in the reference case. Independent trapezoidal integrated heat-flow check over 32/64/128/256 subdivisions: relative energy discrepancy 9.329e-5 → 2.332e-5 → 5.831e-6 → 1.458e-6; energy removed 10,942.714 J. This validates algebra/numerics of the lumped model, not a real specimen.

## Genuine inverse artifact, not neural weights

Train-only broad empirical Gaussian prior in log rate, T0, ambient and log C from twelve synthetic truth labels (standard deviations doubled and floored by predeclared values). Independent Gaussian prior factorization is an illustrative assumption, not a population-calibrated prior. For each group member, infer using early observations only: 401-point fixed log-rate grid with analytically marginalized Gaussian linear-temperature coefficients, 2,048 conditional draws; compare against bounded nonlinear least squares using only the same early observations. Temperature likelihood depends exactly on rate, not C; for the unknown-C variant the posterior on C is its prior. Known-C variant uses independently specified case C to infer h. Both variants share the same rate inference. Doubling C-prior location doubles h posterior draws with identical temperature predictions, verified in regression. No epochs or learned surrogate weights are claimed, as inverse grid inference is the actual algorithm.

Development-only symmetric predictive interval inflation based on noisy future observations (factor 1.0 observed); four dev cases is very small, and 32 predictions in locked cases are not independent population calibration. Future noisy 90% interval empirical coverage 30/32 = .9375. Four locked cases:

| Case | Future latent posterior RMSE (°C) | Early-fit least squares RMSE (°C) | Relative rate error |
|---|---:|---:|---:|
|16|.04051|.05471|.000571|
|17|.06093|.32904|.076891|
|18|.08109|.43331|.025370|
|19|.06596|.11419|.038330|

Structural rank deficiency: the temperature Jacobian log-h and log-C columns are exact opposites; maximum smallest/largest singular-value ratio 1.297e-16. For locked case16 true h=10.981 W/m²K; 90% h interval when C independently known [9.927,12.049], when unknown [8.166,20.511] with assumed prior. Apparent finite prior-dependent h/C marginal intervals do not resolve the structural ambiguity. All four cases' rate errors below .15; future RMSE below 1°C. **VeriPhysics REJECT** (11 pass, 1 fail, 1 not run): rejection explicitly for identifying h and C individually from temperature alone; forward-prediction and rate gates pass, real physical validation not run. No claims of accepted unknown-C identification.

Frozen source data SHA `2e3e0867420ea1625464711ddcf0c9d0cb2d3484f90dc42824992f9af8c3d5fd`, posterior artifact `49bc212c63d619acc475f55f9722c854200f2c00170733cd6cdf17f9a1cb35e0`, report `a1f79203253565ca92fde59703df32067bb2f6a007555b8c52d4f60e84cd4b5f`. Source, truth/noisy observations, posterior weights/draws, rate/temperature quantities, h scenarios, prior, validation-calibrated intervals, baseline, rank values and plot preserved, with integrity checks. Three focused tests passed, Ruff clean. Generated synthetic data/code Apache-2.0, no invented CAD or geometry.
