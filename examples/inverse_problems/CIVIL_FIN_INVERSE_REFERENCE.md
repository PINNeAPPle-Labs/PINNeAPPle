# Civil laboratory pin-fin inverse observation audit

The original fin_h, fin_h_k and fin_h_k_flux APIs and previous one-configuration PINN inverse work remain unchanged. This companion covers 20 synthetic independent ordinary low-temperature cylindrical fin geometries and conditions with genuine 1D nodal finite volume labels (base prescribed temperature, convective tip and lateral film). No numerical fluid-flow resolution, radiation, three-dimensional CAD, industrial qualification, experimental validation or specialized applications.

```
python -m examples.inverse_problems.civil_fin_inverse_reference --out results/civil_fin_inverse
```

A native five-resolution mesh study checks temperature against the legacy analytical convective-tip expression and integrated base flux against independent side+tip loss. Real axial node coordinates and segment connectivity saved with cylindrical dimensions (not fabricated full CAD); 256 axial cells per configuration. Temperature depends on the ratio h/k, so its profile is invariant under proportional scaling of both, while the base heat flow changes. Three inference modes mirror the distinct original measurement assumptions: known k with temperature, both unknown temperature-only, both unknown temperature and base flux. Independent numerical forward truth and analytic inference differ, synthetic noisy separate calibration and withheld temperature locations plus independent replicate base-flux measurement. Fixed 12/4/4 geometry groups, train-only regularized log-coefficient moment prior, normalized actual posterior grid quadrature, 61/121/241 training-case resolution sensitivity, dev-only empirical uncertainty multiplier. No neural model or fake training epochs. Actual per-case inference artifact, native fields, geometry/mesh, observations, gates and plot. Four independent dev groups and four locked groups do not support guaranteed uncertainty coverage. Original temperature-only h/k rank ambiguity not declared resolved by posterior means. VeriPhysics report explicitly lacks experimental validation.


## Measured civil laboratory study

20 actual independent native FV configurations, 256 axial cells/257 nodes each. Maximum campaign energy residual 3.547e-12. Reference 16→256 cells: temperature RMSE .012648→.000049747 K and base-flux relative error .00142139→.00000555722, approximately second-order. Scaling h and k jointly by two produced identical temperatures and exactly double base heat flow. Final posterior training-case grid mean differences 6.8e-15, 2.307e-4, 4.04e-14 in the three modes.

Locked known-k / h+k temperature-only / h+k with flux respectively: temperature RMSE .50294/.49936/.49946 K; replicate base-flux RMSE .004871/.113060/.014497 W. Relative h and k RMSE when both unknown: 22.03%/22.03% using temperature only vs 3.61%/3.27% with flux. Mean log-scale posterior standard deviations .20022/.20026 vs .02780/.02975. Marginal empirical coverage 91.67%/87.5%/91.67%; simultaneous per-configuration coverage 75%/50%/75%, only four locked configurations. No guaranteed coverage. Explicit ratio ambiguity remains without flux. Actual VeriPhysics gate records 17 PASS and 2 NOT RUN, overall **REVIEW**, no physical approval.

Six combined tests passed and Ruff clean after focused style correction; deterministic replay produced byte-identical data/inference hashes. Dataset SHA256 `e572dba0e1f80627122b3312bf21c4b9a7fec5ae6911eecbd76d25fd840ef9a0`; inference SHA256 `5939f2bf3a65e7540eeb8de5ae6131e7d05ac682493a3bd46f733619530133be`.
