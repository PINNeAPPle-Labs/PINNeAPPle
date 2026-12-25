# Abstract dimensionless exponential identifiability

Companion mathematical teaching example to the two original inverse preset identifiers, which are not modified, exercised or physically validated here. The two coefficients and independent coordinate are dimensionless abstract numbers; no material, chemistry, actual temperature, calibration or applied recommendations. A fixed-coordinate curve determines one coefficient combination only. Two distinct abstract coordinates can supply a rank-two local sensitivity. Structural rank is not equivalent to precise numerical parameter recovery.

```
python -m examples.inverse_problems.abstract_exponential_identifiability --out results/abstract_inverse
```

20 independently generated synthetic configurations, fixed 12/4/4 design groups. Gaussian synthetic observations at two calibration coordinates and two separately held-out response coordinates; compare one vs two. Exact scalar response and independent high-accuracy IVP; structural rank checked with SVD and exact ambiguity pair. Training-only synthetic truth moment prior, fixed regularization; actual per-case normalized posterior grid quadrature. Three grid levels on a training case only, no locked refinement or selection. Gaussian posterior mean and covariance, predictive mean and standard deviation include observation noise. Dev-only empirical maximum-standardized-residual multiplier across held-out samples, only four independent calibration configurations, no formal nominal coverage claim. Baseline is training-prior-mean response. Actual inference artifact not a trained neural surrogate; no 80-epoch fit is warranted for this analytical inverse benchmark. Explicit VeriPhysics surrogate-gate records, missing physical validation and nonidentifiability not passed. No geometry, operational interpretation or physical approval.


## Actual fixed mathematical campaign

Three new tests pass, Ruff clean. 20 synthetic configurations, 4 coordinates × 5 samples each. One-coordinate second singular value 2.294e-18; exact ambiguity pair difference zero. Two-coordinate smallest singular value .27419; rank two locally. Independent IVP max error 7.342e-13. On training-case grid sizes 61/121/241 the final posterior mean differences are 2.639e-4 (one) and 4.502e-5 (two), predictive maximum differences 1.073e-4 and 9.622e-6.

Locked held-out response RMSE .060913 (one coordinate) and .015908 (two), compared with prior-mean baseline .272379. Individual second coefficient RMSE .27355 versus .03334, mean posterior standard deviation .33155 versus .04987. Both four-case empirical coverage 100%, but the one-coordinate interval radius .16517 compared with .04273 with two coordinates; four calibration and four locked cases are insufficient for a formal coverage claim. The original single-coordinate ambiguity remains structurally unidentifiable despite prior-driven posterior means. VeriPhysics gate records 10 PASS, 2 NOT RUN; overall **REVIEW**, no physical approval. No trained neural model; actual inference arrays retained.

Data SHA256 `9a557b9d22f6c4a16ccd190b80b4d3e65f90dbaaf3fe496e6e3d473b5108b7e4`; inference artifact SHA256 `3469dc84562075e118e61f757fb44c650f8273083f9a8ec33e29c2d2e6b15f1c`.
