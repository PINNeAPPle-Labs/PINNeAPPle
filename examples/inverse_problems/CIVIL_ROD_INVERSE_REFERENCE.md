# Civil laboratory rod inverse: spatial film and unknown base boundary

The original rod_h_field (four equal axial zones with known k, base and ambient temperatures) and rod_base_bc (constant film and unknown base temperature, known k and ambient) remain unchanged. Separate ordinary low-temperature cylindrical civil laboratory companion with 20 independent paired geometries, two native solves per geometry, not experimental/industrial validation. The unmeasured true base temperature is masked before inverse prediction in base_bc. No 3D flow or thermal signature optimization.

```
python -m examples.inverse_problems.civil_rod_inverse_reference --out results/civil_rod_inverse
```

Exact piecewise transfer matrices ensure temperature/axial conductive flux continuity across film zones and a convective tip. Actual nodal finite volumes integrate piecewise lateral films over cell halves with exact aligned zone boundaries, mesh16/32/64/128/256, independent analytical comparison and base-inflow vs side/tip energy balance. Native 1D axial coordinates, segment connectivity and cylindrical dimensions preserved, no artificial CAD. Real 256-cell native fields and synthetic noisy thermocouples; calibrated against analytic forward solution (not identical numerical source). 12/4/4 geometry groups with train-only regularized moment prior and bounded nonlinear MAP fit. Local Gaussian covariance from regularized Jacobian and finite-difference predictive sensitivity; known limitations for nonlinear/bounded distributions. Data-only singular values expose local ill conditioning, not global uniqueness. Dev-only empirical max standardised residual factor; four independent dev and four locked groups mean coverage cannot be guaranteed. Prior-mean held-out baseline, actual inference arrays, mesh, observations, report and plot. No neural training claim. Actual VeriPhysics gate records and explicit NOT RUN for physical validation/global identifiability.


## Actual measured campaign

20 independent paired cylindrical geometries, 40 native FV solves with 256 cells / 257 nodes each. 16→256 cells: variable film temperature RMSE .011360→.000044885 K and flux relative error .00088644→.000003466; unknown-base constant-film case .0057984→.000022736 K, flux relative .00059929→.000002342. Approximately second-order in both. Maximum native campaign energy residual 9.508e-12.

Locked temperature RMSE variable film .21740 K vs training-prior baseline 1.44777 K; unknown base .31928 K vs 2.78020 K. Four zonal relative parameter RMSE 13.19%, 6.46%, 15.79%, 6.08%; local data-only Jacobian condition range 30.68–37.80. Unknown-base relative film RMSE 5.19%; reconstructed base temperature RMSE .75942 K (base truth masked during inference); local condition 8.53–15.19. Dev-calibrated marginal coverage 87.5% / 100%, per-configuration simultaneously 50% / 100%; only four independent locked configurations, not formal coverage. Local posterior approximation does not establish global uniqueness; good temperature reconstruction is not uniform film identifiability.

Actual VeriPhysics records 10 PASS and 2 NOT RUN, **REVIEW**, no physical approval. Six combined tests pass, Ruff clean. Data SHA256 `93e340a57e09e1f9b4030ada7d3e0621dd98ee2190695dbca5e732e6de558d16`; inference SHA256 `a89f9cbccf0d88c9c48ac1afaacabb2847e5c94b9c685b12fb26fe680bd4d7d5`.
