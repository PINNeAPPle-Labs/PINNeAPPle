# Indicative civil RH vessel and off-axis lining surfaces

Distinct from previous BOF/ladle/refractory lining studies. Reuses existing indicative five-zone RH geometry: lower and upper vessel, floor and two off-axis surface patches. These are separated conceptual surface meshes, not a watertight joined assembly or plant geometry. No actual vacuum engineering, pressure loading, process chemistry, operation, wear life or safety prescription. Generic mathematical heating contrast and prescribed recession are illustrative and independent of real metallurgy.

The existing wear twin preset is unchanged. Local through-thickness thermal columns reuse the corrected civil BOF transient solver; the novel geometry and zone/local-angle exposure mapping distinguish this case. Each surface cell has its own working-layer remainder/backing column, no lateral coupling or dynamic mesh remap. Exact frusta area by zone, surface discretization 1/2/4, separate spatial and temporal thermal sensitivity; independent constant-exposure series resistance and equilibrium checks. Actual triangles, fields, depth, geometry coordinates and per-area heat ledger saved. Off-axis local coordinate uses each patch's local center and axis, not global azimuth.

```
python -m examples.industrial_lpm.rh_lining_reference --out results/rh_lining --generate-only
python -m examples.industrial_lpm.rh_lining_reference --out results/rh_lining --fit-existing
python -m examples.industrial_lpm.rh_lining_reference --out results/rh_lining --render-only
```

20 independent conceptual geometries and prescribed exposure configurations, frozen 12/4/4 design groups. Pointwise standalone research MLP, fixed 80 epochs, stride4 sampled training cells, evaluate full native surfaces on every split, train-only scalers and ridge comparator. Known input geometry and prescribed synthetic parameters only, no thermal/recession labels reused as inputs. Dev-only empirical marginal uncertainty (correlated cells, four dev/locked groups, no guarantee). VeriPhysics numerical-style records and failures preserved. No locked tuning, plant/experimental qualification or fully integrated general LPM claim.


## Measured fixed research campaign

20 actual native design configurations, each 1,464 surface cells / 5,856 vertices / 2,928 triangles, 12 local depth cells, 96 steps. Maximum cumulative heat residual 2.215e-14, maximum time-step residual 1.089e-13. Remaining layer range .21651–.26376m; prescribed synthetic recession 1.943–25.019mm; outer-cell temperature 313.548–351.985 K. No life or operation inference.

Total surface area error relative to exact original profile frusta .572785%→.161370%→.0600815% for surface resolution 1/2/4; off-axis patch area error .285334%→.0178477%. Independent steady series-resistance outer-cell error 1.137e-12 K; equilibrium exact. Spatial 16→32 working cells stored-energy change .0183%, outer-cell sampled temperature change 1.609 K (different cell-center positions); time192→384 stored change .0632%, outer-cell temperature .07777 K. Explicit sensitivity, not all field convergence.

Standalone pointwise research model 5,637 parameters, 80 epochs, .5493s measured CPU, 4,392 stride4 training cells, complete 5,856 locked cells. **REJECT**: all five standardized RMSEs worse than ridge (.6564/.9398/.9414/.9689/.8973 vs .4162/.5677/.5666/.5697/.5601), surrogate energy residual 7.937% >2%, empirical marginal coverage60.66–82.86% below fixed threshold. Native conservation passes. Actual gate records 2 PASS/3 FAIL/1 NOT RUN. No retuning after locked outcomes. Six combined tests pass, Ruff clean. Native full hash manifest SHA256 `ea36b5494bdbac8659e7a595d0a148d3dd0c944247944c5c7d9f6c801c7b1d23`, checkpoint SHA256 `50482c089cc11da7dae8bee90f01bddc8e965d014b668a6aabe559ae504331f9`.
