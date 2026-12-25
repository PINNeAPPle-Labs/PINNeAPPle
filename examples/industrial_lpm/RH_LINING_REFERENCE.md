# Indicative civil RH vessel and off-axis lining surfaces

Distinct from previous BOF/ladle/refractory lining studies. Reuses existing indicative five-zone RH geometry: lower and upper vessel, floor and two off-axis surface patches. These are separated conceptual surface meshes, not a watertight joined assembly or plant geometry. No actual vacuum engineering, pressure loading, process chemistry, operation, wear life or safety prescription. Generic mathematical heating contrast and prescribed recession are illustrative and independent of real metallurgy.

The existing wear twin preset is unchanged. Local through-thickness thermal columns reuse the corrected civil BOF transient solver; the novel geometry and zone/local-angle exposure mapping distinguish this case. Each surface cell has its own working-layer remainder/backing column, no lateral coupling or dynamic mesh remap. Exact frusta area by zone, surface discretization 1/2/4, separate spatial and temporal thermal sensitivity; independent constant-exposure series resistance and equilibrium checks. Actual triangles, fields, depth, geometry coordinates and per-area heat ledger saved. Off-axis local coordinate uses each patch's local center and axis, not global azimuth.

```
python -m examples.industrial_lpm.rh_lining_reference --out results/rh_lining --generate-only
python -m examples.industrial_lpm.rh_lining_reference --out results/rh_lining --fit-existing
python -m examples.industrial_lpm.rh_lining_reference --out results/rh_lining --render-only
```

20 independent conceptual geometries and prescribed exposure configurations, frozen 12/4/4 design groups. Pointwise standalone research MLP, fixed 80 epochs, stride4 sampled training cells, evaluate full native surfaces on every split, train-only scalers and ridge comparator. Known input geometry and prescribed synthetic parameters only, no thermal/recession labels reused as inputs. Dev-only empirical marginal uncertainty (correlated cells, four dev/locked groups, no guarantee). VeriPhysics numerical-style records and failures preserved. No locked tuning, plant/experimental qualification or fully integrated general LPM claim.
