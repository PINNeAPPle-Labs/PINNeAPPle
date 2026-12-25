# Indicative civil stepped-shaft liner with zonal backing

Independent thermal geometry companion to `wear_twin:smelting_reduction_reactor`. Original wear-twin registry/geometry unchanged. Five schematic liner zones and segmented upper shoulder from indicative profile proportions, with a continuous closed floor, no ports or equipment geometry. This is **ordinary imposed thermal exposure and prescribed recession only**, not a reduction/combustion chemistry, process/production model, actual reactor operation, lifetime or industrial safety qualification.

```sh
python -m benchmarks.industrial.civil_stepped_shaft_lining.run --out evidence --generate-only
python -m benchmarks.industrial.civil_stepped_shaft_lining.run --out evidence --fit-existing
python -m pytest benchmarks/industrial/civil_stepped_shaft_lining/test_run.py -q
```

Distinct from previous converter independent slabs and simple tapered ladle constant-backing graph: a five-zone multi-frustum shell with roof slope change and floor/wall joint, 816 surface cells, 3,240 vertices and 1,608 triangles at native mesh. Shared #149 conservative thermal solver extended with **optional zonal backing thickness** (default .15 m preserved exactly; regression tests verify). Through-depth working/backing layers (8+4 cells), conservative lateral graph with shared-edge effective cross section, positive substeps then implicit depth solve. Variable backing stretches same-index normalized depth cells; not an exact volumetric solid-interface mesh. This geometry is physically interpretable as an indicative lining graph, not a plant drawing or full CAD.

20 real independent numerical configurations, 12/4/4 geometry groups, 96 thermal steps each, up to 2 lateral substeps (max positivity coefficient .5242). Actual working thickness .3432–.5345m, backing .1154–.2308m, prescribed static recession 2.532–32.855mm, final cell temperatures 303.003–468.623K under illustrative moderate heating. These temperatures do not represent molten-metal or reaction conditions. Max native cumulative local/global, stepwise and lateral cancellation relative errors 1.8241e-14 / 4.050e-16 / 1.551e-13 / 8.195e-17. Independent zone-dependent analytic series resistance steady outer error 2.274e-13 K, equilibrium exact.

- Surface area approximation versus true frusta: 1.5283%→.3843%→.09621% at 1/2/4 geometry resolution. Actual surface-thermal stored 8.69362→8.69392→8.69406 GJ; outer area-mean 315.7941→315.7917→315.7907 K. Absolute lateral exchange 53.214→69.426→77.163 MJ, last-pair difference / finest 10.0259%, exceeds retained predeclared 5% screen. Not converged.
- Depth 4→8→16→32 working cells: stored 8.63941→8.70275→8.71775→8.72144 GJ, finest outer-cell mean change .5834K (cell center changes). Not global field convergence.
- Time 48→96→192→384: stored 8.69090→8.70871→8.71775→8.72230 GJ; finest mean outer difference .0211K. No experimental validation.

## Fixed pointwise research surrogate

Actual 80 epochs, 3,558 parameters GELU MLP18→48→48→6, seed15117, 9,792/3,264/3,264 train/dev/locked cells grouped by geometry. Inputs known geometry coordinates, zone indicators, working/backing thickness, exposure and seven prescribed design parameters. Targets inner/outer temperatures, stored, input/output heat and signed integrated lateral energy per area. Train-only normalization/ridge, dev-only empirical marginal intervals; cells are correlated, not independent observations. No locked tuning or actual wear prediction.

Scaled held-out model RMSE .11854/.11773/.14847/.12496/.11188/1.79291 vs train ridge .03854/.26857/.06655/.03637/.30444/1.04563 in target order. Empirical coverage .8532–.9599 across six targets, no IID guarantee. Predicted local energy residual .008292/max global .005965 pass .02 threshold. **VeriPhysics REJECT:** 10 passed, five failed (surface lateral sensitivity, inner temperature, stored, input heat, lateral energy ridge comparisons), one not run (physical validation). Preserve all failures.

Raw native hash manifest `69db8317e1484f137745f1f07e3bec360e3846b0ca663fa4ded4ca5b645c6acd`, checkpoint `0c7bf5774d8bb3c53c135f9f9133b16efbaabb573262f0a35ab75729c597dd18`, report `0c9d09ad02eedcaa2d6711ef5da2c4f60aac046a7b6562f30b2cfe7f6f4a99d9`. Archive includes actual analytic profile, surface mesh vertices and triangles, topology/adjacency/edge dimensions, zones, depth/temperature fields, zonal backing, prescribed recession and all energy terms, actual model/archive and plot. Three focused tests passed, Ruff clean including shared compatibility extension. Generated data, geometry, code Apache-2.0, no fabricated solid CAD.
