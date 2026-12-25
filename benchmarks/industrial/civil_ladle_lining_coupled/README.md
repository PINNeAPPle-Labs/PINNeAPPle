# Indicative civilian tapered ladle lining surface-coupled thermal case

Separate synthetic civil metallurgical thermal/lining reference related to `wear_twin:pig_iron_ladle`. Original preset and actual plant geometry remain untouched. Approximate conical ladle profile from indicative proportions (bottom radius 1.93 m, top radius 2.23 m, wall height 4.65 m, flat bottom), four schematic zones including floor, metal-zone label, slag-line label and rim, with generic prescribed recession and exposure, **not** a molten bath, actual fill/slag-line positions, chemistry, operating condition recommendation, calibrated wear law or lining life/safety assessment.

```sh
python run.py --out evidence --generate-only
python run.py --out evidence --fit-existing
python -m pytest test_run.py -q
```

Unlike the earlier BOF local independent columns, each finite-volume lining column here exchanges **conservative lateral conduction with adjacent azimuth/axial or radial floor cells and the floor-wall corner**. True triangulated contour with a floor axis triangle fan, analytic frustum/annulus area, fixed tangent layer areas, effective lateral overlap at equal normalized depth indices; explicit lateral substeps selected by a positive coefficient bound .8, followed by implicit through-depth solve. This is a surface-coupled slab graph, not full solid 3D conduction or moving-surface geometric remapping. Working thickness from four illustrative zone values minus prescribed recession, backing .15m. Generic exposure cycle 460–620 K peak parameter, not an actual metallurgical process temperature. Recession is input geometry independent of thermal state, no prediction of wear.

## Native evidence

20 true native geometry/configuration cases grouped 12/4/4; each 672 columns, 2,664 vertices, 1,320 triangles, 9 depth cells and 96 thermal steps; 1–3 explicit lateral substeps; actual remaining thickness .19893–.36516 m and prescribed recession 1.289–24.496 mm. Final temperature 309.824–469.423 K. Signed lateral exchanges span −1.694e7 to +1.685e7 J/m² and cancel physically across graph. Native maximum cumulative local/global, stepwise and lateral cancellation relative errors 1.732e-14 / 7.146e-16 / 9.614e-14 / 2.498e-16. Maximum lateral stability .77883. Equilibrium exact; constant uniform independent prior slab solver comparison 1.763e-12 K and analytical steady series resistance error 2.274e-13 K.

- Actual triangulated area relative error vs analytic area at azimuth 12/24/48: 1.6929%→.4258%→.1066%.
- Coupled surface refinement at 1/2/4 (both azimuth and axial/floor counts): stored energy 4.24058→4.24250→4.24327 GJ; final outer area-mean temperature 335.459→335.453→335.454 K. Absolute lateral exchange 42.147→62.552→75.589 MJ; **not converged**, finest-pair relative difference / finest 17.247%. Additional local 5% sensitivity screen introduced after observing native refinement and before fitting; retained failed, no claim of convergence in lateral field.
- Depth refinement 3→6→12→24 working cells, stored energy 4.22593→4.24603→4.25252→4.25413 GJ, outer-cell area mean 338.832→335.602→332.159→330.401 K (cell depth changes). Final 12→24 outer difference 1.759 K retained, no local-field convergence claim.
- Temporal 48→96→192→384 steps, stored energy 4.23641→4.24710→4.25252→4.25525 GJ, final finest-pair outer .0661 K difference. No experimental validation.

## Pointwise research model

Actual 80 epochs, 3,414 parameters GELU MLP15→48→48→6, seed14917, 8,064 train / 2,688 dev / 2,688 locked cells with disjoint geometry ID. Inputs native centers, four zone indicators, known static remaining thickness and prescribed exposure and six configuration values; no claim to forecast future recession or lifecycle. Train-only normalization and ridge lambda1 comparator, dev-only empirical marginal interval radii, correlated surface cells not IID. Targets inner/outer cell temperatures, stored energy, heat in/out and signed lateral energy per area.

Scaled locked RMSE model .07976/.08043/.11110/.08423/.06988/.74090 vs ridge .06126/.17376/.11243/.06751/.19021/.94479 in target order. Empirical marginal coverage .8683–.9658. Predicted local energy relative residual .006206 and max global .016948, within .02 gates. **VeriPhysics REJECT:** 12 passed, 3 failed (native surface lateral sensitivity, inner-K and heat-input baseline comparisons), one not run (physical validation). No locked tuning.

Actual 3D surface vertices/triangles/cell IDs, analytic areas, adjacency edge lengths/distances, coordinates, depth temperatures, layer thickness, recession prescription, energy quantities and per-case content hashes preserved. Raw native hash manifest `a06ab9f9ae698501ec261e04ce0b05277fdc5dd80dfcf28b5e8ab455d0fe2995`, checkpoint `8ee9ffad55e1813d665f9881d749ef18680cf7ea565a672d6787b8a500dae4ef`, report `225eecfa9bb78fbe997d06eb83e29a9674673ae4fb61a573fa912f4ebdaad50a`. Actual mesh plot, locked model estimates/targets and source retained. Three tests passed, Ruff clean; generated indicative geometry/code/data Apache-2.0. No fabricated solid CAD or actual plant-life claim.
