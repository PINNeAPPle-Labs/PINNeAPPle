# Civil low-load elastic square-bar reference

Independent ordinary classroom static comparison for `lab_structures:torsion`, geometrically distinct from the previously studied annular section. The original nominal lab API and case are unchanged. This is a bounded low-load mathematical elastic specimen, not a component design, load rating, strength calculation, operational joint, propulsion application, optimization or experimental qualification. No strength criterion or nonlinear behavior.

## Reproduce

Native CalculiX 2.20 on PATH; `UCX_VFS_ENABLE=n` if necessary. Existing solid_fem, study, runner and frd modules match base 0d4913dcadd8619fe396345159b19cc13aaae1cf.

```sh
python benchmarks/industrial/civil_square_bar_reference/run.py --out ./bar-evidence
pytest -q tests/test_civil_square_bar_reference.py
```

The same fixed square specimen and specified nodal couple are evaluated with independent built-in incompatible-mode hexahedral FEM and native C3D8I CCX, with identical mesh/loads. Historical mathematical Saint-Venant coefficients for a square section serve as the independent twist and middle outer-surface shear comparison. Native resultant force/moment, independent applied resultant, and assembled built-in stiffness energy versus half external work checked. Native mesh/connectivity, INP/FRD/DAT/status/log, reactions and both numerical fields retained; no standalone CAD.

## Executed evidence

- 16 independent low-load numerical groups, actual native CCX and built-in static FEM for every specimen plus 3 mesh levels (256 / 864 / 2,304 hexahedra). Native final twist-rate mesh change 1.0147%, shear change 1.7953%. Coarse reference errors 4.9459% twist and 8.5995% shear explicitly retained; fine errors 1.3194% and 2.3294%. No universal mesh-independence claim.
- Worst campaign reference deviations: twist 2.31074%, shear 4.05206%. Native force residual max 2.021e-13, moment residual 9.672e-7, applied-resultant error 4.511e-15. Same-mesh cross-solver displacement diff 4.085e-6; independent assembled energy/half-work closure 1.500e-13.
- VeriPhysics **REVIEW**, 114 passed / 2 not run. A trained model is unnecessary: the actual goal is independent analytical/numerical comparison, not regression. No model checkpoint or training split fabricated. Experiment and learned surrogate not run; no certification.
- Three focused tests including real native CCX passed, Ruff clean. Dataset SHA256 `14f1b727dd929ecb4d6cacfc6aa95609d7994bed9490c02280cca28eb0ce98b3`. Numerical data, native solver fields and compact plot/report preserved separately.
