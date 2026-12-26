# Low-load 3D elastic plate-with-hole teaching coupon

Distinct from the previous 2D plane-strain benchmark: fully three-dimensional elastic tetrahedral C3D10 plate with finite thickness and through-hole geometry. Reuses the original `lab_calculix:plate_hole` geometry and supports/traction formulation in a low-load laboratory subset, not the original nominal load protocol. No strength, rating, fracture, penetration, plasticity, safety or product-design optimization is asserted. No legacy API change.

## Reproduction and provenance

Install Gmsh 4.13.1 and CalculiX 2.20; set their binaries on PATH. A first legacy wrapper pilot printed Job finished and wrote native fields, but its generic ERROR check rejected a UCX VFS diagnostic. The subsequent run uses `UCX_VFS_ENABLE=n` and explicitly retains native solver logs; original pilot retained. No numerical parameters changed to address that environment diagnostic. Actual source hashes for study.py, runner.py, frd.py matched base 6e4ee97fab7d2e71c8b5c6df9da7d045b9559ffd.

```sh
export UCX_VFS_ENABLE=n
python benchmarks/industrial/civil_3d_elastic_plate/run.py --out ./plate-results --generate-only
python benchmarks/industrial/civil_3d_elastic_plate/run.py --out ./plate-results --fit-existing
pytest -q tests/test_civil_3d_elastic_plate.py
```

Native Gmsh .geo parametric geometry, C3D10 mesh .inp with connectivity, CCX deck, FRD/DAT/status/log and finite nodal arrays are archived. No fabricated STEP file. Sixteen geometry groups frozen before simulation, split 10/3/3, plus independent nominal three-grid study. The reference is the existing Heywood plane-stress stress-concentration correlation, not an exact finite-thickness solution or experimental qualification.

## Executed results

- Mesh 8,976/20,802/47,353 tetrahedra (17,520/39,065/83,186 nodes). Native net-section normalized axial peak 2.613392/2.591104/2.601712. Final change .4094% below 2% criterion; fine difference 3.5713% from Heywood reference 2.512. This is sample-specific numerical sensitivity, not a certification or general bound.
- All sixteen actual cases finished. Worst support resultant relative imbalance 4.097e-7; worst far-field axial stress deviation .025247%; worst peak-correlation difference 4.5107%; axial support displacement zero.
- Pointwise MLP 8-64-64-2 GELU 4,866 parameters, 80 epochs; fixed initial-geometry node queries (512 per group, including support and hole), train-only normalization and train-only mean baseline. Predicts normalized axial stress/displacement, not full stress tensor.
- Locked normalized axial stress L2 .518359 vs .477638 baseline, displacement .090226 vs .483979. VeriPhysics **REJECT**, 68 passed, 3 failed, 2 not run: stress accuracy and baseline, axial BC violation .110329 normalized. No full surrogate equilibrium or measured experiment. No locked tuning or industrial use claim.
- Three focused tests passed including native Gmsh/CCX. Ruff clean. Dataset SHA256 `5c9c88c5a4b874a85c804669d41dbbd6f7db55b9fa4a05641ead9048eb9fb6f1` and checkpoint SHA256 `95ec9abf3d64c1e53a585070e0b7e6ae9f7fefc68d130fcd48770422a8e89600`. Native and compact artifacts separately archived. Project-native synthetic simulation data only.

## Independent experimental evidence: candidate only (#4032)

The [experimental provenance inventory](experimental_provenance.json) is a metadata-only follow-up. It retains
the current **REJECT** decision and the distinction between an analytical correlation, project-native numerical
solver data and an actual independent measurement. Neither the existing correlation nor the numerical outputs
constitute experimental validation.

The public [Zenodo record 11257192](https://zenodo.org/records/11257192),
*Digital image correlation measurement of linear elastic steel specimen* (DOI: 10.5281/zenodo.11257192),
lists an experiment and a CC BY 4.0 record-level license. Only listing metadata was consulted; no dataset files
were downloaded or inspected. The proposed candidate is **NOT_ASSESSED**, and the comparison is **NOT_RUN**.
The listing distinguishes original measured DIC displacement outputs from interpolated displacement; the separately
named FEM and sampling files are classified as numerical artifacts, not measured observations. Neither category
is a verified measured stress field. Raw DIC displacement outputs should not be confused with raw camera images.

Before using any file, verify its specific rights and attribution, exact specimen and boundary contract, measurement
units and coordinate frame, uncertainty, and independent source/specimen/split identity. Do not use the candidate
for calibration, locked comparison or qualification until those checks are established. No new comparison,
physical claim, fatigue analysis or qualification is made here.
