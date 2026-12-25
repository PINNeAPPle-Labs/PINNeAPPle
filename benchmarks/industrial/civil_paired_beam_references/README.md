# Civil educational paired beam references

Two **distinct** protocols are retained: low static transverse-load cantilever (inventory `lab_structures:cantilever`, built-in compatible formulation with incompatible-mode hexahedra cross-checked against CCX), and unloaded linear modal cantilever (inventory `lab_calculix:modal_cantilever`). These are **not aliases** for one physical solution. Existing original API and nominal legacy protocols remain untouched; this is a low-scale mathematical classroom specimen study, not exact nominal legacy qualification, load rating, device design, controls or operational vibration prediction. No dynamic forced excitation, stability/collapse, or post-elastic behavior.

## Reproduction

Native CCX 2.20 on PATH (set UCX_VFS_ENABLE=n if needed). Existing solid_fem.py / study.py / runner.py / frd.py blobs match exact source base 857107e129179e6fea972bc1640a94ba82d0fedf.

```sh
python benchmarks/industrial/civil_paired_beam_references/run.py --out ./beam-evidence
pytest -q tests/test_civil_paired_beam_references.py
```

The static native CCX deck uses exactly the consistent nodal face traction of the built-in FEM, not a different equally distributed nodal force. Actual support reactions are compared to independent force and moment resultants; independent built-in assembled condensed stiffness energy versus half external work, Timoshenko tip displacement and beam-theory quarter-length outer-fibre stress. Modal decks have no CLOAD and four free-vibration modes; cross-check native DAT/FRD eigenfrequency tags and first two analytical Euler–Bernoulli bending shapes. Both actual C3D8I geometries, connectivity, solver fields, logs and settings are archived. No standalone CAD.

## Executed numerical evidence

- 16 deterministic independent specimen groups, **32 native CCX solves and 16 additional built-in static FEM solves**, plus 3 meshes for each protocol. Mesh sizes 96/432/1,536 elements. Final tip-deflection sensitivity .39658%, first two eigenfrequency sensitivity .26334%; fine static reference discrepancy .6753%, fine modal first-two error .4012%.
- Static campaign maxima: Timoshenko tip relative error 1.11124%, quarter-length stress reference .025162%, native force residual 1.15861e-5, moment residual 1.24084e-6, same-mesh cross-solver displacement error 3.24369e-6, assembled strain-energy/half-work error 2.7889e-11.
- Modal campaign max first-two Euler–Bernoulli frequency difference .67691%, mode-shape relative residual .223683%, exact zero clamped modal displacement. Four native modes retained; only first two have analytical comparisons here.
- VeriPhysics **REVIEW**, 146 passed, 2 not run (no learned model or measured experiment). Closed-form and independent numerical baselines are the actual objective; no unnecessary fabricated neural checkpoint, epochs or train/locked split. All groups evaluated without fitting.
- Three focused tests pass with actual CCX, including two protocol decks and malformed mode-tag rejection. Ruff clean. Dataset SHA256 `cfd48da412127163b213c547f846bb142bbda9890c09e2ca3768e447f916abe9`. Native and compact dataset/plot archived separately. Numerical comparison only, no product qualification.
