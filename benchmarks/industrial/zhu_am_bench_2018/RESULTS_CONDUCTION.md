# AMB2018-02: surface melt-pool length with a conduction-only baseline

[Zhu et al.](https://doi.org/10.1007/s00466-020-01952-9) ·
[NIST CBM protocol](https://www.nist.gov/ambench/amb2018-02-description) ·
[NIST melt-pool length results](https://www.nist.gov/ambench/chal-amb2018-02-mp-length)

![Surface melt-pool length vs NIST and predicted Case C thermal section](figures/nist-amb2018-conduction-baseline.png)

**Scope:** independent numerical baseline, not a reproduction of the article’s
trained thermal-fluid PINN. A steady moving Gaussian heats a conducting
half-space (Eagar–Tsai type Green function); we extract the span of the
1563.15 K isotherm along the top surface on the scan axis. We used the CBM
100 µm D4σ spot diameter and constant IN625 properties evaluated from Zhu
et al. Table 2 at the midpoint of ambient and solidus temperatures. B is
the sole calibration case, as suggested by NIST. An effective absorption
coefficient of 0.33657 was fitted to its reported length, then frozen for A
and C. It is a fitted coefficient for this model, not a measured material
property.

| Case | Role | NIST mean ± sample SD (µm) | Baseline (µm) | Signed error (µm) | Published PINN (µm) |
|---|---|---:|---:|---:|---:|
| A | Held out | 659 ± 21 | 630.13 | −28.87 | 594.8 |
| B | Calibration | 782 ± 21 | 782.00 | fitted | 740.3 |
| C | Held out | 754 ± 46 | 753.32 | −0.68 | 732.5 |

A fixed-parameter conduction model is a useful comparator for **this length
metric** in these two held-out conditions. This is not a controlled claim
that conduction outperforms the published PINN; the two methods do not
share a calibration/training budget or prediction targets. The ± bands
represent measurement spread, not confidence or industrial acceptance
intervals. Two held-out conditions do not establish generalization across
machines, alloys, or scan conditions.

VeriPhysics logs the calibration residual, quadrature/time-cutoff
refinement, and the two held-out discrepancies against a descriptive
two-sample-SD criterion. **The temperature applicability check failed.** The raw near-beam peaks are roughly 15,000–18,400 K, well beyond the source property range. The graphic caps the color scale at 2000 K, but the model outputs are not clipped and are retained in the JSON. Agreement on the solidus span does not make the core temperatures credible. Three regression tests passed, including an
independent adaptive integration in physical time. No evidence about
liquid velocity, latent-heat balance, cooling-rate accuracy, or the
authors’ held-out FEM snapshots was produced. The predicted center-plane
section is shown for context; it is not measured thermal imagery. The
full 3D PINN study remains open because its original simulation training
fields were not located.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python benchmarks/industrial/zhu_am_bench_2018/conduction_reference.py --out /tmp/zhu-conduction
PYTHONPATH=. python benchmarks/industrial/zhu_am_bench_2018/test_conduction_reference.py
```

[Measured values and evidence ledger](conduction_reference_results.json)
