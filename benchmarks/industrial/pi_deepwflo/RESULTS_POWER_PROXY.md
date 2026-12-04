# Frozen FNO: wind-layout power-proxy ranking

[Source article](https://doi.org/10.1016/j.egyai.2025.100553) · [CFD archive](https://doi.org/10.5281/zenodo.15809637) · [Model card and weights](MODEL_CARD.md)

![Normalized cubic power proxy on 16 held-out layouts and sensitivity to rotor strip sampling](figures/pi-deepwflo-power-ranking.png)

This is an **instantaneous relative power proxy**, not annual energy
production (AEP) or a replication of the paper's 1.25% reported AEP
error. The archive provides one cropped 15-label field per layout with
varying actual uniform inlet speeds; it does not provide the annual
joint wind speed/direction distribution, the exact turbine power curve,
or the post-processing protocol used to produce the published AEP rank.
The baseline uses the already archived checkpoint; its SHA-256 was
verified on load. **No new model was trained.**

## Protocol

Use the same 16 test-layout IDs. For each rotor center, sample axial
velocity using a short crosswind strip 16 native pixels upstream,
half-width 8 native pixels. Bilinearly sample all fields at the same
positions. Cube each rotor-strip mean, average across turbines,
and divide by the provided inlet speed cubed. This elementary index
reduces the direct scaling effects of turbine count and reference
inlet speed; it does not erase operating-condition effects. A
horizontal strip does not measure a full rotor disk. Sensitivity
variants used offsets of 8 and 24 pixels, and half-widths of 4 and 12
pixels. Compare FNO and 50×50 block-averaged CFD against the original
400×400 CFD. The cubic sum without normalization is retained as a
rank-only confounding diagnostic, not an alternative headline metric.

## Results

| Primary strip | Spearman vs native CFD | Median absolute error (percentage points) | Top-3 overlap |
| --- | ---: | ---: | ---: |
| PINNeAPPle FNO, 50×50 | 0.903 | 1.377 | 1 / 3 |
| Same CFD, downsampled to 50×50 | 0.959 | 0.373 | 3 / 3 |

FNO agreed with native CFD on **105 of 120** strict comparisons (87.5%).
Across the five strip definitions, Spearman fell between **0.891 and
0.938**, but top-three overlap was only 1–2 of 3 and median index error
ranged from 1.03 to 5.96 percentage points. The unnormalized cubic sum
had primary rank correlation 0.997; that number is strongly influenced
by inlet-speed and turbine-count differences rather than wake quality.
The normalized result supports a screening role, **not selecting a
winning layout from the FNO alone**.

[Raw per-layout CSV](power_proxy_heldout.csv) · [Checks and results JSON](power_proxy_results.json).
Three regression tests passed: normalization against uniform inflow,
coordinate alignment across resolutions, and rank reversal. The 0.8
rank threshold is a screening diagnostic, not a design-validation
criterion. No hours, power curve, or wind rose were assumed, and this
result cannot be stated in MWh or compared numerically with the paper's
AEP error.

```bash
# Fetch only the test IDs listed in wind_fno_results.json if needed.
OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. python benchmarks/industrial/pi_deepwflo/check_power_proxy.py /tmp/pi-deepwflo --out /tmp/pi-deepwflo-power
PYTHONPATH=. python benchmarks/industrial/pi_deepwflo/test_power_proxy.py
```
