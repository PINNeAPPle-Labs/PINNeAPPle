# Visual comparison with Curl & Hu (2026)

[Paper](https://doi.org/10.1016/j.aitf.2026.100040) · [Input data](https://doi.org/10.5061/dryad.k0p2ngfp5) · [Protocol and evidence](RESULTS.md)

## Figure 7 counterpart

![Case 1601: PINNeAPPle prediction, authors’ CFD and absolute error](figures/fig7-case-1601.jpg)

[Original Figure 7](https://ars.els-cdn.com/content/image/1-s2.0-S3050585226000145-gr7_lrg.jpg). Case 1601 matches the caption conditions to their reported rounding, except chip 2 power is 1336.779 W from the deposit versus 1336.76 W in the caption. PINNeAPPle seed 42 gives 1.485 K MAE and 9.686 K maximum absolute error in this case. The original Table 6 gives 1.534 K and 8.849 K. The CFD field is from the authors; only the surrogate and error were recomputed. All maps plot the original nodes without spatial interpolation.

## Figure 8 counterpart

![Mean absolute temperature error over 400 held-out simulations, PINNeAPPle POD-NN vs POD-ridge](figures/fig8-mae-400-cases.jpg)

[Original Figure 8](https://ars.els-cdn.com/content/image/1-s2.0-S3050585226000145-gr8_lrg.jpg). This is pointwise MAE over the same held-out cases (1601–2000). Both replication panels use a common 0–5 K scale; the printed paper image has a different color scale, so compare spatial patterns. Both models show localized error near the chips and the mixing region under the center outlet. The spatial mean of these per-node MAEs is 1.448 K for POD-NN (seed 42) and 1.359 K for POD-ridge. No CFD was rerun.

## Regenerate

After downloading the documented data, from the root of the repository:

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python benchmarks/industrial/curl_hu_coldplate/plot_comparison.py /tmp/curl-hu-fields --mode single --out /tmp/curl-hu-maps
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python benchmarks/industrial/curl_hu_coldplate/plot_comparison.py /tmp/curl-hu-fields --mode full --out /tmp/curl-hu-maps
```
