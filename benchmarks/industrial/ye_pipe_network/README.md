# Seven-pipe hydraulic transient: independent reference audit

[Ye et al. (2024), Water Research 257, 121648](https://doi.org/10.1016/j.watres.2024.121648), §3.1. This is the reference-generation step for a PINNeAPPle reproduction, not a trained PINN result. The author data-availability statement is on request. The laboratory case and field-noise replicates are out of scope for this step.

## Protocol and artifacts

The independently implemented 1D method of characteristics (MOC) uses the pipe topology and parameters reported in §3.1 and Fig. 2(a). It starts from the analytic steady state with zero demand. The only withdrawal is at node 3; its time-dependent square-root head coefficient is approximated using manually read knots of the reported **EWC demand trace** in Fig. 2(b), normalized at 49 m. That trace is an output, not the original orifice-area input schedule. The assumptions in [scenario.json](scenario.json) are therefore not substitutes for unreleased author conditions or raw time series.

- [Solver](moc_reference.py), [reference arrays](evidence/reference.npz) and [numerical metrics/checksum](evidence/metrics.json). The arrays contain time in s, node heads in m (columns in node-ID order 1–7) and withdrawal in m³/s. No learned model or CFD was used.
- [Fig. 4 visual audit](evidence/figure4_audit.svg), [digitization script](compare_figure4.py) and [approximate metrics](evidence/figure4_audit.json). The blue MOC lines were estimated from the publisher's raster figure; overlapping lines may mask portions. No pixel-derived number is an exact paper benchmark.

## Checks and decision

For 40 and 80 cells per pipe the maximum junction flow imbalance was 3.5e-17 m³/s. The maximum head RMSE across five junctions between grids was 0.000132 m. Without demand, the steady solution drifted by less than 1.5e-12 m. Reservoir heads were exact; all heads were positive and finite; the generated arrays reloaded exactly.

The figure comparison **did not pass**: the three held-out nodes (2, 3, 5) have approximate RMSEs of 9.4, 8.6 and 10.0 m versus the plotted author MOC. Our generated transients also have considerably lower amplitude. Grid agreement is not evidence of agreement with the paper. Do not train on this reference and present it as reproducing the published test. To advance the paper-level evaluation, find the original forcing or raw MOC traces (and distinguish an independent synthetic benchmark if pursued).

## Reproduce

Run from this directory with Python, NumPy, SciPy, Matplotlib and Pillow:

```sh
python moc_reference.py --out evidence
curl -fL 'https://ars.els-cdn.com/content/image/1-s2.0-S0043135424005499-gr4_lrg.jpg' -o /tmp/ye-figure4.jpg
MPLBACKEND=Agg python compare_figure4.py /tmp/ye-figure4.jpg --out evidence
```
