# Curl & Hu dual-chip cold plate: PINNeAPPle replication

[Paper (2026)](https://doi.org/10.1016/j.aitf.2026.100040) · [Dryad](https://doi.org/10.5061/dryad.k0p2ngfp5) · [Authors' CC0 mirror](https://huggingface.co/datasets/UARK-NED3/ColdPlate-CFD-2000sims) · [Tracking issue](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3150).

This is a **simulation-reference methodological replication** of the central
yz-plane temperature surrogate. It is not a rerun of the 3D CFD solver,
an experimental validation, or an exact recreation of the authors' Keras training.
The existing PINNeAPPle `examples/fno_coldplate` uses a Darcy proxy with artificial
controls; this study uses the authors' conjugate heat-transfer CFD fields.

## Reproduce

Use a base PINNeAPPle environment with CPU PyTorch. From the repo root:

```bash
python benchmarks/industrial/curl_hu_coldplate/download.py /tmp/curl-hu-fields
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python \
  benchmarks/industrial/curl_hu_coldplate/run.py /tmp/curl-hu-fields --out /tmp/curl-hu-run
```

The download uses the authors' immutable mirror revision and fetches only the
500 cases used by this protocol (about 350 MB). It caches finished files and
does not execute upstream scripts, load pickles, or redistribute source data.
A prefix-only test with `--pilot-test-cases N` exercises the pipeline, but must
not be scored against the paper's 400-case result.

## Protocol and limitations

- The six inlet/heat-flux design inputs and steady temperature ground truth
  come from 3D a commercial CFD solver simulations, solving incompressible flow and energy with
  SST turbulence closure. The dataset does not provide the a commercial CFD solver case file.
  Only the 11,110-node mid-plane is modeled here. Coordinate consistency is
  checked; temperature is reported in K. No new geometry, CFD, or thermal boundary data are generated.
- Keep IDs 1–100 for development, 1601–2000 for test. Preserve the repository
  of record's preprocessing: the four POD modes and scalers are fitted on
  all 100 development cases; 80 cases fit network weights, 20 monitor training.
  This makes the internal validation less independent; test is not used for
  tuning or preprocessing. Use PINNeAPPle's POD, a PyTorch 64/64/32 MLP with
  dropout and L2, Adam, and seeds 42/43/44. Match architecture rather than
  claiming bitwise Keras reproduction.
- Compare mean field and POD-ridge baselines and the POD projection error
  floor. Report MAE, RMSE, flattened R², absolute error in mid-plane peak
  temperature, and metrics split by training min/max box. That split is a
  simple support diagnostic, not a controlled OOD experiment. Seed spread
  measures training variability only, not calibrated uncertainty.
- VeriPhysics seals split integrity, finite positive-K sanity, and the
  comparison of seed 42 to the published rounded 1.94 K RMSE (full run only).
  It does not infer local PDE compliance or heat/mass conservation from a
  single temperature plane. The released scalar/plane fields lack inputs
  for those tests. No high-stakes design acceptance is claimed. Timing is
  local CPU fit/inference, not a CFD speedup claim.
