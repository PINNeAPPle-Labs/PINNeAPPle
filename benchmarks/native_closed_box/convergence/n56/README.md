# Novel n56 spatial refinement — closed water cavity

Exact source input lock, existing solver, runner, observation markers and comparison unchanged. Current upstream `b0ec0a401955824f86c70a0f0ae68a35db3b9376`; staged baseline `aa270755dae798f52c733d01bb3898bcc659a57e`; separate n48 addendum head `1aeae33141ff7ff832478a546891c975dd9216a3`. Prospective gates frozen before fresh n16 and subsequent refinements.

## Provenance
- Fresh n56 start UTC 2026-12-26 12:50:19; actual 1520.277775328 s, exit 0. One CPU affinity, one BLAS/OMP thread, 2400 s timeout + 5 s grace, no new dependency or source change. 56×56×112 = 351232 cells, 5598 steps, dt 0.0021436227224008574, saved stride 933. 2,809,856 history guard < 3 million, 351232 cells < 500000. Native output includes seven velocity/pressure correction snapshots plus final face velocities, coordinates and times.
- Prior staged raw archive SHA256 `03a9246afd0aa633da5c0ba5fe9db69c79fd9f75111f1be52669f5b65014ee86`; previous n48 fresh archive SHA256 `35d24b346135b3fcc545c2381cf3baf04b67d71a16bb0c6dcc84391dd5d5ce3c`. Restore exact earlier NPZ and diagnostics to the same output directory for replay. n32 half-step remains published reference only.
- Use unchanged `run_native.py 56` and `compare.py`; comparator generates six meshes' marker estimates but lists only previously defined pairs. New read-only `check_refinement.py` extends pair scoring using the same formula and verifies all four earlier pair results exactly before scoring n48→n56. No extrapolation at walls. Two tiny synthetic tests pass; Ruff check/format and all earlier 223 published numeric metrics pass (maximum absolute mismatch 3.33e-16).

## Result
- n56 relative marker L2 **9.763625465%**, RMSE **0.380332354 mm/s**, compared with n48 9.765555643% and 0.380407542 mm/s. This tiny aggregate change does not establish convergence. Per-plane and per-time differences retained.
- n48→n56 **2.423864385% profile change**, **3.075155559% common-volume change**, above frozen 1% and 2% targets. Previous n40→n48 3.568685586% and 4.570208191%, also above gates. Two consecutive pairs required; finest-grid same-mesh half-step is missing. No mesh independence or physical qualification.
- All-step solver max divergence 1.398881e-14, max CFL 0.211690099, zero normal wall velocity. Independent final face divergence 9.742207e-15, zero normal/net flux and zero face-to-cell difference. Baseline reproduction PASS, spatial REVIEW.
- Illustrative overlap 67/72 as at n48 (not independent trials/confidence intervals). Fixed-support direction cosine 0.68717 profile, 0.03449 volume for the final triple; under 0.9 alignment criterion, positive scalar effective order is not reported. No asymptotic or GCI claim.

## Reproduce evidence checking
From a checkout with `study_protocol.json`, `check_baseline.py`, exact native runner, comparator and observations, place all six compressed arrays and diagnostics in an isolated `outputs` directory. Run unchanged comparator there, then `python check_refinement.py --benchmark /path/to/benchmarks/native_closed_box --outputs /path/to/outputs --report /path/to/report.json`. Run `python test_check_refinement.py` for scoring controls. Prior archives are required for n16–48; no duplicate raw fields are included here. No n64 or later run attempted.

The Git copy of the prediction CSV is normalized to LF; parsed values match its retained CRLF original. Raw output archive SHA-256: `04a2c6cb3c40b88fd80fba9b2d99ec42de303673872e38fcf236eb09e22f030b`. The artifact is retained separately for review; no public archive registration is claimed.
