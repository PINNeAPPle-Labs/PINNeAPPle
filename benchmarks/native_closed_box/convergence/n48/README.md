# Fresh n48 reproduction (closed water cavity)

This is an addendum to stage `aa270755dae798f52c733d01bb3898bcc659a57e`, exact upstream `b0ec0a401955824f86c70a0f0ae68a35db3b9376`. No source modification, no fitting, no changed acceptance gates. All four earlier fields were rescored; n48 is newly computed. Earlier retained raw evidence digest: `03a9246afd0aa633da5c0ba5fe9db69c79fd9f75111f1be52669f5b65014ee86`.

The command used one CPU and one BLAS thread with unchanged `run_native.py 48`, 1200 s timeout and 5 s grace. Fresh n48 completed 4800 steps, 221184 cells, 839.6566 s. Existing comparison after loading all five meshes reproduced 223 numeric published values (maximum absolute difference 3.33e-16). The independent checker confirmed seven fields at t=0,2,4,6,8,10,12 and final conservative face flux.

Relative marker L2 = 9.7655556%; RMSE = 0.38040754 mm/s. n40→n48 profile change = 3.5686856%, common-volume change = 4.5702082%; neither meets 1%/2% criteria. Final max divergence 8.70e-15, zero net/wall flux, zero face-to-cell discrepancy. Solver all-step max divergence 1.176e-14, CFL 0.20833568. Illustrative overlap 67/72 markers, not a statistical validation. Baseline PASS, spatial REVIEW; no finest-grid half-step evidence and no convergence or qualification claim.

Use exact staged evidence archive for n16–n40 NPZ arrays; place alongside n48 NPZ and diagnostics, score with unchanged `compare.py`. Protocol, report, measured-predicted CSV, generated plots, and logs are retained here. n32 half-step remains published reference only.

The Git copy of the prediction CSV is normalized to LF; parsed values match its retained CRLF original. Raw output archive SHA-256: `35d24b346135b3fcc545c2381cf3baf04b67d71a16bb0c6dcc84391dd5d5ce3c`. The artifact is retained separately for review; this commit does not register a public archive.
