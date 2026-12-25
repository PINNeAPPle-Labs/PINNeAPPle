# Independent grouped symbolic heat benchmark

Pure academic dimensionless square heat diffusion, related to `pipeline:heat_2d_symbolic`. The original YAML and physics-only pipeline remain unchanged (alpha=.1, initial sin(pi*x)sin(pi*y), unit square, t≤.05, zero Dirichlet edges). This distinct grouped hybrid audit uses the actual existing `pinneapple_physics.symbolic_pde.text.parse_system` and `compile_expr` for residual `d(u, t) - alpha * lap(u)`, hard Dirichlet and initial conditions, and supervised independently solved fields. This is **not** a new validation or rerun of the original physics-only pipeline's Adam/LBFGS configuration.

```sh
python run.py --out evidence --generate-only
python run.py --out evidence --fit-existing
python -m pytest test_run.py -q
```

20 independent parameter cases, alpha .05–.2 and second initial eigenmode amplitude -.25–.25, unit square geometry unchanged, initial sin(pi*x)sin(pi*y)+a*sin(2*pi*x)sin(pi*y), 0≤t≤.05. Grouped by parameter pair, train/dev/locked 12/4/4. Independent finite-difference Crank-Nicolson solve diagonalized by discrete sine transforms; 33×33 nodal grid and 41 records per case. The independent exact decaying sine-mode solution is evaluated on held-out groups. Native spatial refinement n16/32/64/128 (nt160) error .000466228→.000116767→.0000292003→.00000729587. Independent semi-discrete exact exponential mode evolution isolates time refinement nt2/4/8/16 errors .0000447995→.0000111849→.00000279531→.000000698768. Both second order. Across actual 20 native cases discrete energy-dissipation relative closure ≤9.002e-15 and local CN residual ≤1.274e-13. This is dissipative heat with zero boundaries, not conserved total temperature.

## Fixed actual training

Torch CPU2.16, seed12517, 80 epochs×8 minibatches of 256 sampled points, 1,281 trainable parameters, tanh MLP5→32→32→1. Model coordinates x,y,t,alpha,a with fixed domain transforms, hard initial/boundary ansatz, data MSE + (0.05×actual compiled symbolic residual)². Samples drawn only from train groups; development loss monitored but no checkpoint selection, no locked tuning. Baselines train-mean field and initial persistence. The exact solution is available; this benchmark probes learning and verification, not a claim a neural model is preferable to the closed form.

| Locked case | Relative L2 against exact | Train-mean / persistence L2 | Compiled symbolic residual relative | Independent discrete residual relative | Energy balance relative |
|---|---:|---:|---:|---:|---:|
|16|.002615|.12073/.05391|.03940|.03957|.000992|
|17|.006271|.13376/.11625|.03519|.03436|.001512|
|18|.010968|.06810/.11825|.05666|.05560|.002009|
|19|.011558|.22220/.08538|.07675|.07564|.007891|

Both residuals normalized by sum of derivative/diffusion term norms; symbolic residual uses autograd and the actual compiler; independent centered CN residual uses predicted gridded values. Max hard boundary/initial absolute errors 1.214e-7/2.288e-7, energy monotonic all cases, all accuracy and baseline gates pass. **VeriPhysics REJECT**: 30 passed, four failed (compiled symbolic and discrete residuals >.05 on cases18/19), one not run (physical validation). Accurate fields do not automatically satisfy PDEs; no threshold lowering or further fit on locked results.

Frozen source SHA `65ed846c698ede5de9791d747c5af3c13ed35ec2deb3973c82692f6722fcaa94`; checkpoint `eda298906e7505b3aa9f1c9920ea191875c7c5517cea705c94acf35950e0f9a2`; report `63b47b9037cd94f6f55ce39364ca7ebd0e9b852ab99cf14129b5b773055da80e`. Native arrays include actual unit-square grid, time, fields, parameters, ledger and study; model archive retains weights, curve, full locked predictions, baseline, plot and hashes. Three focused tests passed, Ruff clean. Actual coordinate mesh; no fabricated CAD. Generated code and mathematical data Apache-2.0; no physical validation.
