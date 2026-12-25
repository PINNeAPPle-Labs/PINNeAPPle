# Independent conservative reduced conjugate-channel reference

The original `multiphysics:conjugate_channel` is already a reduced 1D two-way thermal coupling, not CFD: prescribed bulk thermal capacity rate and film transfer plus axial wall conduction. Its API remains unchanged. The new independent staggered axial FV reference uses wall cell-center unknowns, fluid temperature at cell faces, fluxes at wall faces, insulated ends, exact integrated variable positive heater, and equal/opposite interface exchange. No momentum solution, actual channel cross-section, 3D CAD or OpenFOAM equivalence. Ordinary prescribed low-temperature thermal examples only.

Run `python benchmarks/industrial/conjugate_channel_fv/run.py --out results` in an empty directory. Actual original default workflow re-executed: all six checks pass, contraction .309, one-way maximum QoI difference .058, Aitken 11 iterations vs plain 18, interface residual 2.8e-11, monolithic residual 7.9e-11; interface imbalance 3e-13, energy 1.7e-10, closed-form field relative error 1.199e-5. No original algorithm change.

Independent BVP solves the continuous excess-temperature/axial-wall-flux equations with tight tolerance. Uniform-control mesh 16→256 wall RMSE .0063700→.000025113 K, fluid .0016313→.0000066075 K; near second order. Actual twenty 64-cell physical-parameter groups with variable positive heater, wall residual ≤9.226e-14, fluid ≤5.814e-15, global ≤9.682e-14; locked independent BVP vs FV wall .00012348 K, fluid .00006351 K. This is numerical consistency, no measured physical validation.

Actual 80 epoch research MLP, 4802 parameters, disjoint 12/4/4 groups, train-only scaling/ridge. Locked RMSE wall/fluid [2.07597,.622318] K vs ridge [1.56115,1.36550]. **REJECT**: wall loses to ridge, model energy discrepancy 20.481% exceeds 1%, negative excess temperatures. Empirical dev-only interval coverage 100%, no calibrated guarantee from four dev groups. VeriPhysics 2 pass/3 fail/1 not-run. No locked tuning. Three tests/Ruff pass.

Dataset SHA256 `92cd108205d422de0043356eaed6b31e12b3bf6bb74a0e778e4e9a316e3e9b04`; checkpoint `783a7c7e32c55f7a078bfc93c24ff0e6bdcf550011bc9cecd69ab1524490352d`.
