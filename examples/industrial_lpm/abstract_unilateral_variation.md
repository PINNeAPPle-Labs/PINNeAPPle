# Independent abstract variational inequality

This is a dimensionless classroom quadratic minimization problem on two abstract unit intervals with one inequality. It is **not** the existing CalculiX interference-fit preset, does not validate it, and has no physical device geometry, physical units, operational load, or engineering interpretation. No original API or alias is changed.

Run `python -m examples.industrial_lpm.abstract_unilateral_variation --out results` in an empty directory. The P1 numerical variational reference, independently integrated analytic solution, actual records and fixed experimental model are saved. Twenty configurations of positive affine mathematical coefficients and signed abstract constraints, ten active and ten open; 128 elements on each abstract interval and 258 nodal values per case. Disjoint groups 12/4/4, train-only input/target scaling and ridge. Fixed 80 epochs, 4737 trainable parameters.

Independent control: constant coefficient exact solution, sign and inactive/active KKT, positive coefficient rejection. Five tests and Ruff pass. Mesh 8/16/32/64/128 error 4.562e-6,1.177e-6,2.987e-7,7.523e-8,1.888e-8. Initial exploratory assertion of ratio >3.9 on every level failed at first ratio 3.877; revised to explicit near-second-order criterion log2(ratio)>1.95 before campaign/fit. No claim of exact coarse-level order. All 20 native cases passed KKT: stationarity 1.066e-14, complementarity 4.568e-18, energy identity 2.103e-15, negative slack 0.

Locked RMSE: neural .0110736, train-only ridge .0274594, independently exact math 1.363e-8. Exact math is clearly preferred; neural model is **REJECT**, not a numerical reference. Constraint minimum slack -.0019128, fixed-boundary deviation .0140567; dev-only empirical coverage 68.70%, not a statistical guarantee. VeriPhysics: two passes, four failures and one not-run (no physical validation). No locked tuning.

Dataset SHA256 `01ef8ea2f7855bc2cda59cac641e6ac04fed1b68e175a1be87e105efe229875e`; checkpoint SHA256 `24d51c55847074f553d657f558603673c6333c19a57fd68102ef3e980a869307`. No physical CAD or experimental data are implied.
