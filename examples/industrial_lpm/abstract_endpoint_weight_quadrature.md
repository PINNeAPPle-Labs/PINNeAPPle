# Abstract endpoint-weighted polynomial integration

A purely mathematical and independent classroom numerical quadrature. It does not implement, modify or validate the original CalculiX cylinder-contact preset. No physical variables, geometry, device design or operating interpretation.

Run `python -m examples.industrial_lpm.abstract_endpoint_weight_quadrature --out results`. Twenty seeded polynomial groups, five quadrature levels (4–64) and three independent numerical methods, 300 actual integral evaluations. Closed-form beta-integral moments are independent. Constant, quadratic, quartic and odd symmetry controls. The weighted quadrature is exact for all tested degree-eight polynomials at order ≥8 within floating-point tolerance.

Actual mean direct quadrature error 0.0243181→6.53710e-6; mapped 0.0514361→5.05151e-15; weighted maximum error at order ≥8 2.665e-15. Three tests and Ruff pass. Four VeriPhysics mathematical gates pass, physical validation not run, **REVIEW**. No learned approximation is meaningful for this exact known functional; no model or experimental/civil hardware claim. Deterministically repeated dataset SHA256 `f215bc0ac138f251527a0bf66a32b19302d6f0d20b5e33f944f629f266b84612`.
