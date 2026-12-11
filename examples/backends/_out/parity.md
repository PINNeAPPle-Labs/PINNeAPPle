**AGREES**: worst relative difference 4.471e-16 against a tolerance of 1.0e-08 (heat_equation, torch as the reference, jax under test, float64, 64 collocation points, seed-derived parameter tree)

| quantity | torch | jax | absolute | relative |
|---|---|---|---|---|
| total | 3.838933e+02 | 3.838933e+02 | 1.137e-13 | 2.961e-16 |
| prediction | 1.580334e+00 | 1.580334e+00 | 5.551e-16 | 3.513e-16 |
| term: pde | 1.610207e+01 | 1.610207e+01 | 3.553e-15 | 2.206e-16 |
| term: ic_0 | 5.472268e-01 | 5.472268e-01 | 1.110e-16 | 2.029e-16 |
| term: bc_dirichlet_1 | 1.588003e+00 | 1.588003e+00 | 4.441e-16 | 2.797e-16 |
| term: bc_dirichlet_2 | 1.408495e-01 | 1.408495e-01 | 0.000e+00 | 0.000e+00 |
| term: bc_dirichlet_3 | 1.317841e+00 | 1.317841e+00 | 4.441e-16 | 3.370e-16 |
| term: bc_dirichlet_4 | 8.399130e-02 | 8.399130e-02 | 2.776e-17 | 3.305e-16 |
| grad: embed_b | 1.738148e+02 | 1.738148e+02 | 4.974e-14 | 2.862e-16 |
| grad: layer0_w | 9.535013e+01 | 9.535013e+01 | 4.263e-14 | 4.471e-16 |
| grad: layer0_b | 1.025169e+02 | 1.025169e+02 | 4.263e-14 | 4.159e-16 |
| grad: layer1_w | 8.083052e+01 | 8.083052e+01 | 2.842e-14 | 3.516e-16 |
| grad: layer1_b | 8.307994e+01 | 8.307994e+01 | 2.132e-14 | 2.566e-16 |
| grad: layer2_w | 1.287383e+02 | 1.287383e+02 | 2.842e-14 | 2.208e-16 |
| grad: layer2_b | 9.087400e+01 | 9.087400e+01 | 2.842e-14 | 3.128e-16 |
| grad: layer3_w | 3.170838e+02 | 3.170838e+02 | 5.684e-14 | 1.793e-16 |
| grad: layer3_b | 2.974446e+02 | 2.974446e+02 | 0.000e+00 | 0.000e+00 |
