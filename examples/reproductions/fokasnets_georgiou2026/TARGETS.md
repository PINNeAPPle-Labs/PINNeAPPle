# FokasNets (Georgiou, Shukla, Fokas & Karniadakis, 2026): frozen targets

Written and committed **before any run**. Every number below is quoted from the paper with its table and row. Our
protocol, the deviations we take and the scoring rule are fixed here.

## Source and access

- K. C. Georgiou, K. Shukla, A. S. Fokas, G. E. Karniadakis, "FokasNets: Completing missing boundary data in
  Physics-Informed Neural Networks and Operators via the Global Relation", arXiv:2611.33549 (2026), 47 pages.
  Downloaded from `https://arxiv.org/pdf/2611.33549` on 2026-11-30.
- No code is linked from the paper. Everything here is reimplemented from the text (definitions, assembly of
  Sec. 5.1 / App. B.2, training of Sec. 6.1); no code was copied.

## The example being reproduced

`-Delta u + u^3 = F` on the unit square `(0, 1)^2`, mixed partition `M_sq` of eq. (96): Dirichlet data
`u = g_D` on `x in {0, 1}`, Neumann data `d_n u = w_N` on `y in {0, 1}`, with the manufactured solution `S` of
eq. (102) in the scaled coordinates `(2x - 1, 2y - 1)` (Table 6, row "cubic", third block, `M_sq`).

Target row of Table 1 (page 29), row `-Delta u + u^3 = F`, `M_sq`, `u* = S`:

| method (paper's name) | `E_test` | interior | Dirichlet data | Neumann data | completed trace |
|---|---|---|---|---|---|
| PINN | 1.6e-8 | 1.1e-8 | 4.2e-8 | 2.6e-8 | 2.3e-8 |
| lifted PINN | 2.8e-9 | 2.5e-9 | 3.1e-16 | 1.1e-7 | 7.9e-9 |
| Fokas-PINN | 2.4e-10 | 2.5e-10 | 3.1e-16 | 3.3e-9 | 2.8e-12 |

The tables report medians over 5 seeds.

Construction targets, Table 10 (page 42), row `square`:

| quantity | paper |
|---|---|
| finite Global Relation size `n x m` | 128 x 64 |
| completion rule, solver | (LS), Gauss-Newton |
| trace error recovered from exact data (the accuracy floor of the construction) | 3.1e-12 |
| condition number of the Jacobian at the exact solution | 6.0e3 |

## Protocol (the paper's, Sec. 6.1 and Table 7, elliptic on the square)

- Network: 2 hidden layers of 32, `tanh`, Xavier-normal weights and zero biases, double precision.
- Collocation: the 32 x 32 Gauss grid in the interior and the 32 Gauss nodes of each boundary side.
- Optimizer: Adam at `1e-3` for 1000 iterations, then self-scaled Broyden with a strong-Wolfe line search.
- Three methods trained under the same network, collocation, optimizer and budget.

## Deviations, fixed before the run

1. **Seeds.** The paper reports medians over 5 seeds; the committed run uses 2 (0, 1) so the example finishes on a
   laptop CPU. The budget itself is the paper's, 1000 Adam + 10 000 quasi-Newton iterations per model
   (`--seeds 0 1 2 3 4` gives the full protocol). All three methods always share the same budget, which is the
   comparison the paper makes.
2. **Validation checkpointing.** The paper reports the checkpoint with the smallest validation loss (evaluated every
   50 iterations on held-out points). We report the final iterate, so no test information can leak into the choice
   of the model. This can only penalise our numbers relative to the paper's.
3. **Loss weights.** The paper does not state them; we use 1 for every term (the residual sum over the Gauss rule
   with unit weights and the Neumann term over the 32 nodes per side).
4. **Test points.** Interior `E_interior`, `E_missed`, `E_dirichlet`, `E_neumann` are evaluated on a 40 x 40 Gauss
   grid (1600 interior points) and a 200-point Gauss rule per side, disjoint from the collocation nodes; `E_test`
   is eq. (98) with interior and boundary halves each weighted to total one. The paper's 9264/512 test sets are
   not reproducible from the text (the point generator is not given).
5. **Global Relation accuracy floor.** We reproduce the Table 10 row with the exact solution inserted in the
   moments, which the paper reports as 3.1e-12 with condition number 6.0e3. Our measured floor must be of the same
   order (below 1e-10) for the Fokas-PINN runs to mean anything; the condition number is reported as measured.

## Scoring rule

Same as the rest of `examples/reproductions` (`pinneapple_analysis.reproduction.status`): "reproduced" when our
median is within a factor 2 of the paper's value on that quantity, or the same order of magnitude when the paper's
value is below `1e-6`; "partially reproduced" when the qualitative ordering the paper claims holds (Fokas-PINN
best on the completed trace and on `E_test`, Dirichlet data exact for the two lifted models) but a number is
outside that band; "not reproduced" otherwise. A run at a reduced budget is labelled reduced-scale and never
upgraded.
