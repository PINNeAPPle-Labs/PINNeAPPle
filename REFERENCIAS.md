# REFERENCIAS

The single registry of links used in this repository: what each one is, and where it is used.

**Rule:** a new link used in a document, a study or the code enters here, in the right section, with one line saying
what it is and where it is used. A link that did not open on checking stays, marked, and is never removed.

Legend: ★ = sent by the team · ⚠ = did not open on checking (403/404).

The file was opened on 2026-12-15; entries before that date live in each document's own references, and are moved here
as the documents are touched.

---

## Operator Language Model and the identification of PDEs (2026-12-15)

Read in full (83 pages) to decide what transfers to PINNeAPPle. Authors: Juan Diego Toscano, Qile Jiang, George Em
Karniadakis (Brown). Code and data are "upon publication" — there are no weights to reuse today.

| Link / work | What it is | Where it is used |
|---|---|---|
| https://arxiv.org/abs/2612.22806 | Toscano, Jiang & Karniadakis (2026), *Operator Language Model: a world model of PDEs with the precision of numerical solvers* — 30 families of PDEs (19 in 1-D, 6 in 2-D, 5 in 3-D) in one operator latent trained as a JEPA, with no equation label; input as text, sparse measurements or a few examples; spectral prediction plus a classical refinement that takes the error down to 10⁻¹¹ | issues #3609-#3613 |
| https://arxiv.org/pdf/2612.22806 | the PDF (14 December 2026 version) | read in full; Tables B.8 (sizes), F.14 (cost); Appendices C (text-to-PDE), D (inverse settings), H (spectral solvers) |
| arXiv:2612.22806, *A spectral representation for learning and refinement* | lifting `G` plus homogeneous basis `psi_n`: boundary conditions hold by construction, and the projection floor `||u - Pi_N u||` is computable before any model is trained | #3609 — the `floor` gate in the fieldbench |
| arXiv:2612.22806, Methods, inverse settings | space-time spectral fit with the equation residual, the measurement misfit and an initial-state prior in one loss; an exact form for equations linear in the solution; median error 1.2-1.7% in under two minutes | #3613 — inverse from plant sensors |
| arXiv:2612.22806, Appendix C | the problem reader: a deterministic pass lists every number in the statement, a small transformer assigns each number to its coefficient — coefficients are read, never regressed | #3612 — `pinneapple_intent`, numbers with spans |
| arXiv:2612.22806, Appendix D | a stochastic observation encoder trained with the energy score | #3610 — the energy score in `pinneapple_analysis/uncertainty` |
| arXiv:2612.22806, eqs. 12-19 | an operator latent invariant to the set of examples, and the jump-consistency term `L_gen` | #3611 — `pinneapple_neural/architectures/latent_predictive.py` |

What the paper does **not** carry, and why it does not replace our path: its families are academic and analytic (19 of 30
in 1-D), on periodic boxes or walls with the boundary conditions lifted exactly into the basis; there is no complex
geometry, no mesh, no roughness, no multiphase or conjugate heat transfer, and the authors state the limits of a spectral
basis for shocks and 3-D turbulence themselves.
