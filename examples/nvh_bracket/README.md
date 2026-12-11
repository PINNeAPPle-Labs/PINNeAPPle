# An NVH bracket: a family swept into a frequency-response dataset, and the surrogate trained on it

A mount's question is not "what is the stress" but "where does this amplify, and how much". This example builds that
question into a design study: a parameterised bracket, one frequency response function (FRF) per design from the
library's own finite-element mesh, and a surrogate of the family scored on the whole curve and on the three numbers an
NVH engineer reads off it.

The solver half — mass matrices, the generalised eigenproblem, harmonic response by modal superposition beside the
direct complex solve — is `pinneapple_simulation.numerical_solvers.modal_fem` (guide:
[`docs/guides/nvh.md`](../../docs/guides/nvh.md)). The family, the sweep and the metrics are
`pinneapple_simulation.numerical_solvers.nvh_bracket`.

## The family

A plate of length 100 mm, clamped at its root, with a rib standing on the root half (half the width, half the length)
— the stiffener a casting has where the bending moment is largest. Three parameters are swept:

| Parameter | Range | What it moves |
|---|---|---|
| `thickness` | 2.0 – 5.0 mm | the bending stiffness of the plate, as `E t^3 / 12` |
| `width` | 20 – 40 mm | the load carried, and so the static compliance |
| `rib_height` | 0.5 – 6.0 mm | the stiffness at the root, where the rib is |

The mesh is two structured hexahedral blocks sharing the nodes of the plate's top face inside the rib's footprint: a
conforming mesh with no hanging nodes, so the rib is part of the same `K phi = lambda M phi` as the plate. With
`rib_height = 0` the member is the plain plate, which is how the family is tied back to the closed-form cantilever.

## What is measured

One force of 1 N at the tip, in `z`, over the excitation band **100 – 1200 Hz** on 601 points, with a constant damping
ratio `zeta = 2 %` (Rayleigh coefficients `alpha = zeta omega`, `beta = zeta / omega`). Per design:

* `peak_freq_hz` — the frequency of the largest amplification, refined by a parabola through the three grid points
  around the discrete maximum in log magnitude, so the number describes the curve and not the grid;
* `peak_amp_m_per_N` — the amplification there, in metres per newton;
* `band_integral_m_per_N_hz` — the area under `|H|` across the band;
* and the curve itself as the field `frf_db`, `20 log10(|H| / (1 m/N))`, which is what an NVH engineer plots. A curve
  per design is a different output type from the field surrogates of the CFD campaigns: the output coordinate is the
  excitation frequency, not a point on a surface.

## The campaign

48 designs from a maximin space-filling plan over the three parameters (`plan_doe`). The designs whose plate is thicker
than 4.2 mm are held out entirely (extrapolation); the rest are split 25 / 5 / 5 into train, validation and test by
`region_split`. Surrogate families — GP, MLP ensemble and quadratic response surface for the three numbers, POD-GP,
POD-MLP and POD-RBF for the curve — are compared by `pinneapple_autolab.study.benchmark`: 5-fold cross-validation,
cross-conformal 90 % intervals, physics checks and a written selection rule, so every family sees the same designs and
the test designs never enter the choice. Each selected surrogate is certified: a trust decision from its physics checks
and its held-out errors, recorded in a VeriPhysics evidence ledger.

The physics a curve surrogate has to respect (`nvh_bracket.physics_checks`): the peak frequency inside the excitation
band and rising with the plate thickness; the peak amplification positive and within the band the campaign measured,
widened by 50 %; the band integral positive and falling with thickness; and the predicted curve peaking strictly
inside the band, below the largest level measured.

## Run it

```bash
python examples/nvh_bracket/run.py            # 48 designs, about 3 min on one CPU core
python examples/nvh_bracket/run.py --smoke    # 12 designs on a coarser mesh and a shorter grid (CI)
```

The campaign resumes: a second run reuses the designs already solved in `_out/`. The run writes
`experiment.json` (the manifest: every measured number with its unit and how it was measured),
`results/nvh_bracket.json` (the full board, the selection and the certification) and `results/nvh_bracket.png`.

## What it found

The curve and the peak frequency are easy for this family and the amplitude is the hard one — see the "The sweep and
the surrogate" section of [`docs/guides/nvh.md`](../../docs/guides/nvh.md) for the measured held-out errors, and
`results/nvh_bracket.json` for the numbers this checkout produced.

## Not here

* One excitation band, one damping ratio, one material (steel). The damping sensitivity of the response is in the guide;
  the band is a stated choice, not a derived one.
* The rib footprint (half the length, half the width) is fixed; only its height moves. It snaps to whole plate
  elements, which is what keeps the mesh conforming.
* No pre-stress, no thermo-mechanical modes, no non-linear response: linear, small strain, no contact.
