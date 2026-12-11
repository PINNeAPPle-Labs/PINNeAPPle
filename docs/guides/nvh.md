# NVH: the modes of a structural component, and its frequency response

A vibration question — does this bracket's first mode sit below the excitation, does the mount amplify at the motor
order — had no path in this library: every structural solver was static (`solid_fem`, `plane_stress_fem`,
`elasticity3d_fdm`) or transient (`crash_fem`). `pinneapple_simulation.numerical_solvers.modal_fem` answers it on the
meshes the library already builds, and every number it produces is held to a closed form.

```python
from pinneapple_simulation.numerical_solvers.modal_fem import (
    box_mesh, solve_modes, harmonic_response, cantilever_frequencies)

mesh = box_mesh(1.0, 0.010, 0.050, 40, 2, 4)                    # 1 m steel strip: 10 mm thick, 50 mm wide
modes = solve_modes(mesh, E=210e9, nu=0.3, rho=7850.0, fixed=mesh.face_nodes("x-"), n_modes=6)
modes.frequencies_hz                                            # [8.40, 41.84, 52.60, 147.30, ...] Hz
cantilever_frequencies(210e9, 7850.0, 1.0, 0.050, 0.010, 3)     # [8.36, 52.36, 146.61] Hz, Euler-Bernoulli
modes.participation["y"]                                        # cumulative share of the mass moving in y

tip = int(mesh.nodes[:, 0].argmax())
response = harmonic_response(modes, [(tip, 1, 1.0)], freqs_hz=[8.0, 8.4, 9.0],
                            damping=(0.02, modes.frequencies_hz[0], 0.02, 5 * modes.frequencies_hz[0]))
response["magnitude"], response["phase_deg"]                    # FRF at the driven node
```

## What is computed

| Function | Gives |
|---|---|
| `assemble_mass(mesh, rho, lumped=)` | the mass matrix of a hex mesh, consistent (2x2x2 Gauss, exact for the trilinear element) or row-sum lumped |
| `assemble_mass_plane(V, F, thickness, rho, lumped=)` | the same for a plane-stress triangle mesh (`rho t A / 12` pattern, or `rho t A / 3` lumped) |
| `solve_modes(mesh, E=, nu=, rho=, fixed=, n_modes=)` | `ModalResult`: frequencies in Hz, mass-normalised shapes, effective modal mass per direction, cumulative participation |
| `solve_modes_plane(V, F, E=, nu=, rho=, thickness=, fixed={"x": nodes})` | the in-plane modes of a plane-stress mesh |
| `harmonic_response(modes, driven, freqs_hz, damping=)` | the FRF by modal superposition with Rayleigh damping `(zeta_a, f_a, zeta_b, f_b)` |
| `direct_harmonic(mesh, ..., driven, freqs_hz)` | the same response solved directly, `(K + i omega C - omega^2 M) u = F`, as the independent check |
| `rigid_body_residual`, `plane_stress_rigid_body_residual` | `max abs(K r) / max abs(K)` for a rigid translation and a rigid rotation: the check that the assembled stiffness costs no energy |
| `nvh_bracket.BracketDesign`, `plate_with_rib_mesh` | the bracket family: a clamped plate with a rib on its root half, as one conforming hex mesh |
| `nvh_bracket.bracket_case(design)` | one design: modes by `solve_modes`, the FRF by `harmonic_response`, the three numbers by `frf_metrics` |
| `nvh_bracket.simulator` / `space` / `physics_checks` / `certify` | the same solve as a `pinneapple_autolab.study` simulator, its design space, and the checks a surrogate of it is held to |

The dense eigensolve is used up to `dense_max` free DOFs (robust when a free-free stiffness is singular); above it
the solver is shift-invert `eigsh` around a stated shift.

## Validation: the numbers, and what they were measured against

Measured on this repository's code; each row is a test in `tests/test_modal_fem.py`.

| Case | Computed | Reference | Discrepancy |
|---|---|---|---|
| Cantilever, first three bending modes (40 elements) | 8.40 / 52.60 / 147.30 Hz | Euler-Bernoulli, `(beta_n L)^2 / (2 pi L^2) sqrt(EI / (rho A))`, Blevins table 8-1 | 0.5 / 0.46 / 0.47 % |
| Cantilever under refinement (10 → 20 → 40 elements) | error 1.16 → 0.74 → 0.50 % | the same closed form | converges monotonically |
| Free-free strip | six modes at 0 Hz (5.7e-5 of the first elastic frequency at most), then 52.71 Hz | six rigid modes, then the spectrum | the mass-matrix check |
| Simply supported square plate, `w = 0` on four edges | 49.27 Hz | Leissa, `f_11 = (pi / 2) sqrt(D / (rho h)) (1/a^2 + 1/b^2)` | 0.2 % |
| Mass matrices (hex and triangle, consistent and lumped) | total mass to 1e-12 | `rho V`, `rho t A` | exact |
| Rigid translation and rotation | 6e-17 on the hex mesh, 5e-17 on the triangle mesh | no elastic energy | machine precision |
| Mass normalisation | `phi^T M phi = 1` to 1e-10 | the definition | exact |
| Modal superposition vs direct complex solve | max relative difference 6.2e-5 over a sweep across the first mode | the direct solve, which never forms the modes | within 1e-3 |
| One-DOF amplification | peak / static = 24.9975 | `1 / (2 zeta)` = 25.0 | 1e-4 |
| Half-power bandwidth | 1.350 Hz | `2 zeta f_1` = 1.350 Hz | 0.03 % |
| Free-free plane strip, axial mode | 2586.0 Hz | `(1 / 2L) sqrt(E / rho)` = 2586.1 Hz | 0.004 % |

The half-power bandwidth is the check that damping is wired the right way round, and it needs a sweep wide enough to
straddle the whole bandwidth: a +/-1.5 % window around `f_1` on a `zeta = 2 %` case reports 1.01 Hz instead of
1.35 Hz, which is a property of the window, not of the model.

## Damping is a model, not a material property

Rayleigh damping `C = alpha M + beta K` sets `zeta(omega) = alpha / (2 omega) + beta omega / 2`. Two `(zeta, f)`
pairs determine the line; stating the same `zeta` at both frequencies is the standard "one ratio everywhere" case
(`alpha = zeta omega`, `beta = zeta / omega`). A steel bracket at 2 % is an assumption about the joint, not a
measured constant, so the response is reported with its sensitivity to it — the widened-response table below is part
of the result, not an appendix:

| `zeta` | peak (m/N) | half-power bandwidth | `2 zeta f_1` |
|---|---|---|---|
| 0.01 | 2.274e-3 | 0.674 Hz | 0.675 Hz |
| 0.02 | 1.138e-3 | 1.350 Hz | 1.350 Hz |
| 0.04 | 5.692e-4 | 2.704 Hz | 2.699 Hz |
| 0.08 | 2.855e-4 | 5.439 Hz | 5.399 Hz |

The peak halves and the bandwidth doubles as `zeta` doubles: a design decision that survives one row survives the
next, and one that does not is not a decision about the structure.

## The sweep, and the surrogate trained on it

One bracket answers "where does this one amplify". A design decision needs the same question asked of a *family*, and
then a model of the family cheap enough to answer it in a loop. `pinneapple_simulation.numerical_solvers.nvh_bracket`
is that family and `examples/nvh_bracket/` runs the study.

**The family.** A plate 100 mm long, clamped at its root, with a rib standing on the root half — half the width, half
the length, the stiffener a casting has where the bending moment is largest. Three parameters move the response: the
plate `thickness` (2.0-5.0 mm), the plate `width` (20-40 mm) and the `rib_height` (0.5-6.0 mm). The mesh is two
structured hexahedral blocks that share the nodes of the plate's top face inside the rib's footprint, so the rib is
part of the same `K phi = lambda M phi` as the plate — a conforming mesh, nothing to tie. With `rib_height = 0` the
member is the plain plate, which is how the family is tied back to the closed form.

**The three numbers**, on the excitation band 100-1200 Hz (every design of the family puts its first bending mode
inside it; measured range 260-898 Hz) with a constant 2 % damping ratio:

| Output | What it is |
|---|---|
| `peak_freq_hz` | the frequency of the largest amplification, refined by a parabola through the three grid points around the discrete maximum in log magnitude |
| `peak_amp_m_per_N` | the amplification there, m/N |
| `band_integral_m_per_N_hz` | the trapezoidal area under `|H|` across the band |

The surrogate is asked for the curve as well as the numbers: the field `frf_db`, `20 log10(|H| / (1 m/N))` on the
601-point grid. A curve per design is a second kind of output for this library's surrogates — the coordinate is the
excitation frequency, not a point on a surface.

The pieces under it are held to independent values:

| Check | Measured | Reference |
|---|---|---|
| `frf_metrics` on a single-degree-of-freedom curve, `zeta = 2 %`, `f_n = 250 Hz`, 1.8 Hz grid | peak frequency to 6e-5, amplitude to 5e-4 (the largest *sample* is 1.7e-3 and 3.7e-3 off) | `wn sqrt(1 - 2 zeta^2)` and `1 / (2 zeta wn^2 sqrt(1 - zeta^2))` |
| Plain-plate member, 3 x 3 mm section, 20 elements | 251.94 Hz, 0.51 % above the closed form | Blevins table 8-1 |
| Plain-plate member of the family, 30 mm wide | 255.99 Hz, 2.1 % above the same closed form | Blevins — and the gap does not close under refinement (2.3 % at 12 elements, 2.0 % at 20, 1.95 % at 24), because a 30 mm wide, 3 mm thick strip is a plate and not a beam |
| Ribbed design, mesh at 16x4x2 + 8x2x2 versus 20x6x3 + 10x3x3 elements | 523.30 versus 517.76 Hz, 1.1 % | mesh refinement |
| Modal sum with 8 modes versus the direct complex solve | 3e-6 at the first mode, 3e-3 at the band edges, 2.1 % at 1150 Hz (145x below the peak) | `direct_harmonic`, which never forms the modes |

**The campaign.** 48 maximin space-filling designs, 0.75-0.93 s each on one core (mesh, shift-invert modes,
601-point FRF), so 36-45 s for the sweep; most of the example's three minutes is the POD-MLP cross-validation.
The designs with a plate thicker than 4.2 mm are held out entirely (extrapolation, 13 designs);
the rest split 25 / 5 / 5 into train, validation and test. Six families at equal data through
`pinneapple_autolab.study.benchmark`: GP, MLP ensemble and quadratic response surface for the three numbers, POD-GP,
POD-MLP and POD-RBF for the curve, with 5-fold cross-validation, cross-conformal 90 % intervals, the physics checks
below and a written selection rule. Measured on the held-out designs:

| Output | Chosen family | Test relative error | Test R^2 | Extrapolation relative error | Extrapolation R^2 |
|---|---|---|---|---|---|
| `peak_freq_hz` | GP (Matern 5/2, ARD) | 1.40 % (2.4 Hz rms) | 0.9992 | 0.46 % (0.8 Hz rms) | 1.0000 |
| `peak_amp_m_per_N` | GP | 6.5 % | 0.9872 | 2.7 % | 0.9557 |
| `band_integral_m_per_N_hz` | GP | 6.4 % | 0.9900 | 2.1 % | 0.9828 |
| `frf_db` (the curve) | POD-GP | 1.88 % relative L2, 2.01 dB rms | — | 2.77 % relative L2, 3.19 dB rms | — |

The relative errors are relative to the standard deviation of the training targets, which is what the house protocol
uses; the rms values in Hz and dB are absolute and comparable across splits.

Three things the table says, none of them tuned away:

* **The peak frequency is nearly free** (1.4 % test, under 1 % outside the fitted region): it is a smooth function of
  the three parameters once the plate is called a plate.
* **The amplitude is the hard number** (6.5 %), and the quadratic response surface is the family that fails at it —
  `extrapolation_r2 = -10` on the held-out thicker plates, i.e. worse than predicting the mean. A 19-fold range of
  amplification over the family is not a quadratic. The GP holds because it carries a length scale per parameter.
* **Extrapolating to the thicker plates is no worse than interpolating**, which is the useful surprise: the family's
  response is monotone in thickness there, so holding a whole region out cost nothing. It would not be true of a
  family that changed mode order inside the held-out region, and that is what the extrapolation split is for.

**The curve and the number disagree about where the resonance is**, and that is the most useful thing the example
found. Read the peak off the predicted curve and it lands 3.5 % of the true frequency away on the test designs (6.3 %
on the extrapolation ones, 15 % at worst); ask the `peak_freq_hz` surrogate the same question and it is within 0.1 %.
The curve is still right to 1.9 % relative L2 because the error is concentrated in a few Hz at the top of the peak —
exactly where |H| is large, so it shows in dB. A tool that answers "does the mount amplify at the motor order" has to
use the scalar surrogate for the frequency and the curve for the shape away from it; the one does not substitute for
the other.

Every chosen surrogate is certified (`nvh_bracket.certify`): its physics checks (peak inside the band, peak frequency
rising with thickness, the amplification positive and inside the measured band widened by 50 %, the predicted curve
peaking strictly inside the band) are critical; `R^2 >= 0.9` on the test designs is critical; the same on the
extrapolation designs is advisory; and the coverage of the cross-conformal 90 % interval has to clear the binomial
2-sigma floor. The four surrogates come out APPROVED on this dataset, and the checks are recorded in a VeriPhysics
evidence ledger so the claim carries the run it came from.

## Envelope

- **Linear, small strain, no contact.** This is not the crash model and is not a substitute for it. A mode extracted
  from a structure that yields at the amplitude of interest describes the linearised behaviour at that state, not the
  response.
- **First-order elements.** The hexahedron is C3D8 (with the incompatible-mode stiffness of `solid_fem` by default,
  because plain C3D8 elements lock in bending). The bending frequencies converge from above and slowly: quote the
  mesh they were computed on, and refine until the change is below what the decision needs.
- **The mass is not condensed with the incompatible modes.** `solid_fem` condenses the bubble from the stiffness; the
  mass matrix here is built on the 24 physical DOFs. That is the usual practice, and it is why the cantilever's
  agreement is 0.5 % rather than exact.
- **Supported on nodes or DOFs.** `fixed` holds the three translations of the nodes given; `fixed_dofs` holds
  individual DOF indices, which is what a simply supported plate needs (`w = 0` on the edges, in-plane free).

## Not done here

- One band, one damping ratio, one material (steel) in the sweep. The band is a stated choice (the motor-order band a
  mount is asked about) and the damping ratio is an assumption about the joint, not a measured constant.
- The rib's footprint — half the plate's length, half its width — is fixed; only its height moves. It snaps to whole
  plate elements, which is what keeps the two blocks conforming.
- The curve surrogate is trained on `20 log10 |H|`, not on `|H|`: a magnitude spanning four decades is a scale a POD
  basis handles badly, and the dB curve is the one an NVH engineer reads. The peak-amplitude target is *not*
  log-scaled, and it is the least accurate of the four (6.5 % on the test designs); a log-scaled target is the obvious
  next improvement and it is not what is measured above.
- The arena's budgeted curve family (DeepONet, branch = design, trunk = coordinate) is left out of this campaign: the
  cheaper POD families already reach 1.9 % relative L2 here, and the budgeted comparison is the field campaigns' job.
- Thermo-mechanical and pre-stressed modes (a mode extracted under a static preload) are not implemented.
