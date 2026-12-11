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

- The NVH surrogate (a bracket family swept into an FRF dataset, scored on peak frequency, peak amplitude and the
  integral of the band) is a separate step with its own dataset; it is not part of this module.
- Thermo-mechanical and pre-stressed modes (a mode extracted under a static preload) are not implemented.
