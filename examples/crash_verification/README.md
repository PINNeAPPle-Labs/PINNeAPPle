# Verifying the explicit crash solver

`verify.py` checks `pinneapple_simulation.numerical_solvers.crash_fem` against answers it did not produce. The unit
tests check the pieces (kinematics, return map, stable step); these check the assembled solver on impacts with a known
answer. Runtime is about 5 min on one CPU core.

```bash
python examples/crash_verification/verify.py --out examples/crash_verification/_out
```

## The checks and what they give (after the fixes below)

| check | reference | result |
|---|---|---|
| V1 elastic bar on a still wall (ν = 0) | exact 1-D wave: force ρcvA for 2L/c, rebound at −v | plateau force within 0.02 %, rebound speed within 0.07 % (nx = 80) |
| V2 elastic-plastic bar on a still wall | independent 1-D Lagrangian bar, 4000 cells | impulse error 8.8 % → 4.6 % → 2.6 % for nx = 20 → 40 → 80 (first order); energy balance within 1 % |
| V3 mesh convergence | V1 and V2 at nx = 10 … 80 | as above |
| V4 Galilean invariance, pole off the centre line | moving body + still pole ≡ still body + moving pole | identical to 1e-13 (before the fix, the lateral force differed by 4.5 %) |
| V5 momentum | ∫F dt = Δp of a free body | exact (2e-16) |

## Defects found, and fixed

1. **Eroded elements kept integrating.** Their forces were zeroed, but their stress, plastic strain and plastic work
   kept being updated, so the energies and the stored von Mises and plastic-strain fields were wrong. In one thin-wall
   design, 290 kJ of phantom "elastic" energy appeared in a 7 kJ impact.
2. **Contact penalty not resized after erosion.** The penalty is `m_node / dt²`. A node that lost mass kept its old
   spring, so `k/m` could exceed the stability limit. In a thin, offset design, the kinetic energy reached 4e12 J;
   with the spring resized it was 26 J.
3. **The contact normal of a moving pole used the pole's initial centre** (`_outward_normal` ignored `vx·t`). This put
   up to 4× too much peak wall force on designs with a large lateral offset.
4. **The energy gate ignored the initial energy**, and "external work" was the body-side `Σ f·du` (17 % of the impact
   energy on a still wall, where the true work is zero). As a result, every impact of a moving body was flagged
   `out_of_envelope`, including the module's own docstring example. The gate now uses
   `K + I + C = E0 + ∫F·V_obstacle dt`. This holds for contact without friction and without eroded elements (see the
   limitations).
5. **`sample_design` was a diagonal, not a Latin hypercube.** Design `s` used stratum `s` for every variable, so all
   seven design variables were perfectly correlated (r = 1.000). Every sweep was a line through the 7-D box, which
   makes tabular surrogates, feature importances and held-out-design claims meaningless.
6. **`fork` is unavailable on Windows** (`pipelines.pole_impact`). The pipeline now falls back to `spawn`.

### Effect on a campaign

The comparison used 24 Latin-hypercube designs with an end time of 1 ms, run through the `origin/main` solver and the
fixed one:

| | origin/main | fixed |
|---|---|---|
| designs flagged `out_of_envelope` (dropped from the tabular set) | 9 / 24 | 0 / 24 |
| largest QoI change on the designs the old code kept | internal energy 19 %, plastic work 4.7 %, wall force 4.3 % | — |

All 9 dropped designs were eroding designs. The old campaign was therefore biased against exactly the designs where
failure starts. Because these designs erode, "not flagged" here means that the instability is gone; it does not certify
energy conservation (see the limitations).

## Known limitations (not changed)

- **The energy gate does not cover friction or erosion.** The heat dissipated by friction and the energy removed with
  eroded elements are missing from the balance. An elastic bar at (5, 5, 0) m/s against a still wall (20×2×2, ν = 0)
  ends at 100.49 % of its initial energy without friction and passes; with a coefficient of 0.3 it ends at 93.42 % and
  is flagged, although the loss includes physical dissipation. In runs with friction or erosion, neither a flag nor its
  absence says whether energy is conserved. All the checks above run without friction.
- **Friction against a moving pole uses the absolute nodal velocity**, not the velocity relative to the pole. The
  Galilean check only holds without friction: with a coefficient of 0.3 the force history differs by 6.3 % between the
  two frames on a small offset-pole case.
- **`peak_wall_force` is the raw per-step maximum**, which is the top of the penalty-contact chatter (±10 % around the
  true force). On V1 it reads 12.8 % above ρcvA at every mesh from nx = 20 to nx = 80, so the bias does not converge
  away. `peak_deceleration` is already smoothed (a moving mean standing in for SAE CFC 60); the force should probably
  get the same treatment (for example CFC 600 or 1000, as test practice does for load cells).
- **The plastic wave is the dispersive part.** The force-history L2 error against the 1-D reference drops slowly
  (29 % → 19 %). The impulse and the energy converge, but the oscillations behind a plastic front do not.
- **In the coupon's sled view** (rear face held, pole moving), `peak_deceleration` is the mean acceleration of the
  structure's free nodes, not of a vehicle.
- **Thickness acts through the flow stress and density on a fixed mesh** (see `crash_cases`). Bending stiffness is
  under-represented.
- **Energy drift** is about 2 % at 1 ms in the coupon, rising with time. A longer event will approach `ENERGY_TOL`
  (5 %).
