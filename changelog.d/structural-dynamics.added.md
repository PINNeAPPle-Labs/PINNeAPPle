Structural dynamics: the mass-spring-damper as a component, its references, and the two inverse problems

- `pinneapple_physics.mechanical` treats ``M u'' + C u' + K u = F(t)`` as a **reusable component** instead of a
  differential equation to be handed to a solver. `MassSpringDamper` carries the parameters, the regime
  (underdamped / critically damped / overdamped), the natural and damped frequencies, and the closed-form free
  response **with its exact first and second derivatives**; `ChainSystem` is the same element repeated *n* times, with
  proportional (Rayleigh) damping, real mode shapes, modal superposition as an exact reference, and localised damage
  as a stiffness reduction on one element (`Damage`, `with_damage`, `frequency_shift`); `rk4` and `newmark_beta` are the
  two independent numerical references, in general matrix form. `pp.physics` and `pp.structure` reach them from the
  top-level namespace.
- `pinneapple_veriphysics.structural_dynamics` verifies any response -- a numerical integration, a measurement or a
  learned model -- with the checks the rest of VeriPhysics already speaks (`CheckResult` / `CheckReport`): the
  equation of motion on all three channels, the energy balance, passivity, the agreement with a method that is not the
  one being checked, the damped frequency, amplitude and phase, and the Cramer-Rao bound of an identification. The
  checks that cannot run are `not run` with their reason and they lower the coverage; the report states in its own
  notes that **the energy balance is the equation-of-motion residual weighted by the velocity**, so it is not
  independent evidence and is not counted as two.
- `pinneapple_analysis.inverse_problems.structural_dynamics` identifies the parameters of the component
  (`MassSpringDamperModel`, `identify_mass_spring_damper`) and the damage in a chain (`identify_damage`). It reports
  what the data cannot see: `M`, `C` and `K` are not three parameters when only a displacement record is measured --
  the response depends on them through ``omega_n`` and ``zeta``, so the analysis reports a dead direction and unbounded
  intervals instead of three confident ones; and the natural frequencies of a symmetric chain cannot tell mirror
  damage apart, so the identification returns every candidate that fits as well, with the mode shapes breaking the tie.
- `examples/structural_dynamics/01_mass_spring_damper.py` runs the three faces and measures its own claims: the
  convergence orders of RK4 and Newmark-beta come out 4.01 and 2.00, ``K`` and ``C`` are recovered inside their
  intervals, the frequency-only damage search keeps 62 candidates and the mode shapes at three sensors keep one.

- `pinneapple_physics.mechanical.pinn` gives the same component a **learned response**: `forward_pinn` solves it with
  `pp.solve(problem, "pinn")` (the ODE as the library's `reaction_kinetics_network` problem, velocity as the second
  state and acceleration by autograd) and `inverse_pinn` identifies the mass, damping or stiffness with the trainer's
  `InversePINN` against sparse readings. Both return a `Response`, so `verify` runs on them unchanged -- and it fails
  an under-trained network instead of reporting a pass, which is what the example shows at 600 epochs.

- `pinneapple_veriphysics.evidence_graph` adds the **Evidence Graph**: each piece of evidence is pinned to the content
  hash of the entity it is about and to the hashes of its dependencies, staleness propagates along those edges when a
  hash moves, `verify(..., incremental=True)` re-runs only what is stale, `require()` is the pipeline gate that refuses
  a stale, rejected or unverified step and names what blocks it, and `Evidence.covers(inputs)` answers the validity
  domain -- treating *no declared domain* as *not covered*, because an undeclared domain is not a wide one. A kind joins
  with `@register_verifier`; the component and the chain ship as the first two.

