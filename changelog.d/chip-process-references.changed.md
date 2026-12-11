- **Behavior:** `pp_semiconductor` and `pp_chippackaging` learn a solved field instead of a formula. The dopant
  family's reference was the `erfc` solution of the constant-`D` diffusion equation, which is the assumption the
  process exists to break; it is now the two-dimensional `∂C/∂t = ∇·(D(C)∇C)` on a masked surface, solved by
  flux-form finite volumes (`pinneapple_simulation.numerical_solvers.chip_process.dopant_profile`), and the
  diffusivity follows the concentration. The packaging family's reference was Timoshenko's bimaterial strip; it is
  now a plane-strain thermo-elastic finite-element solve of the substrate, the joint and the die, free to bend
  (`layered_thermal_stress`), so the free-edge concentration comes out of the equilibrium instead of being imposed.
  Both declare `implements="solver"` and carry the assumptions in the card. Each solver is checked against the
  closed form it generalises -- `erfc` at constant `D` and refining towards it, zero stress for a free layer,
  `-EαΔT/(1-2ν)` for a clamped one -- and the peel is reported averaged over one joint thickness, because the
  pointwise value at a free edge is singular and grows with the grid (measured across `nx = 16/32/48/64`: 27.7 to
  30.7 MPa windowed against 2.8 to 7.5 MPa pointwise at the same place).
