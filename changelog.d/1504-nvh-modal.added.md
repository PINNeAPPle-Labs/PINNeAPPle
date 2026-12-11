- NVH on the library's own finite-element meshes (#1504): `pinneapple_simulation.numerical_solvers.modal_fem` adds
  consistent and row-sum lumped mass matrices for the hexahedron of `solid_fem` and the triangle of
  `plane_stress_fem`, the generalised eigenproblem `K phi = lambda M phi` (dense up to a stated size, shift-invert
  `eigsh` above it) returning frequencies in Hz, mass-normalised shapes, effective modal mass per direction and
  cumulative participation, and the frequency response by modal superposition with Rayleigh damping beside the direct
  complex sweep that checks it. Each result is held to a closed form: a cantilever's first three bending modes
  (0.5 % from Blevins), a free-free body's six rigid modes at zero, a simply supported plate (0.2 % from Leissa), the
  six-fold mass sums, `phi^T M phi = 1`, the one-DOF amplification `1/(2 zeta)`, the half-power bandwidth
  `2 zeta f_1` and a free-free strip's axial mode (0.004 %). Guide: `docs/guides/nvh.md`, with the envelope and the
  damping-sensitivity table.
