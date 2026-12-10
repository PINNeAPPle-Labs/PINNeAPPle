A coupled multiphysics problem is now a versioned document, not a script:
`pinneapple_simulation.multiphysics.MultiphysicsProblem` (schema `pinneapple.multiphysics/1`) carries domains,
materials, governing equations, coupling terms, boundary and initial conditions and observables, with
`from_yaml`/`from_json`/`to_yaml`/`to_json` round-tripping byte-identically.

`check()` validates every reference by name, every unit against the dimension its role requires (reusing
`pinneapple_data.physical_units`, so `degC` and `K` are both accepted and `W/m` where `W/(m*K)` belongs is not), and
every coupling against an explicit admissibility matrix: heat conduction and a flow exchange `temperature` and
`heat_flux`, conduction passes `temperature` into elasticity, a flow passes `pressure`/`traction` into elasticity, and
a pair outside the matrix is refused with the fields it would accept. An equation may declare more unknowns than its
type solves for by default -- a `laminar_flow` that also carries `temperature` is a flow with an energy equation, which
is what conjugate heat transfer needs. Three worked documents (`conjugate_channel`, `thermal_strip`, `fsi_pipe`)
are checked in and tested.
