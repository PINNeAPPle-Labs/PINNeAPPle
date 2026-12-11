- The two things called X-TFC have different names. `xtfc` was the model-registry key and the numerical-solver
  family at once, and the one that was reproduced against published tables -- closed forms, Burgers against
  MOL-RK4, the Schiassi / De Florio / gated-Dwivedi numbers, catalog S8 `validated` -- is the **solver**
  (`pinneapple_simulation.numerical_solvers.xtfc_pde` and its siblings). The model-registry key is now
  `xtfc_pinn`; `xtfc` and `extreme_tfc` keep resolving so existing flows and the Arena's `type: "xtfc"` do not
  break, and the architecture's module docstring, the Arena catalog and the `pp.solve` architecture list say which
  is which. `PINN_ARCHITECTURES` spells it `xtfc_pinn`.
- The Arena's PIELM and X-TFC catalog entries described a closed-form solve their benchmark does not perform
  (`CLOSED_FORM` covers `elm`, `hybrid_rbf` and the ESN readouts only): both are trained by gradient descent there.
  The descriptions and the `solver` field now say so, and point at `xtfc_general.solve_xtfc(constraints="rows")`,
  which is where the published PIELM numbers are reproduced.
