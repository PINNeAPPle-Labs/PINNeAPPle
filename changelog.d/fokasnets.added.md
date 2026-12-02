- `pinneapple_physics.fokasnets`: the FokasNets framework of Georgiou, Shukla, Fokas & Karniadakis
  (arXiv:2611.33549) for the elliptic square -- the trace basis, the Coons lift and gate, the finite Global Relation
  `r(z) = K z - b + Q(R(u) - F)`, its completion (rules (R) and (LS) of eq. 42), the paper's manufactured cases and
  the three models of Sec. 6.1 (PINN, lifted PINN, Fokas-PINN) trained with Adam + SSBroyden, with the paper's five
  errors. `examples/reproductions/fokasnets_georgiou2026` reproduces the paper's elliptic square example against
  frozen targets.
