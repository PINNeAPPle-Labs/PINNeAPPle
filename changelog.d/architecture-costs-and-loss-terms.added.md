- **`pp.models.cost` / `costs` / `cost_summary`: what each architecture costs, measured.** The registry records
  what a model *takes*; it recorded nothing about what it *costs*. `measure()` builds the same instance the probe
  builds — same representation, same constructor kwargs, same batch — and records the parameter count, the
  inference and training memory (four copies a step holds: weights, gradients and two Adam moments), the build
  time and one forward pass. **68 of 108 measured; the other 40 are reported with the reason and no numbers**,
  because a guessed parameter count is worse than a visible hole. The forward pass runs before the count: a
  `LazyModule` has `UninitializedParameter` until it does, and counting first raises rather than reporting zero.

- **`pp.losses.initial` and `pp.losses.interface`: the two terms that were folded into `boundary`.** An initial
  condition is the same arithmetic as a boundary condition and a different statement — one surface of space-time
  against the rest of it — and folding them means a balancer cannot weight them apart. `initial(order=1)` enforces
  a prescribed initial *rate* and refuses to run without the derivative rather than silently reducing to a value
  condition. `interface` carries continuity or a conserved flux with the conductivity ratio, and refuses a flux
  condition without both normal derivatives: reducing it to a value condition imposes continuity where the
  physics has a jump.
