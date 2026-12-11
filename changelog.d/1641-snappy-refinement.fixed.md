- **Behavior:** the snappyHexMesh dictionary can now refuse itself. `pinneapple_simulation.meshing` gained the two
  criteria that were being decided by hand: `RequisitoRefino` states the requirement ("at least N cells across a
  feature of size d") and returns the level and the `Refino` box that deliver it — a 4 mm gap with a 2 mm background
  cell goes from 2 cells to 8 (level 2, 0.5 mm), above the 6-cell minimum — and `Bocal` + `validar_bocais` refuse a
  background cell that cannot resolve a circular inlet/outlet cap, measured as `2·raio·2^nivel/Δx ≥ 6` cells across
  the diameter. Declaring `bocais` on a `SnappyConfig` (with `delta_x_fundo`) makes `dict_texto()` raise `ValueError`
  naming the port radius and the background cell before any `blockMesh` runs, instead of letting the patch disappear
  from `constant/polyMesh/boundary` and be noticed later by the reader.
