- **aiphysics.org: the AirfRANS pack read as an index plus one case at a time** — `pinneapple_arena.aiphysics.airfrans`
  reads the platform's AirfRANS export: `training.csv` with the two inputs (`AoA`, `Re`), the airfoil name and the
  **published `Cl`/`Cd` for every training case**, and each case's `case_meta.yml`, cross-checked against the row that
  lists it; the mesh is opened only when a case is asked for (`load_case`), since the split is 1.2 GB of VTPs at 158k
  to 201k points each. `airfoil_parameters` returns the six numbers an airfoil name encodes and names none of them:
  the second is the angle of attack on every case of the scarce split (the test checks the equality), the other five
  have no published meaning. Three facts the pack settles and the platform's pages do not say: `Cl`/`Cd` are public on
  the training split, so the headline Spearman can be computed locally; the **node count differs per case**, so nothing
  may assume one shared mesh the way Mixing Tank does; and the field scales differ per case (pressure minimum from -351
  to -64,466 across the split), so normalisation has to be per case or per feature, never one global constant.
