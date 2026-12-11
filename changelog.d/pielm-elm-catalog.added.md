- PIELM and the ELM had no entry in the method catalog: they existed in the library since the architecture registry
  and were absent from `pinneapple_catalog/methods.py`, so the honest reading of them was "no row" and not
  "available". They are now `T25` (PIELM, with the closed-form rows-mode solve in
  `xtfc_general.solve_xtfc(constraints="rows")` as its validated path) and `T26` (the extreme learning machine's
  random layer with a ridge readout), each with its references and its status from the test scan -- T25 `validated`,
  T26 `tested`. `T24` (FokasNets), which was in the catalog and missing from the snapshot, costs table and cost doc,
  is filled in as well; the three cost rows name why no single size axis describes them.
