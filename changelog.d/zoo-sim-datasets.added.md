`pp.datasets` gains five more solver runs kept on this machine, so all seven are now shipped:
`sim_openfoam_naca0012_rans_ladder` (`~/cfd-294`, the three-mesh grid study the airfoil surrogate's verification
rests on), `sim_openfoam_ahmed_body` (`~/ahmed-294`, four decomposed processors of a snappyHexMesh run),
`sim_openfoam_cht_heat_exchanger` (`~/he-mvp-run`, the hot, cold and wall regions of a converged
`chtMultiRegionFoam` case), `sim_openfoam_channel_jet` (`~/canal-jato-work/bal`, interFoam VOF, the run whose own
`checkMesh` says the mesh is OK) and `sim_opm_spe10_model1` (`~/simr-data`, the reservoir run's own `.RSM` summary,
720 report steps × 10 vectors).

Fields are read by `pinneapple_simulation`'s `binary_reader`, which dispatches on each file's own header, so the
decomposed binary Ahmed body and the ASCII ladder go through the same reader; the ASCII `polyMesh` files it cannot
take are parsed in the same construction (a cell's centre is the mean of its face centres), and a `polyMesh` whose
`owner` and `neighbour` disagree on the cell count is reported as a partial write instead of returning quietly wrong
coordinates. A run is stored as one split named after its block dimension -- meshes, processors, regions, cases,
report steps -- flattened with `offsets`. Builder: `scripts/zoo/build_simdata.py`.
