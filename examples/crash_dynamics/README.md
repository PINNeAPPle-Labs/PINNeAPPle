# Crash Dynamics (experimental)
Refs #3192. Run `python elastic_impact.py` and `python numerical.py` for elastic reference and convergence. The latter is a staggered-grid small-strain solver, not a plastic crash solver.
## External solver contract
Prepare LS-DYNA or other supported external solver decks for Taylor impact, axial tube crush and sphere/plate impact. Resolve material parameters and experimental references before execution. Export each trajectory as NPZ with time [T], coordinates [N,3], displacement [T,N,3], stress, plastic_strain, absorbed_energy and force (all time-first, SI). Document stress convention and mesh mapping. Run pipeline.py with JSON containing directory, command (argv array), output (relative NPZ path), reference (provenance). Run evaluate.py on aligned reference and prediction.
## Remaining implementation
Native decks/exporter, parameter sampling, PINNeAPPle architecture integration, training, 3D visualization, OOD and VeriPhysics integration remain incomplete. No results or weights are claimed. Split by entire design/trajectory, not time snapshots. Never promote a model based only on field error.
