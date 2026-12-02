- **The 3-D geometry example writes its errors, and the lab imports them with the verdict they earned** (#432).
  `examples/benchmark_suite/17_3d_geometry_pinn.py` now seeds the run, times both solves and writes
  `_out/3d_pinn/3d_pinn_summary.json`: the two manufactured solutions, the training budget, and the errors against
  them with limits written into the script before the run (10 % on the cube, 1 % on the sphere). `repo_results` gains
  `pinn_3d_geometry`, which imports those as reference checks. The study does not pass: the cube is 12.5 % off over the
  three cross-sections and 62 % on the worst one, so the lab run ends in `failed_validation` — the sphere, whose
  boundary values are exact by construction, reaches 6e-7. The 62 % is a small signal and not a worse solution: the
  manufactured field peaks at 0.032, 0.107 and 0.329 on the three slices while the network's absolute error stays
  around 1e-2, so the relative error follows the amplitude. The script also draws the loss histories it checks, a
  figure that existed in `_out/` without anything that produced it.
