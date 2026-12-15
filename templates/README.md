# Templates

Start a new workflow from these numbered Python examples. For a first run, use the [walkthrough](../docs/program/walkthrough/README.md) before exploring more advanced templates.

From the repository root, install with `pip install -e .`, then run:

```bash
python templates/01_basic_pinn.py
```

Optional frameworks, external solvers and some training runs have additional requirements; read each script before running it.

## Choose a template

- [`01_basic_pinn.py`](01_basic_pinn.py) — 01_basic_pinn.py — Standard PINN for the 2D Poisson equation.
- [`02_symbolic_pde.py`](02_symbolic_pde.py) — 02_symbolic_pde.py — Symbolic PDE compilation workflow.
- [`03_navier_stokes_pinn.py`](03_navier_stokes_pinn.py) — 03_navier_stokes_pinn.py — 2D Navier-Stokes PINN.
- [`04_domain_decomposition.py`](04_domain_decomposition.py) — 04_domain_decomposition.py — domain-decomposition PINN (``DomainDecompositionPINN``).
- [`05_causal_training.py`](05_causal_training.py) — 05_causal_training.py — Causal PINN for time-dependent PDEs.
- [`06_time_marching.py`](06_time_marching.py) — 06_time_marching.py — Time-marching PINN for stiff temporal PDEs.
- [`07_ddp_distributed.py`](07_ddp_distributed.py) — 07_ddp_distributed.py — Distributed Data Parallel PINN training.
- [`08_csg_geometry.py`](08_csg_geometry.py) — 08_csg_geometry.py — CSG geometry pipeline for PINN domains.
- [`09_flow_visualization.py`](09_flow_visualization.py) — 09_flow_visualization.py — Post-processing and flow visualization.
- [`10_shape_optimization.py`](10_shape_optimization.py) — 10_shape_optimization.py — Shape optimization with continuous adjoint.
- [`11_cad_to_cfd.py`](11_cad_to_cfd.py) — 11_cad_to_cfd.py — CAD-to-CFD full pipeline.
- [`12_meta_learning.py`](12_meta_learning.py) — 12_meta_learning.py — Meta-learning for parametric PDEs.
- [`13_world_model.py`](13_world_model.py) — 13_world_model.py — World model integration (CosmosAdapter + SimToRealAdapter).
- [`14_rigid_body_dynamics.py`](14_rigid_body_dynamics.py) — 14_rigid_body_dynamics.py — Rigid body dynamics coupled with a PINN.
- [`15_mpm_simulation.py`](15_mpm_simulation.py) — 15_mpm_simulation.py — MPM fluid/solid simulation with PINN coupling.
- [`16_uncertainty_quantification.py`](16_uncertainty_quantification.py) — 16_uncertainty_quantification.py — Uncertainty Quantification for PINNs.
- [`17_transfer_learning.py`](17_transfer_learning.py) — 17_transfer_learning.py — Transfer learning for parametric PDEs.
- [`18_inverse_problem.py`](18_inverse_problem.py) — 18_inverse_problem.py — Inverse problem with Ensemble Kalman Inversion.
- [`19_fno_neural_operator.py`](19_fno_neural_operator.py) — 19_fno_neural_operator.py — Fourier Neural Operator (FNO) for 1D Burgers.
- [`20_deeponet_surrogate.py`](20_deeponet_surrogate.py) — 20_deeponet_surrogate.py — DeepONet surrogate for parametric ODEs.
- [`21_active_learning.py`](21_active_learning.py) — 21_active_learning.py — Residual-based active learning for PINNs.
- [`22_model_serving.py`](22_model_serving.py) — 22_model_serving.py — REST inference server with pinneapple_serve.
- [`23_model_export.py`](23_model_export.py) — 23_model_export.py — ONNX and TorchScript export with pinneapple_tools.model_export.
- [`24_digital_twin.py`](24_digital_twin.py) — 24_digital_twin.py — Digital twin with live monitoring and data assimilation.
- [`25_gnn_mesh.py`](25_gnn_mesh.py) — 25_gnn_mesh.py — MeshGraphNet for mesh-based CFD simulation.
- [`26_rom_pod_dmd.py`](26_rom_pod_dmd.py) — 26_rom_pod_dmd.py — Reduced Order Models: POD, DMD, and HAVOK.
- [`27_timeseries_models.py`](27_timeseries_models.py) — 27_timeseries_models.py — Classical and neural time-series models.
- [`28_arena_benchmark.py`](28_arena_benchmark.py) — 28_arena_benchmark.py — Arena benchmark runner with YAML configuration.
- [`29_koopman_autoencoder.py`](29_koopman_autoencoder.py) — 29_koopman_autoencoder.py — Koopman Autoencoder for nonlinear dynamics.
- [`30_zarr_data_pipeline.py`](30_zarr_data_pipeline.py) — 30_zarr_data_pipeline.py — UPD + Zarr data pipeline.
- [`31_problem_design_llm.py`](31_problem_design_llm.py) — 31_problem_design_llm.py — LLM-assisted PDE problem design.
- [`32_physics_validation.py`](32_physics_validation.py) — 32_physics_validation.py — Physics consistency validation.
- [`33_rans_turbulence.py`](33_rans_turbulence.py) — 33_rans_turbulence.py — RANS turbulence modelling with k-ω SST PINN.
- [`34_heat_conduction_3d.py`](34_heat_conduction_3d.py) — 34_heat_conduction_3d.py — 3D heat conduction PINN with FEM comparison.
- [`35_jax_backend.py`](35_jax_backend.py) — 35_jax_backend.py — JAX backend for PINN training.
- [`36_add_a_preset.py`](36_add_a_preset.py) — TEMPLATE -- add a preset: a problem other people can name, solve and compare (issue #42).
