- Physics-informed training in latent space (issue #472): `pinneapple_neural.architectures.latent_physics` puts a PDE
  residual where the model's state is a *code* rather than a field, and joins the latent models the library already
  had to the residual machinery it already had — no second autoencoder, graph network, ROM or symbolic compiler.
  `LatentPINN` is the latent-conditioned PINN of Taufik & Alkhalifah (arXiv:2305.07671): an autoencoder compresses the
  varying input of a family (a coefficient field, a geometry, an initial condition) to a code, the trunk takes
  `(x, t, z)`, and it is trained on the PDE residual over a distribution of codes, so a new instance costs one encoder
  pass — `fit_autoencoder` (stage 1), `fit_latent_pinn` (stage 2, `autograd` through `SymbolicPDE.to_residual_fn`),
  `LatentPINN.solve`, and `search_latent_code` for the inverse problem. `PhysicsInformedMeshGraphNet` wraps
  `MeshGraphNet` and adds the Poisson residual of its decoded node field, assembled from edge differences
  (`mesh_laplacian`, exactly the 5-point stencil on a uniform grid) so the gradient reaches the latent node features
  through the decoder; `weight=0` is the data-only baseline, identical in every other respect. The ROM path
  (`rom.fit_physics_informed_rom`, POD and OpInf kinds) refines the latent operator against the residual of its decoded
  trajectory, with `OperatorInference.rollout_differentiable` added for it. The three share one residual layer
  (`GridResidual`, `MeshLaplacianResidual`, `anchor_condition` / `value_condition`), and the two models register as the
  `latent_physics` family; measured comparisons against the data-only baseline at equal budget are in
  `docs/guides/latent_physics.md`, including the case where the residual gives no improvement.
