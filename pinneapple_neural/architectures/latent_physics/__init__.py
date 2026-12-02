"""Physics-informed training in latent space.

PINNeAPPle had latent models (autoencoders, ROMs, GNN node features) and it had physics-informed networks, but
nothing joined the two: no way to train or regularise a model whose state is a *code* with a PDE residual. These are
the pieces (issue #472):

* :class:`LatentPINN` -- an autoencoder compresses the varying input of a family (a coefficient field, a geometry, an
  initial condition) to a code, and a PINN ``(x, t, z) -> u`` is trained on the PDE residual over a distribution of
  codes. A new instance costs one encoder pass, and the latent space can be searched for an inverse problem
  (:func:`search_latent_code`). Reference: Taufik & Alkhalifah, *LatentPINNs: Generative physics-informed neural
  networks via a latent representation learning*, arXiv:2305.07671 (2023).
* :class:`PhysicsInformedMeshGraphNet` -- a :class:`~pinneapple_neural.architectures.graphnn.mesh_graph_net.
  MeshGraphNet` regularised by the PDE residual of its decoded node field, computed on the mesh graph.
* :func:`pinneapple_neural.architectures.rom.physics_residual.fit_physics_informed_rom` -- the POD and OpInf ROM
  paths, whose latent dynamics are refined against the residual of the decoded trajectory.

The residual machinery the three share lives in :mod:`.residuals`: a :class:`~pinneapple_physics.symbolic_pde.
SymbolicPDE` on a structured grid for the ROM, a mesh Laplacian assembled from edge differences for the graph model,
and the autograd-through-the-model path of ``SymbolicPDE.to_residual_fn`` for the latent PINN. Nothing of the
symbolic compilation, the autoencoders, the graph networks or the reduced-order models is reimplemented here; they are
imported from the families that own them.

See ``docs/guides/latent_physics.md`` for the measured comparison of each against its data-only baseline.
"""
from __future__ import annotations

from .latent_pinn import (
    LatentCodeSolution,
    LatentPINN,
    LatentPINNHistory,
    fit_autoencoder,
    fit_latent_pinn,
    infer_latent_dim,
    search_latent_code,
)
from .physics_mgn import PhysicsInformedMeshGraphNet, train_physics_mgn
from .registry import LatentPhysicsCatalog
from .residuals import (
    GridResidual,
    MeshLaplacianResidual,
    ResidualTarget,
    anchor_condition,
    mesh_laplacian,
    value_condition,
)

__all__ = [
    # models
    "LatentPINN",
    "PhysicsInformedMeshGraphNet",
    # training
    "fit_autoencoder",
    "fit_latent_pinn",
    "train_physics_mgn",
    # residuals
    "GridResidual",
    "MeshLaplacianResidual",
    "ResidualTarget",
    "anchor_condition",
    "value_condition",
    "mesh_laplacian",
    # inverse problems
    "LatentCodeSolution",
    "search_latent_code",
    # records
    "LatentPINNHistory",
    "infer_latent_dim",
    "LatentPhysicsCatalog",
]
