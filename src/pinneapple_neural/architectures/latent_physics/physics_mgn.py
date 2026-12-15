"""A MeshGraphNet trained on data *and* on the governing equation of the field it decodes.

:class:`~pinneapple_neural.architectures.graphnn.mesh_graph_net.MeshGraphNet` is a data-only model: its node
features pass through an encoder, a message-passing processor and a decoder, and nothing in that chain knows what
equation the decoded field obeys. Trained on a handful of solves it fits the data it saw, with whatever
imperfections the labels carry and whatever error the interpolated regime brings.

This wrapper keeps the network exactly as it is and adds one term: the Poisson residual of the **decoded** node
field, evaluated on the mesh graph (:class:`..residuals.MeshLaplacianResidual`). The residual is a function of the
output of the network's own decoder, so its gradient travels back through that decoder into the latent node features
the processor produced -- which is the whole point: the physics constrains the latent state, not only the visible
field.

The comparison the issue asks for (physics-informed against data-only at the same budget) is a comparison of the same
class with two values of ``weight``: ``weight=0.0`` *is* the data-only baseline, with the same parameters, the same
initialisation, the same optimiser and the same batches. Anything else would confound the effect of the residual with
the effect of a different model.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from ..graphnn.base import GraphBatch, GraphModelBase, GraphOutput
from ..graphnn.mesh_graph_net import MeshGraphNet
from .residuals import MeshLaplacianResidual


class PhysicsInformedMeshGraphNet(GraphModelBase):
    """A MeshGraphNet whose decoded node field additionally satisfies ``∇²u = f`` on the mesh.

    Parameters
    ----------
    node_in_dim, out_dim:
        Forwarded to :class:`MeshGraphNet`.
    residual:
        The physics term. Defaults to :class:`..residuals.MeshLaplacianResidual` with no source (Laplace's equation);
        pass a source at call time for Poisson.
    weight:
        Multiplier on the residual in ``losses["total"]``. ``0.0`` disables it and reproduces the data-only model
        exactly, which is how the equal-budget comparison in the tests is set up.
    field_slice:
        Which output components the residual is computed for (default: the first one).
    **graph_kwargs:
        Everything else ``MeshGraphNet`` takes (``hidden_dim``, ``n_message_passing``, ``use_pos``, ``pos_dim``, ...).
        ``use_pos`` must be ``True`` for the residual, which needs node coordinates.

    Notes
    -----
    ``forward`` returns the same :class:`GraphOutput` as the wrapped network and adds ``losses["pde"]``. The latent
    node features are ``extras["h"]`` of the wrapped network, i.e. what the processor produced and the decoder read.
    """

    def __init__(
        self,
        node_in_dim: int,
        out_dim: int,
        *,
        residual: MeshLaplacianResidual | None = None,
        weight: float = 1.0,
        field_slice: slice = slice(0, 1),
        **graph_kwargs: Any,
    ) -> None:
        super().__init__()
        self.graph_net = MeshGraphNet(node_in_dim, out_dim, **graph_kwargs)
        self.residual = residual if residual is not None else MeshLaplacianResidual()
        self.weight = float(weight)
        self.field_slice = field_slice
        # the source of the Poisson problem, set per problem (a tensor (B, N, 1) or a scalar); None is Laplace
        self.source: torch.Tensor | float | None = None

    # -- the two halves of the model -------------------------------------------------------------
    def latents(self, g: GraphBatch) -> torch.Tensor:
        """The latent node features the decoder reads: ``(B, N, hidden_dim)``."""
        return self.graph_net(g).extras["h"]

    def physics_loss(self, g: GraphBatch, y: torch.Tensor) -> torch.Tensor:
        """The mean square PDE residual of the decoded field ``y`` on the mesh of ``g``."""
        if g.pos is None:
            raise ValueError(
                "PhysicsInformedMeshGraphNet needs g.pos: the residual is assembled from edge lengths, and a "
                "MeshGraphNet without positions (use_pos=False) has no geometry to differentiate on."
            )
        return self.residual(y[..., self.field_slice], g.edge_index, g.pos, source=self.source, mask=g.mask)

    # -- forward ---------------------------------------------------------------------------------
    def forward(
        self,
        g: GraphBatch,
        *,
        y_true: torch.Tensor | None = None,
        return_loss: bool = False,
    ) -> GraphOutput:
        out = self.graph_net(g, y_true=y_true, return_loss=return_loss)
        if return_loss and y_true is not None and self.weight != 0.0:
            pde = self.physics_loss(g, out.y)
            out.losses["pde"] = pde
            out.losses["total"] = out.losses["mse"] + self.weight * pde
        return out

    def forward_batch(self, batch: dict[str, Any]) -> GraphOutput:
        """Dict-based interface, same keys as :meth:`MeshGraphNet.forward_batch`."""
        x = batch["x"] if "x" in batch else batch.get("node_features")
        if x is None:
            raise KeyError("forward_batch: batch must contain 'x' or 'node_features'.")
        g = GraphBatch(
            x=x,
            edge_index=batch["edge_index"],
            pos=batch.get("pos"),
            edge_attr=batch.get("edge_attr") if "edge_attr" in batch else batch.get("edge_features"),
            mask=batch.get("mask"),
        )
        y_true = batch.get("y_true") if "y_true" in batch else batch.get("y")
        return self(g, y_true=y_true, return_loss=y_true is not None)


def train_physics_mgn(
    model: PhysicsInformedMeshGraphNet,
    data: Sequence[tuple[GraphBatch, torch.Tensor]],
    *,
    steps: int,
    lr: float = 1e-3,
    lr_final: float | None = None,
    batch_size: int = 1,
    seed: int = 0,
    log_every: int = 0,
) -> list[float]:
    """Train on ``(graph, target field)`` pairs, one optimiser step per iteration.

    ``batch_size`` samples are drawn per step and their gradients accumulated, so graphs of different topologies can
    share a step (the model's own batching expects a shared ``edge_index``; accumulating sidesteps that). ``lr_final``
    adds an exponential decay, which is what makes a short run comparable across the two ``weight`` settings instead of
    depending on where the last step happened to land.
    """
    data = list(data)
    if not data:
        raise ValueError("train_physics_mgn needs at least one (graph, target) pair.")
    size = max(int(batch_size), 1)
    if size > len(data):
        raise ValueError(f"batch_size={size} exceeds the {len(data)} samples available")

    rng = np.random.default_rng(int(seed))
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    sched = None
    if lr_final is not None:
        gamma = (float(lr_final) / float(lr)) ** (1.0 / max(int(steps), 1))
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)

    model.train()
    history: list[float] = []
    running, t0 = 0.0, time.time()
    for step in range(1, int(steps) + 1):
        pick = rng.choice(len(data), size=size, replace=False)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for index in pick:
            g, y = data[index]
            loss = model(g, y_true=y, return_loss=True).losses["total"] / size
            loss.backward()
            total += float(loss.detach())
        opt.step()
        if sched is not None:
            sched.step()
        running += total
        if log_every and step % int(log_every) == 0:
            history.append(running / int(log_every))
            print(
                f"  mgn step {step:6d}/{steps}  loss {history[-1]:.4e}  {time.time() - t0:5.0f}s", flush=True
            )
            running = 0.0
    return history


__all__ = ["PhysicsInformedMeshGraphNet", "train_physics_mgn"]
