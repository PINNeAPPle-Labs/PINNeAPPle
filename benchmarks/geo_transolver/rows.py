"""The three rows of the GeoTransolver comparison, built so that one trainer trains all of them.

``geo_transolver``  this repository's geometry-aware Transolver (``#1501``): ball-query slicing + local membership.
``transolver``      the Transolver it extends (Wu et al., ICML 2024): physics-token slicing only.
``meshgraphnet``    the graph baseline the GPU vendor puts beside it for crash (Pfaff et al., ICLR 2021).

What is held equal, and what is not
-----------------------------------
Every row is a ``nn.Module`` with the benchmark's set-to-set contract, and the differences that remain are the
differences the architectures *are*:

* all three read the same node features: coordinates, the design vector broadcast to every node, and the per-node
  scalar. The Transolver and the graph row get them as features; the GeoTransolver gets the same features **and** the
  coordinates as positions, which is its input contract and not extra information.
* the graph row rebuilds its edge set from the coordinates (a radius graph, which on this mesh is the element
  stencil) because the benchmark's container carries points, not connectivity. The graph is therefore *derived from
  the same input* every other row sees, not handed to it.
* the rows do not share a parameter count. That is the point of the two protocols in :mod:`benchmarks.geo_transolver.
  run`: at equal wall time the extra parameters may be part of the win, at equal parameters they cannot be.

The graph row runs one graph per geometry: MeshGraphNet takes one shared topology for the whole batch, and the
coupons of this dataset have different node counts by construction (the notch removes different elements). Training
is at ``batch_size=1`` — the constraint then costs nothing and favours nobody — and a batched call (which the
trainer's validation pass makes) runs the geometries one by one and writes the answers back into the padded tensor.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from pinneapple_arena.fieldbench.models import GeometrySetAdapter, OperatorSetAdapter
from pinneapple_neural.architectures.graphnn.base import GraphBatch
from pinneapple_neural.architectures.graphnn.mesh_graph_net import MeshGraphNet
from pinneapple_neural.architectures.neural_operators.geo_transolver import (
    GeoTransolver,
    ball_query,
    suggest_radius,
)
from pinneapple_neural.architectures.neural_operators.transolver import Transolver

__all__ = ["RADIUS", "radius_graph", "MeshGraphNetRow", "row", "count_parameters", "ROWS"]


#: ``"auto"`` means the mesh's own k-th neighbour distance (see :func:`suggest_radius`); a number is read in the
#: units of the coordinates, which the dataset normalises to the unit box.
RADIUS = float | str

ROWS = ("geo_transolver", "transolver", "meshgraphnet")


def radius_graph(pos: torch.Tensor, radius: float, neighbours: int = 8,
                 valid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """A symmetric radius graph over one geometry: ``(edge_index (2, E), relative displacement (1, E, 4))``.

    The ball gives each node its ``neighbours`` nearest within ``radius``; the edges are made symmetric because
    message passing is not: a node that is inside a ball but does not have that node inside its own has to keep the
    message it receives. Edge features are the relative displacement and its norm, which is what the paper encodes.
    ``valid`` keeps the padding of a batched call out of the graph — a padded node sits at the origin and would
    otherwise be an edge of every valid node near it."""
    ball = ball_query(pos, pos, radius, max_neighbours=neighbours, chunk_size=None, valid=valid)
    centre = torch.arange(pos.shape[1], device=pos.device).unsqueeze(-1).expand_as(ball.index)
    src = torch.cat([centre[ball.keep], ball.index[ball.keep]])
    dst = torch.cat([ball.index[ball.keep], centre[ball.keep]])
    if src.numel() == 0:                                    # a radius smaller than the mesh spacing
        raise ValueError(f"the radius {radius} connects no two nodes on this mesh")
    pairs = torch.unique(torch.stack([src, dst], dim=-1), dim=0)     # drop duplicates, keep direction
    src, dst = pairs[:, 0], pairs[:, 1]
    rel = pos[0][dst] - pos[0][src]
    attr = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], dim=-1).unsqueeze(0)
    return torch.stack([src, dst], dim=0), attr


class MeshGraphNetRow(nn.Module):
    """MeshGraphNet in the set-to-set contract: a radius graph rebuilt from the coordinates, one per geometry.

    ``MeshGraphNet`` carries **one** ``edge_index`` for the whole batch, and these coupons do not share a topology —
    the notch removes different elements, so they do not even have the same node count. A batch larger than one is
    therefore run geometry by geometry and the answers are written back into the padded tensor; handing the first
    geometry's edges to the others would be a different (and wrong) model, and raising would make the row unusable by
    the trainer, which validates the whole split in one call. The per-geometry loop costs what one forward per
    geometry costs, which is what the comparison charges it."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64, *, n_layers: int = 2,
                 message_passing: int = 6, neighbours: int = 8, radius: RADIUS = "auto"):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.radius = radius
        self.neighbours = int(neighbours)
        self.model = MeshGraphNet(node_in_dim=in_dim, out_dim=out_dim, edge_in_dim=4, hidden_dim=int(hidden),
                                  n_layers=int(n_layers), n_message_passing=int(message_passing),
                                  use_pos=False, activation="gelu", aggregation="sum")

    def _features(self, x, extra, thickness):
        if thickness is None:
            thickness = torch.ones(x.shape[:2], dtype=x.dtype, device=x.device)
        if thickness.dim() == x.dim() - 1:
            thickness = thickness.unsqueeze(-1)
        parts = [x] if extra is None else [x, extra]
        parts.append(thickness)
        return torch.cat(parts, dim=-1)

    def _one(self, x, feats, mask, radius) -> torch.Tensor:
        edge_index, edge_attr = radius_graph(x, float(radius), self.neighbours, valid=mask)
        out = self.model(GraphBatch(x=feats, edge_index=edge_index, edge_attr=edge_attr, mask=mask))
        return out.y

    def forward(self, x, *, part=None, part_id=None, thickness=None, extra=None, time=None, mask=None, **_):
        if time is not None:
            raise ValueError("the graph row is steady: a transient benchmark needs a rollout, not this row")
        feats = self._features(x, extra, thickness)
        radius = self.radius
        if radius == "auto":
            radius = suggest_radius(x, mask, neighbours=self.neighbours)
        if x.shape[0] == 1:
            return self._one(x, feats, mask, radius)
        out = x.new_zeros(x.shape[0], x.shape[1], self.out_dim)
        for b in range(x.shape[0]):
            out[b:b + 1] = self._one(x[b:b + 1], feats[b:b + 1], None if mask is None else mask[b:b + 1],
                                     radius)
        return out


def row(name: str, *, in_dim: int, out_dim: int, width: int = 64, depth: int = 4, heads: int = 8,
        slices: int = 32, radius: RADIUS = "auto", scales: tuple[float, ...] = (1.0, 2.0),
        neighbours: int = 16, use_geometry: bool = True, use_multi_scale: bool = True,
        measure_cost: bool = False, batch_size: int = 1, lr: float = 1e-3, patience: int = 20) -> dict:
    """The benchmark spec of one row (``{"name", "family", "build", "uses_parts", "uses_extra", "notes"}``).

    ``width`` is the row's own knob — the operator's latent width, or the graph row's hidden width — so a protocol
    can match the parameter count of two rows by searching their widths instead of pretending the architectures are
    the same size. ``batch_size``/``lr``/``patience`` ride along so that the trainer's budget travels with the row:
    a comparison is only a comparison if every row was trained under the same loop."""
    if name == "geo_transolver":
        def build() -> nn.Module:
            return GeometrySetAdapter(
                GeoTransolver(in_dim=in_dim, out_dim=out_dim, dim=int(width), depth=int(depth), heads=int(heads),
                              slices=int(slices), radius=radius if radius != "auto" else None,
                              scales=tuple(scales), max_neighbours=int(neighbours), use_geometry=use_geometry,
                              use_multi_scale=use_multi_scale, measure_cost=measure_cost),
                out_dim=out_dim, time_dim=0, radius=radius, neighbours=8)
        notes = ("geometry-aware slice attention: physics tokens + ball-query membership, "
                 f"radius={radius}, scales={tuple(scales) if use_multi_scale else (1.0,)}, "
                 f"geo={'on' if use_geometry else 'off'}")
    elif name == "transolver":
        def build() -> nn.Module:
            return OperatorSetAdapter(Transolver(in_dim=in_dim, out_dim=out_dim, dim=int(width), depth=int(depth),
                                                 heads=int(heads), slices=int(slices)),
                                      out_dim=out_dim, time_dim=0)
        notes = "physics-attention slices over the whole point set (Wu et al., ICML 2024)"
    elif name == "meshgraphnet":
        def build() -> nn.Module:
            return MeshGraphNetRow(in_dim=in_dim, out_dim=out_dim, hidden=int(width), n_layers=2,
                                   message_passing=int(depth), neighbours=8, radius=radius)
        notes = "encoder-process-decoder GNN over a radius graph built from the coordinates (Pfaff et al., ICLR 2021)"
    else:
        raise KeyError(f"unknown row {name!r}; the rows are {ROWS}")
    return {"name": name, "family": "operator" if name != "meshgraphnet" else "graph", "build": build,
            "uses_parts": False, "uses_extra": True, "notes": notes, "batch_size": int(batch_size),
            "lr": float(lr), "patience": int(patience)}


def count_parameters(spec: dict) -> int:
    """The parameters the row would train — built, counted, and thrown away."""
    return int(sum(p.numel() for p in spec["build"]().parameters()))
