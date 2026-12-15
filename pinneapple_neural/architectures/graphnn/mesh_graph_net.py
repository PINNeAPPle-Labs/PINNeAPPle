"""MeshGraphNet — Encoder-Process-Decoder GNN for mesh-based simulation.

Reference: Pfaff et al., ICLR 2021
  "Learning Mesh-Based Simulation with Graph Networks"
  https://arxiv.org/abs/2010.03409

Scope
-----
The default is the single-edge-type variant, appropriate for domains without external contact (CFD and continuum
meshes, where one fixed connectivity determines the interaction). Setting ``world_edges=True`` adds the paper's second
edge type: every pair of nodes within ``world_radius``, with its own encoder and its own processor blocks, so that
contact between parts the mesh does not connect can be learnt (#236). It is off by default and costs a second set of
processor blocks.

The remaining options are the ones the paper and the the reference operator framework implementation carry and this one did not
(#236): ``encoder_hidden``/``processor_hidden`` for the wider encoder and narrower processor the MGN examples use,
``aggregation="mean"`` as an alternative to the sum over incoming edges, ``concat_trick=True`` to avoid materialising
the ``(B, E, 3H)`` tensor in the edge MLP, and ``checkpoint_processor=True`` to recompute the processor's activations
in the backward pass instead of storing them.

Architecture
------------
1. Node encoder  : MLP(node_in_dim [+ pos_dim]) → encoder_hidden, LayerNorm
2. Edge encoder  : MLP(edge_in_dim [+ pos_dim+1]) → encoder_hidden, LayerNorm
                   (omitted when no edge features and use_pos=False)
   World encoder : MLP(pos_dim+1) → encoder_hidden, only when world_edges=True
3. Processor     : K rounds of _ProcessorBlock at processor_hidden (edge-then-node, residual),
                   preceded by processor_in and followed by processor_out when the two widths differ
4. Node decoder  : Linear(encoder_hidden → out_dim)  — no activation, no LayerNorm

Batch convention
----------------
All tensors carry an explicit batch dimension:
  node features : (B, N, node_in_dim)
  edge features : (B, E, edge_in_dim)   — optional
  positions     : (B, N, pos_dim)        — optional, used when use_pos=True
  edge_index    : (2, E)                 — shared topology across the batch
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .base import GraphBatch, GraphModelBase, GraphOutput
from .utils import scatter_add

# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    n_layers: int,
    dropout: float,
    layernorm: bool,
    activation: str = "gelu",
) -> nn.Sequential:
    """Stack of Linear→act blocks with optional Dropout and final LayerNorm.

    ``activation`` is ``"gelu"`` (default) or ``"relu"`` (as in Pfaff et al.).
    """
    act = {"gelu": nn.GELU, "relu": nn.ReLU}[activation]
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), act()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), act()]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, out_dim))
    if layernorm:
        layers.append(nn.LayerNorm(out_dim))
    return nn.Sequential(*layers)


class _ProcessorBlock(nn.Module):
    """One round of edge-then-node message passing with residual connections.

    Edge update : e'_ij = MLP_e([e_ij, h_i, h_j]) + e_ij
    Node update : h'_i  = MLP_v([h_i, Σ_j e'_ij])  + h_i
    """

    def __init__(self, hidden_dim: int, n_layers: int, dropout: float,
                 activation: str = "gelu", *, aggregation: str = "sum",
                 concat_trick: bool = False) -> None:
        super().__init__()
        if aggregation not in ("sum", "mean"):
            raise ValueError(f"_ProcessorBlock: aggregation must be 'sum' or 'mean', got {aggregation!r}")
        self.aggregation = aggregation
        self.concat_trick = bool(concat_trick)
        self.hidden_dim = hidden_dim
        self.edge_mlp = _mlp(3 * hidden_dim, hidden_dim, hidden_dim,
                             n_layers, dropout, layernorm=True, activation=activation)
        self.node_mlp = _mlp(2 * hidden_dim, hidden_dim, hidden_dim,
                             n_layers, dropout, layernorm=True, activation=activation)

    def _edge_update(self, e: torch.Tensor, h_src: torch.Tensor, h_dst: torch.Tensor) -> torch.Tensor:
        """``MLP_e([e, h_src, h_dst])``, with or without ever materialising the concatenation.

        The concat trick is exact, not an approximation: the first ``Linear`` of the edge MLP is block-structured
        over its input, so applying its three blocks separately and summing gives the same pre-activation while the
        ``(B, E, 3H)`` tensor -- the largest allocation in the block -- never exists. Splitting the weight is a view,
        so the parameters (and their gradients) are the same ones.
        """
        if not self.concat_trick:
            return self.edge_mlp(torch.cat([e, h_src, h_dst], dim=-1))
        layers = list(self.edge_mlp)
        first = layers[0]
        if not isinstance(first, nn.Linear) or first.in_features != 3 * self.hidden_dim:
            raise RuntimeError("concat_trick expects the edge MLP to start with Linear(3H, H)")
        weight, bias = first.weight, first.bias
        H = self.hidden_dim
        out = (torch.nn.functional.linear(e, weight[:, :H])
               + torch.nn.functional.linear(h_src, weight[:, H:2 * H])
               + torch.nn.functional.linear(h_dst, weight[:, 2 * H:]))
        if bias is not None:
            out = out + bias
        for module in layers[1:]:
            out = module(out)
        return out

    def forward(
        self,
        h: torch.Tensor,    # (B, N, H)
        e: torch.Tensor,    # (B, E, H)
        src: torch.Tensor,  # (E,)  source node indices
        dst: torch.Tensor,  # (E,)  destination node indices
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = h.size(1)

        h_src = h[:, src, :]                          # (B, E, H)
        h_dst = h[:, dst, :]                          # (B, E, H)

        e_new = self._edge_update(e, h_src, h_dst) + e   # residual

        agg   = scatter_add(e_new, dst, N)            # (B, N, H)
        if self.aggregation == "mean":
            # the in-degree, never zero: a node with no incoming edge keeps a zero aggregate instead of a NaN
            degree = torch.zeros(N, device=h.device, dtype=h.dtype).index_add_(
                0, dst, torch.ones_like(dst, dtype=h.dtype))
            agg = agg / degree.clamp_min(1.0).view(1, N, 1)
        h_new = self.node_mlp(torch.cat([h, agg], dim=-1)) + h  # residual

        return h_new, e_new


# ---------------------------------------------------------------------------
# MeshGraphNet
# ---------------------------------------------------------------------------

class MeshGraphNet(GraphModelBase):
    """Encoder-Process-Decoder GNN for unstructured mesh simulation.

    Single-edge-type variant: one fixed ``edge_index`` carries mesh-space
    connectivity for the whole rollout. Contact-rich domains (e.g. cloth)
    that need a dynamically-rebuilt world-space edge set with its own
    encoder, per the full paper, are not covered by this class.

    All encoders are built eagerly at construction time — they are proper
    ``nn.Module`` children so they appear in ``parameters()``, ``state_dict()``,
    and are moved correctly by ``.to(device)``.

    Parameters
    ----------
    node_in_dim:
        Dimension of raw node features.
    out_dim:
        Output field dimension per node.
    edge_in_dim:
        Dimension of raw edge features.  ``0`` means no explicit edge features.
    pos_dim:
        Spatial dimension of node coordinates (e.g. 2 for 2-D, 3 for 3-D).
        Required (> 0) when ``use_pos=True``.
    hidden_dim:
        Internal embedding width used throughout all MLPs.
    n_layers:
        Number of hidden layers inside each MLP block.
    n_message_passing:
        Number of Processor rounds (graph depth).
    use_pos:
        When ``True``, node positions ``g.pos`` are concatenated to the node
        encoder input, and relative-displacement features are added to edges.
        ``pos_dim`` must be > 0 in this case.
    dropout:
        Dropout probability inside MLP hidden layers (0 = disabled).
    activation:
        ``"gelu"`` (default) or ``"relu"`` (the choice in the original paper).
    absolute_pos:
        With ``use_pos``, also feed the absolute coordinates to the node encoder (the default, kept for existing
        checkpoints). ``False`` follows Pfaff et al.: positions enter only as relative edge displacements, so the
        model is invariant to translations of the mesh.
    decoder_layers:
        ``0`` (default): a linear decoder. The paper decodes with an MLP; ``2`` reproduces it.

    Examples
    --------
    >>> model = MeshGraphNet(node_in_dim=5, out_dim=2, edge_in_dim=3)
    >>> g = GraphBatch(
    ...     x=torch.rand(2, 200, 5),
    ...     edge_index=torch.randint(0, 200, (2, 800)),
    ...     edge_attr=torch.rand(2, 800, 3),
    ... )
    >>> out = model(g)
    >>> out.y.shape
    torch.Size([2, 200, 2])
    """

    def __init__(
        self,
        node_in_dim: int,
        out_dim: int,
        *,
        edge_in_dim: int = 0,
        pos_dim: int = 0,
        hidden_dim: int = 128,
        n_layers: int = 2,
        n_message_passing: int = 6,
        use_pos: bool = False,
        dropout: float = 0.0,
        activation: str = "gelu",
        absolute_pos: bool = True,
        decoder_layers: int = 0,
        encoder_hidden: int | None = None,
        processor_hidden: int | None = None,
        aggregation: str = "sum",
        concat_trick: bool = False,
        checkpoint_processor: bool = False,
        world_edges: bool = False,
        world_radius: float = 0.0,
    ) -> None:
        super().__init__()

        if use_pos and pos_dim <= 0:
            raise ValueError(
                "MeshGraphNet: pos_dim must be > 0 when use_pos=True. "
                "Pass pos_dim=<spatial_dim> to the constructor."
            )

        if aggregation not in ("sum", "mean"):
            raise ValueError(f"MeshGraphNet: aggregation must be 'sum' or 'mean', got {aggregation!r}")

        self.node_in_dim       = node_in_dim
        self.edge_in_dim       = edge_in_dim
        self.pos_dim           = pos_dim
        self.hidden_dim        = hidden_dim
        self.n_message_passing = n_message_passing
        self.use_pos           = use_pos
        self.absolute_pos      = absolute_pos
        self.aggregation       = aggregation
        self.concat_trick      = bool(concat_trick)
        self.checkpoint_processor = bool(checkpoint_processor)
        # ── separate widths ──────────────────────────────────────────
        # Pfaff et al. and the the reference operator framework examples widen the encoders (256) relative to the processor (128): the
        # encoder maps raw features into the latent space and benefits from the room, while the processor's cost is
        # per edge per round. `hidden_dim` stays the single knob, and these two default to it, so nothing changes for
        # a caller that does not ask.
        self.encoder_hidden   = int(encoder_hidden or hidden_dim)
        self.processor_hidden = int(processor_hidden or hidden_dim)

        # ── world-space edges ────────────────────────────────────────
        self.world_edges  = bool(world_edges)
        self.world_radius = float(world_radius)
        if self.world_edges:
            if not use_pos:
                raise ValueError("MeshGraphNet: world_edges=True needs use_pos=True -- the edges are built from "
                                 "the node coordinates")
            if self.world_radius <= 0.0:
                raise ValueError("MeshGraphNet: world_edges=True needs world_radius > 0")

        # ── Node encoder ─────────────────────────────────────────────────
        # Input: raw node features [+ positions when use_pos]
        node_enc_in = node_in_dim + (pos_dim if (use_pos and absolute_pos) else 0)
        H = self.encoder_hidden
        self.node_encoder = _mlp(
            node_enc_in, H, H, n_layers, dropout, layernorm=True,
            activation=activation,
        )

        # ── Edge encoder ─────────────────────────────────────────────────
        # Input: raw edge features [+ relative displacement + distance when use_pos]
        # pos_edge_dim = pos_dim (rel displacement) + 1 (distance)
        pos_edge_dim = (pos_dim + 1) if use_pos else 0
        edge_enc_in  = edge_in_dim + pos_edge_dim

        if edge_enc_in > 0:
            self.edge_encoder: nn.Module | None = _mlp(
                edge_enc_in, H, H, n_layers, dropout, layernorm=True,
                activation=activation,
            )
        else:
            # No edge information at all: edges initialised to zero at hidden_dim.
            # No encoder needed — zeros are valid initial embeddings.
            self.edge_encoder = None

        # ── Processor ────────────────────────────────────────────────────
        P = self.processor_hidden
        self.processor_in  = nn.Linear(H, P) if P != H else nn.Identity()
        self.processor_out = nn.Linear(P, H) if P != H else nn.Identity()
        self.processor = nn.ModuleList([
            _ProcessorBlock(P, n_layers, dropout, activation,
                            aggregation=aggregation, concat_trick=self.concat_trick)
            for _ in range(n_message_passing)
        ])

        # ── The contact edge set, with its own encoder and its own blocks ─
        if self.world_edges:
            self.world_encoder = _mlp(pos_dim + 1, H, H, n_layers, dropout, layernorm=True,
                                      activation=activation)
            self.world_processor = nn.ModuleList([
                _ProcessorBlock(P, n_layers, dropout, activation,
                                aggregation=aggregation, concat_trick=self.concat_trick)
                for _ in range(n_message_passing)
            ])
        else:
            self.world_encoder = None
            self.world_processor = None

        # ── Decoder ──────────────────────────────────────────────────────
        # No activation / LayerNorm — raw linear projection to output field
        self.decoder = (nn.Linear(H, out_dim) if decoder_layers <= 0 else
                        _mlp(H, H, out_dim, decoder_layers, 0.0, layernorm=False,
                             activation=activation))

    # ------------------------------------------------------------------
    # Positional edge features
    # ------------------------------------------------------------------

    def _world_edges(self, g: GraphBatch, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The contact edge set: every pair of nodes within ``world_radius``, with its own features.

        It is built from ``g.pos`` at every forward, which is what "world space" means here -- the mesh edges are the
        rest-pose connectivity and this set is the proximity that changes when the body moves. Within one forward the
        positions are an input and do not change, so the set is built once; a model that predicts a new position
        passes it on the next call and gets a new set.

        The batch shares one topology, as it does for the mesh edges, so the positions have to agree across the batch;
        a batch of different bodies is a different model, not a different flag.
        """
        pos = g.pos
        if pos is None:
            raise ValueError("MeshGraphNet: world_edges=True but g.pos is None.")
        if pos.size(0) > 1 and not torch.allclose(pos[0], pos[1:], atol=1e-4):
            raise ValueError(
                f"MeshGraphNet: world_edges builds one edge set for the batch, so every sample needs the same "
                f"positions; sample 0 and the rest differ by up to "
                f"{float((pos[0] - pos[1:]).abs().max()):.3g}")
        w_src, w_dst = self.radius_graph(pos[0].detach(), self.world_radius)
        w_raw = self._pos_to_edge_attr(pos, w_src, w_dst)          # (B, E_w, pos_dim+1)
        return w_src, w_dst, w_raw

    @staticmethod
    def radius_graph(pos: torch.Tensor, radius: float, *, chunk: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
        """All ordered pairs ``(i, j)`` with ``|x_i - x_j| <= radius`` and ``i != j``.

        Chunked over the sources so the ``(chunk, N)`` distance block, not the full ``(N, N)`` matrix, is what lives
        in memory at once. Self-loops are excluded: contact is between two nodes, and a node touching itself is a
        message the mesh edge set already carries.
        """
        n = pos.size(0)
        srcs: list[torch.Tensor] = []
        dsts: list[torch.Tensor] = []
        for start in range(0, n, chunk):
            block = pos[start:start + chunk]                        # (c, P)
            distance = torch.cdist(block, pos)                      # (c, N)
            rows, cols = torch.nonzero(distance <= radius, as_tuple=True)
            keep = rows + start != cols
            srcs.append(rows[keep] + start)
            dsts.append(cols[keep])
        if not srcs:
            empty = torch.zeros(0, dtype=torch.long, device=pos.device)
            return empty, empty
        return torch.cat(srcs), torch.cat(dsts)

    @staticmethod
    def _pos_to_edge_attr(
        pos: torch.Tensor,   # (B, N, P)
        src: torch.Tensor,   # (E,)
        dst: torch.Tensor,   # (E,)
    ) -> torch.Tensor:
        """Compute relative displacement and distance for each edge → (B, E, P+1)."""
        rel  = pos[:, dst, :] - pos[:, src, :]   # (B, E, P)
        dist = rel.norm(dim=-1, keepdim=True)      # (B, E, 1)
        return torch.cat([rel, dist], dim=-1)      # (B, E, P+1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        g: GraphBatch,
        *,
        y_true: torch.Tensor | None = None,
        return_loss: bool = False,
    ) -> GraphOutput:
        """Forward pass over a batched graph.

        Parameters
        ----------
        g:
            :class:`~pinneapple_models.graphnn.base.GraphBatch` with:

            * ``x``          — ``(B, N, node_in_dim)`` node features
            * ``edge_index`` — ``(2, E)`` directed edges (shared topology)
            * ``edge_attr``  — ``(B, E, edge_in_dim)`` or ``None``
            * ``pos``        — ``(B, N, pos_dim)`` coordinates (when ``use_pos=True``)
            * ``mask``       — ``(B, N)`` validity mask (1 = valid, 0 = padding)

        y_true:
            ``(B, N, out_dim)`` ground truth.  Required when ``return_loss=True``.
        return_loss:
            When ``True``, compute MSE loss against ``y_true``.

        Returns
        -------
        GraphOutput
            * ``y``      — ``(B, N, out_dim)`` per-node predictions
            * ``losses`` — ``{"total": scalar [, "mse": scalar]}``
            * ``extras`` — ``{"h": node_embeddings, "e": edge_embeddings}``
        """
        src, dst = g.edge_index[0], g.edge_index[1]  # (E,)
        B = g.x.size(0)

        # ── Node encoding ─────────────────────────────────────────────
        x_input = g.x                                      # (B, N, node_in_dim)
        if self.use_pos:
            if g.pos is None:
                raise ValueError("MeshGraphNet: use_pos=True but g.pos is None.")
            if self.absolute_pos:
                x_input = torch.cat([x_input, g.pos], dim=-1)  # (B, N, node_in_dim+pos_dim)

        h = self.node_encoder(x_input)                     # (B, N, hidden_dim)

        # ── Edge encoding ─────────────────────────────────────────────
        if self.edge_encoder is not None:
            e_parts: list[torch.Tensor] = []

            if self.edge_in_dim > 0:
                if g.edge_attr is None:
                    raise ValueError(
                        f"MeshGraphNet: edge_in_dim={self.edge_in_dim} but g.edge_attr is None."
                    )
                e_parts.append(g.edge_attr)                # (B, E, edge_in_dim)

            if self.use_pos:
                e_parts.append(self._pos_to_edge_attr(g.pos, src, dst))  # (B, E, pos_dim+1)

            e_raw = torch.cat(e_parts, dim=-1) if len(e_parts) > 1 else e_parts[0]
            e = self.edge_encoder(e_raw)                   # (B, E, hidden_dim)
        else:
            # Zero-initialised edge embeddings
            e = torch.zeros(B, g.edge_index.size(1), self.encoder_hidden,
                            device=g.x.device, dtype=g.x.dtype)

        # ── Processor ────────────────────────────────────────────────
        h = self.processor_in(h)                           # (B, N, processor_hidden)
        e = self.processor_in(e)                           # the edge embedding lives at the same width
        w_src = w_dst = None
        if self.world_edges:
            w_src, w_dst, w_raw = self._world_edges(g, h.device)
            e_w = self.world_encoder(w_raw)                # (B, E_w, encoder_hidden)
            e_w = self.processor_in(e_w)                   # the world set lives in the same width as the processor
        for k, block in enumerate(self.processor):
            if self.checkpoint_processor and self.training and torch.is_grad_enabled():
                # recompute the block's activations in the backward pass instead of keeping them: the processor is
                # the memory peak on a large mesh, and the block is a pure function of its inputs
                def _run(h_in, e_in, _block=block):
                    return _block(h_in, e_in, src, dst)
                h, e = torch.utils.checkpoint.checkpoint(_run, h, e, use_reentrant=False)
            else:
                h, e = block(h, e, src, dst)
            if self.world_edges:
                def _run_world(h_in, e_in, _block=self.world_processor[k]):
                    return _block(h_in, e_in, w_src, w_dst)
                if self.checkpoint_processor and self.training and torch.is_grad_enabled():
                    h, e_w = torch.utils.checkpoint.checkpoint(_run_world, h, e_w, use_reentrant=False)
                else:
                    h, e_w = _run_world(h, e_w)
        # back to the encoder width, which is what the decoder and the extras report
        h = self.processor_out(h)
        e = self.processor_out(e)
        if self.world_edges:
            e_w = self.processor_out(e_w)

        # ── Decoder ──────────────────────────────────────────────────
        y = self.decoder(h)                                # (B, N, out_dim)

        # ── Loss ─────────────────────────────────────────────────────
        losses: dict[str, torch.Tensor] = {
            "total": torch.zeros((), device=y.device, dtype=y.dtype)
        }
        if return_loss and y_true is not None:
            if g.mask is not None:
                mask = g.mask[..., None].to(y.dtype)       # (B, N, 1)
                losses["mse"] = (((y - y_true) ** 2) * mask).sum() / (mask.sum() * y.shape[-1]).clamp_min(1.0)  # mean over valid nodes
            else:
                losses["mse"] = self.mse(y, y_true)
            losses["total"] = losses["mse"]

        extras: dict[str, torch.Tensor] = {"h": h, "e": e}
        if self.world_edges:
            extras["e_world"] = e_w
        return GraphOutput(y=y, losses=losses, extras=extras)

    def forward_batch(self, batch: dict[str, Any]) -> GraphOutput:
        """Dict-based interface used by the Arena / GNNAdapter.

        Accepted keys
        -------------
        ``x`` or ``node_features``
            ``(B, N, node_in_dim)`` node features.
        ``edge_index``
            ``(2, E)`` long tensor of directed edges.
        ``edge_attr`` or ``edge_features``
            ``(B, E, edge_in_dim)`` edge features (optional).
        ``pos``
            ``(B, N, pos_dim)`` node coordinates (required when ``use_pos=True``).
        ``mask``
            ``(B, N)`` validity mask (optional).
        ``y_true`` or ``y``
            Ground-truth field for loss computation (optional).
        """
        x          = batch["x"] if "x" in batch else batch.get("node_features")
        edge_index = batch["edge_index"]
        edge_attr  = batch.get("edge_attr") if "edge_attr" in batch else batch.get("edge_features")
        pos        = batch.get("pos")
        mask       = batch.get("mask")
        y_true     = batch.get("y_true") if "y_true" in batch else batch.get("y")

        if x is None:
            raise KeyError("forward_batch: batch must contain 'x' or 'node_features'.")

        g = GraphBatch(x=x, edge_index=edge_index, pos=pos, edge_attr=edge_attr, mask=mask)
        return self.forward(g, y_true=y_true, return_loss=(y_true is not None))
