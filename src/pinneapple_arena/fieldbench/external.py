"""PhysicsNeMo-backed rows of a field benchmark: use their architectures, do not reimplement them.

The rows here are adapters, not models. Each one imports a real class from the installed
`PhysicsNeMo <https://github.com/NVIDIA/physicsnemo>`_ package at run time, instantiates it with the widths this
benchmark asks for, and translates the benchmark's batch contract — ``x`` (B, N, 3) coordinates, ``extra`` (B, N, E)
the design vector broadcast to every node, ``thickness`` (B, N), ``mask`` (B, N), ``time`` (B, T) — into the call
that operator expects. Nothing of theirs is copied, wrapped in a different name, or replaced by an approximation:
a row named ``geotransolver`` is their ``physicsnemo.models.geotransolver.GeoTransolver``.

Why a bridge rather than a port: the published architectures that win these benchmarks are already maintained,
tested and checkpointed upstream, and a second implementation of the same attention is a second thing to be wrong.
The library's own point operators (``pinneapple_neural``) stay available in the same table — ``models.build_model_specs``
— so a benchmark can hold both, and the leaderboard says which is which.

Availability is reported, never assumed. ``physicsnemo`` is an optional dependency: without it every row here
raises :class:`PhysicsNeMoUnavailable` when built, and :func:`availability` returns the reason instead of a list of
names that would fail later. Install it with ``pip install "nvidia-physicsnemo[cu12]"`` (or ``[cpu]``).

    from pinneapple_arena.fieldbench.external import availability, build_external_specs
    availability()                                    # {'geotransolver': '', 'transolver': '', ...} ('' = ok)
    specs = build_external_specs(out_dim=3, extra_dim=2)
    specs[0]["name"], specs[0]["family"]
    ('geotransolver', 'operator')
"""
from __future__ import annotations

import importlib
from typing import Any

import torch
import torch.nn as nn

__all__ = ["PhysicsNeMoUnavailable", "GeoTransolverRow", "TransolverRow", "build_external_specs", "availability",
           "PHYSICSNEMO_ROWS"]


class PhysicsNeMoUnavailable(RuntimeError):
    """A PhysicsNeMo row was requested but the package (or that model) is not installed."""


def _load(module: str, attribute: str) -> Any:
    """Import one class from PhysicsNeMo, with the failure turned into the error this module documents."""
    try:
        return getattr(importlib.import_module(module), attribute)
    except Exception as exc:                                  # pragma: no cover - depends on the installation
        raise PhysicsNeMoUnavailable(
            f"{module}.{attribute} is not importable ({type(exc).__name__}: {exc}). "
            'Install the bridge with: pip install "nvidia-physicsnemo[cu12]" (or [cpu] for a CPU-only box).'
        ) from exc


class _RowBase(nn.Module):
    """Shared plumbing of every PhysicsNeMo row.

    It assembles the per-node features the benchmark hands over — coordinates, the design channels and the
    per-node scalar — and keeps the coordinates separately, because the operators that carry geometry read them as
    positions and the ones that do not still see them as features. Subclasses implement :meth:`_call`."""

    def __init__(self, *, in_dim: int, out_dim: int, extra_dim: int, time_dim: int = 8):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.extra_dim = int(extra_dim)
        self.time_dim = int(time_dim)
        self.feature_dim = self.in_dim + self.extra_dim + 1          # coordinates + design + thickness
        self.time_enc: nn.Module | None = None

    def _features(self, x, extra, thickness) -> torch.Tensor:
        if thickness is None:                                  # a benchmark without a per-node scalar still feeds one
            thickness = torch.ones(x.shape[:2], dtype=x.dtype, device=x.device)
        if thickness.dim() == x.dim() - 1:
            thickness = thickness.unsqueeze(-1)
        parts = [x]
        if extra is not None:
            parts.append(extra)
        parts.append(thickness)
        return torch.cat(parts, dim=-1)

    def _design(self, extra, x) -> torch.Tensor | None:
        """The design vector is constant over the nodes of a sample: its first node is the sample's value."""
        if extra is None:
            return None
        return extra[:, :1, :]

    def _time_channel(self, time_feat: torch.Tensor | None, n_nodes: int) -> torch.Tensor | None:
        """The Fourier encoding of one frame, broadcast to the nodes: (B, 1) -> (B, N, time_dim)."""
        if time_feat is None or self.time_enc is None:
            return None
        return self.time_enc(time_feat).expand(-1, n_nodes, -1)

    def _call(self, feats: torch.Tensor, coords: torch.Tensor, design: torch.Tensor | None,
              time_feat: torch.Tensor | None) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x, *, part=None, part_id=None, thickness=None, extra=None, time=None, mask=None,
                **_) -> torch.Tensor:
        coords = x[..., :3]
        feats = self._features(x, extra, thickness)
        design = self._design(extra, x)
        if time is None:
            return self._call(feats, coords, design, None)
        frames = []
        for ti in range(time.shape[1]):
            t_feat = time[:, ti].to(x.dtype).unsqueeze(-1)
            frames.append(self._call(feats, coords, design, t_feat))
        return torch.stack(frames, dim=1)


class GeoTransolverRow(_RowBase):
    """Their ``GeoTransolver`` (Herde et al., 2025): Transolver's slice attention on coordinates, with the optional
    multi-scale geometry queries and a global design token.

    The benchmark's node features are the functional embedding; the coordinates are the local positions; the design
    vector becomes the global token when the dataset carries one. ``geometry`` (their per-node geometry embedding) is
    left out rather than filled with a duplicate of the functional features."""

    def __init__(self, *, in_dim: int = 3, out_dim: int = 1, extra_dim: int = 0, n_layers: int = 4,
                 n_hidden: int = 128, n_head: int = 8, slice_num: int = 32, dropout: float = 0.0,
                 time_dim: int = 8, **kwargs):
        super().__init__(in_dim=in_dim, out_dim=out_dim, extra_dim=extra_dim, time_dim=time_dim)
        cls = _load("physicsnemo.models.geotransolver", "GeoTransolver")
        if time_dim:
            from pinneapple_neural.architectures.crash_solver import FourierTime
            self.time_enc = FourierTime(time_dim)
        self.model = cls(
            functional_dim=self.feature_dim + (time_dim if time_dim else 0),
            out_dim=out_dim,
            geometry_dim=None,
            global_dim=extra_dim or None,
            n_layers=n_layers, n_hidden=n_hidden, n_head=n_head, slice_num=slice_num, dropout=dropout,
            use_te=False, **kwargs)

    def _call(self, feats, coords, design, time_feat):
        enc = self._time_channel(time_feat, feats.shape[1])
        if enc is not None:
            feats = torch.cat([feats, enc], dim=-1)
        out = self.model(local_embedding=feats, local_positions=coords, global_embedding=design)
        return getattr(out, "y", out)


class TransolverRow(_RowBase):
    """Their ``Transolver`` (Wu et al., ICML 2024): the physics-attention operator, coordinates passed as the
    positional embedding (their ``unified_pos`` path needs a structured grid, which a point cloud is not)."""

    def __init__(self, *, in_dim: int = 3, out_dim: int = 1, extra_dim: int = 0, n_layers: int = 4,
                 n_hidden: int = 128, n_head: int = 8, slice_num: int = 32, dropout: float = 0.0,
                 time_dim: int = 8, **kwargs):
        super().__init__(in_dim=in_dim, out_dim=out_dim, extra_dim=extra_dim, time_dim=time_dim)
        cls = _load("physicsnemo.models.transolver", "Transolver")
        if time_dim:
            from pinneapple_neural.architectures.crash_solver import FourierTime
            self.time_enc = FourierTime(time_dim)
        self.model = cls(
            functional_dim=self.feature_dim + (time_dim if time_dim else 0), out_dim=out_dim, embedding_dim=3,
            n_layers=n_layers, n_hidden=n_hidden, n_head=n_head, slice_num=slice_num, dropout=dropout,
            use_te=False, **kwargs)

    def _call(self, feats, coords, design, time_feat):
        enc = self._time_channel(time_feat, feats.shape[1])
        if enc is not None:
            feats = torch.cat([feats, enc], dim=-1)
        out = self.model(fx=feats, embedding=coords)
        return getattr(out, "y", out)


#: The rows this module knows how to build, with the widths of the two scales the benchmark offers. ``paper`` is the
#: width the published model reports (a GPU is worth it there); ``small`` is what fits a laptop-sized corpus.
PHYSICSNEMO_ROWS: dict[str, dict[str, Any]] = {
    "geotransolver": {
        "family": "operator", "build": GeoTransolverRow,
        "notes": "PhysicsNeMo GeoTransolver: slice attention with geometry-aware queries (Herde et al., 2025). The "
                 "family the FluidsBench ranking puts at the top of several splits — a pointer to the family, not a "
                 "measurement: that leaderboard is still a fixture.",
        "paper": "Herde et al. (2025) — GeoTransolver, arXiv:2507.13822",
        "widths": {"small": {"n_hidden": 128, "n_layers": 4, "n_head": 8, "slice_num": 32},
                   "paper": {"n_hidden": 256, "n_layers": 8, "n_head": 8, "slice_num": 64}},
    },
    "transolver_pm": {
        "family": "operator", "build": TransolverRow,
        "notes": "PhysicsNeMo Transolver (Wu et al., ICML 2024) — their implementation, next to the library's own row.",
        "paper": "Wu et al. (2024) — Transolver, ICML 2024, arXiv:2402.02366",
        "widths": {"small": {"n_hidden": 128, "n_layers": 4, "n_head": 8, "slice_num": 32},
                   "paper": {"n_hidden": 256, "n_layers": 8, "n_head": 8, "slice_num": 64}},
    },
}


def availability() -> dict[str, str]:
    """Which rows build on this machine: ``{name: ''}`` when it builds, the reason when it does not."""
    out: dict[str, str] = {}
    for name, row in PHYSICSNEMO_ROWS.items():
        try:
            row["build"](in_dim=3, out_dim=1, extra_dim=0, time_dim=0, **row["widths"]["small"])
            out[name] = ""
        except Exception as exc:                              # pragma: no cover - depends on the installation
            out[name] = f"{type(exc).__name__}: {exc}"
    return out


def build_external_specs(*, in_dim: int = 3, out_dim: int = 1, extra_dim: int = 0, transient: bool = False,
                         scale: str = "small", names: list[str] | None = None) -> list[dict]:
    """The PhysicsNeMo rows, in the spec format ``protocol.run_benchmark`` consumes.

    A row whose package is missing is still returned, with a ``build`` that raises
    :class:`PhysicsNeMoUnavailable` — the runner reports it as unavailable with the reason, the way it reports an
    architecture it cannot build, instead of silently dropping it from the table."""
    if scale not in ("small", "paper"):
        raise ValueError("scale must be 'small' or 'paper'")
    chosen = list(PHYSICSNEMO_ROWS) if names is None else list(names)
    unknown = [n for n in chosen if n not in PHYSICSNEMO_ROWS]
    if unknown:
        raise KeyError(f"Unknown PhysicsNeMo row(s): {', '.join(unknown)}")
    specs = []
    for name in chosen:
        row = PHYSICSNEMO_ROWS[name]
        widths = row["widths"][scale]

        def build(row=row, widths=widths) -> nn.Module:
            return row["build"](in_dim=in_dim, out_dim=out_dim, extra_dim=extra_dim,
                                time_dim=8 if transient else 0, **widths)

        specs.append({"name": name, "family": row["family"], "build": build, "notes": row["notes"],
                      "paper": row["paper"], "source": "physicsnemo",
                      "uses_parts": False, "uses_extra": extra_dim > 0})
    return specs
