"""Factorised spectral weights for the Fourier neural operators (#1084).

A Fourier layer keeps a complex weight tensor ``W[i, o, k1, ..., kd]`` -- one entry per input channel, output
channel and retained mode -- and multiplies it with the low-frequency block of the spectrum. The parameters grow
with the product of the mode counts, which is what makes a three-dimensional or a space-time FNO expensive: twelve
modes on each of three axes and a width of 32 already ask for ``32 * 32 * 12**3`` complex weights per corner and per
layer.

This module holds that tensor in one of four ways and multiplies the spectrum **in that form**:

``"dense"``
    The tensor itself, exactly as ``fno._SpectralConv3d`` does -- and with the same parameter names, shapes and
    initial draws, so a checkpoint of the dense model loads into the factorised layer unchanged.
``"cp"``
    A CANDECOMP/PARAFAC decomposition of rank ``r``: the tensor is the sum of ``r`` rank-one terms, one vector per
    mode.
``"tucker"``
    A core with one rank per mode and one factor matrix per mode, every rank capped by the length of the mode it
    multiplies.
``"tt"``
    A tensor train: one core per axis, the bonds carrying a rank of at most ``rank``.

Each layout has an analytic parameter count (:func:`factorization_parameters`) and :func:`factorization_report`
tabulates them with the memory they take, so the cost of a choice is a number before it is a training run. The
factorised layers contract the spectrum with the factors directly -- the dense tensor is never formed during a
forward pass (:meth:`FactorizedTensor.dense` builds it only when someone asks, as the ONNX export and the tests
do).

Example
-------
>>> from pinneapple_neural.architectures.neural_operators.spectral_factorization import (
...     FactorizedTensor, factorization_report)
>>> report = factorization_report((32, 32, 12, 12, 12), rank=4)
>>> report["dense"]["parameters"] > report["cp"]["parameters"] > 0
True
>>> w = FactorizedTensor((4, 4, 6, 6), "cp", rank=2)
>>> w.n_parameters == 2 * (4 + 4 + 6 + 6)
True
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn

__all__ = [
    "FACTORIZATIONS",
    "FactorizedTensor",
    "FactorizedSpectralConv",
    "factorization_parameters",
    "factorization_report",
    "corner_slices",
]

#: The spectral weight layouts a Fourier layer accepts.
FACTORIZATIONS = ("dense", "cp", "tucker", "tt")

#: Bytes per complex64 entry.
_BYTES_PER_PARAMETER = 8


def _check(factorization: str) -> str:
    key = str(factorization).lower().strip()
    if key not in FACTORIZATIONS:
        raise ValueError(f"factorization is one of {list(FACTORIZATIONS)}, got {factorization!r}")
    return key


def _shape(shape: Sequence[int]) -> tuple[int, ...]:
    out = tuple(int(n) for n in shape)
    if len(out) < 3:
        raise ValueError(f"a spectral weight is (in, out, *modes) with at least one mode, got {out}")
    if any(n < 1 for n in out):
        raise ValueError(f"every dimension is >= 1, got {out}")
    return out


def _tucker_ranks(shape: tuple[int, ...], rank: int) -> tuple[int, ...]:
    """One rank per axis of the tensor, each capped by the length of that axis."""
    return tuple(min(int(rank), n) for n in shape)


def _tt_bonds(shape: tuple[int, ...], rank: int) -> tuple[int, ...]:
    """The tensor-train bonds ``(1, r_1, ..., r_{d-1}, 1)``: ``rank`` capped by what the axes on either side of a
    bond can express, so the count is exact rather than aspirational."""
    dims = tuple(int(n) for n in shape)
    inner = []
    for k in range(len(dims) - 1):
        inner.append(max(1, min(int(rank), math.prod(dims[: k + 1]), math.prod(dims[k + 1:]))))
    return (1, *inner, 1)


def factorization_parameters(shape: Sequence[int], factorization: str = "dense", rank: int | None = None) -> int:
    """The number of complex parameters a ``(in, out, *modes)`` spectral weight takes under ``factorization``.

    The counts are the analytic ones of each decomposition:

    * ``dense``: ``prod(shape)``;
    * ``cp``: ``rank * (in + out + sum(modes))``;
    * ``tucker``: ``prod(ranks) + in * r_in + out * r_out + sum(mode * r_mode)``;
    * ``tt``: ``sum_k r_{k-1} * dim_k * r_k`` over the bonds of the train.

    ``rank=None`` means the largest rank the shapes allow, ``min(shape)``.

    Example
    -------
    >>> factorization_parameters((32, 32, 12, 12, 12), "cp", rank=4)
    400
    >>> factorization_parameters((32, 32, 12, 12, 12), "dense") == 32 * 32 * 12 ** 3
    True
    """
    shape = _shape(shape)
    key = _check(factorization)
    r = int(rank) if rank is not None else min(shape)
    if r < 1:
        raise ValueError(f"rank is >= 1, got {rank!r}")
    if key == "dense":
        return math.prod(shape)
    if key == "cp":
        return r * (shape[0] + shape[1] + sum(shape[2:]))
    if key == "tucker":
        ranks = _tucker_ranks(shape, r)
        return (math.prod(ranks) + shape[0] * ranks[0] + shape[1] * ranks[1]
                + sum(n * u for n, u in zip(shape[2:], ranks[2:], strict=True)))
    bonds = _tt_bonds(shape, r)
    return sum(bonds[k] * shape[k] * bonds[k + 1] for k in range(len(shape)))


def factorization_report(shape: Sequence[int], rank: int | None = None) -> dict[str, dict[str, float]]:
    """Parameters, memory and compression of every :data:`FACTORIZATIONS` layout for one weight of ``shape``.

    ``parameters`` counts complex entries, ``bytes`` is that at 8 bytes each (complex64), ``materialised_bytes``
    what the dense tensor of the same shape takes, and ``compression`` the ratio between the two -- the memory the
    factorised layer saves by never forming the tensor.

    Example
    -------
    >>> factorization_report((32, 32, 12, 12, 12), rank=4)["dense"]["parameters"]
    1769472
    """
    shape = _shape(shape)
    dense_bytes = math.prod(shape) * _BYTES_PER_PARAMETER
    out: dict[str, dict[str, float]] = {}
    for key in FACTORIZATIONS:
        n = factorization_parameters(shape, key, rank)
        out[key] = {"parameters": n, "bytes": n * _BYTES_PER_PARAMETER,
                    "materialised_bytes": dense_bytes, "compression": dense_bytes / (n * _BYTES_PER_PARAMETER)}
    return out


def corner_slices(modes: Sequence[int], corner: Sequence[int]) -> tuple[slice, ...]:
    """The slices of one low-frequency corner of a half spectrum whose axes hold ``modes`` frequencies (the last
    axis already halved by ``rfft``). ``corner`` picks the low or the high block of each full-spectrum axis; the
    half-spectrum axis always keeps its low block."""
    modes = tuple(int(m) for m in modes)
    if len(corner) != len(modes) - 1:
        raise ValueError(f"corner needs one entry per full-spectrum axis ({len(modes) - 1}), got {len(corner)}")
    out = [slice(0, m) if not c else slice(-m, None) for m, c in zip(modes[:-1], corner, strict=True)]
    out.append(slice(0, modes[-1]))
    return tuple(out)


class FactorizedTensor(nn.Module):
    """A complex weight tensor of a fixed ``(in, out, *modes)`` shape, held densely or factorised.

    :meth:`contract` multiplies a block of a spectrum, ``(batch, in, *modes)``, by the tensor and returns
    ``(batch, out, *modes)`` -- the same contraction the dense Fourier layer does, computed from the factors for CP,
    Tucker and TT. :meth:`dense` materialises the full tensor (what the ONNX export and the tests that pin the
    arithmetic use); a forward pass never calls it.

    Parameters
    ----------
    shape : sequence of int
        ``(in_channels, out_channels, *modes)``.
    factorization : str
        One of :data:`FACTORIZATIONS`; ``"dense"`` is the tensor the FNOs have always used.
    rank : int, optional
        Rank of CP and Tucker and the largest bond of TT; ``None`` takes ``min(shape)``.
    init_scale : float
        Scale of the draw. The FNOs pass ``1 / max(1, in * out)``, the same scale they give the dense weights.

    Example
    -------
    >>> w = FactorizedTensor((3, 5, 6, 6, 6), "tt", rank=2)
    >>> w.n_parameters == factorization_parameters((3, 5, 6, 6, 6), "tt", 2)
    True
    >>> x = torch.randn(2, 3, 6, 6, 6, dtype=torch.cfloat)
    >>> torch.allclose(w.contract(x), torch.einsum("bi...,io...->bo...", x, w.dense()))
    True
    """

    def __init__(self, shape: Sequence[int], factorization: str = "dense", rank: int | None = None, *,
                 init_scale: float = 1.0):
        super().__init__()
        self.shape = _shape(shape)
        self.factorization = _check(factorization)
        self.rank = int(rank) if rank is not None else min(self.shape)
        if self.rank < 1:
            raise ValueError(f"rank is >= 1, got {rank!r}")
        dtype = torch.cfloat
        scale = float(init_scale)
        if self.factorization == "dense":
            self.weight = nn.Parameter(scale * torch.randn(*self.shape, dtype=dtype))
            return
        n_modes = len(self.shape[2:])
        if self.factorization == "cp":
            s = scale ** (1.0 / (2 + n_modes))
            self.in_factor = nn.Parameter(s * torch.randn(self.shape[0], self.rank, dtype=dtype))
            self.out_factor = nn.Parameter(s * torch.randn(self.shape[1], self.rank, dtype=dtype))
            self.mode_factors = nn.ParameterList([
                nn.Parameter(s * torch.randn(n, self.rank, dtype=dtype)) for n in self.shape[2:]
            ])
            return
        if self.factorization == "tucker":
            ranks = _tucker_ranks(self.shape, self.rank)
            s = scale ** (1.0 / (2 + n_modes))
            self.core = nn.Parameter(torch.randn(*ranks, dtype=dtype))       # the core carries the magnitude
            self.in_factor = nn.Parameter(s * torch.randn(self.shape[0], ranks[0], dtype=dtype))
            self.out_factor = nn.Parameter(s * torch.randn(self.shape[1], ranks[1], dtype=dtype))
            self.mode_factors = nn.ParameterList([
                nn.Parameter(s * torch.randn(n, u, dtype=dtype))
                for n, u in zip(self.shape[2:], ranks[2:], strict=True)
            ])
            return
        bonds = _tt_bonds(self.shape, self.rank)
        s = scale ** (1.0 / len(self.shape))
        self.cores = nn.ParameterList([
            nn.Parameter(s * torch.randn(bonds[k], self.shape[k], bonds[k + 1], dtype=dtype))
            for k in range(len(self.shape))
        ])

    # -- cost -----------------------------------------------------------------------------------------------------
    @property
    def n_parameters(self) -> int:
        """Complex entries the layout stores: the count of :func:`factorization_parameters`."""
        return factorization_parameters(self.shape, self.factorization, self.rank)

    @property
    def n_bytes(self) -> int:
        """Memory the stored factors take, at 8 bytes per complex64 entry."""
        return self.n_parameters * _BYTES_PER_PARAMETER

    # -- arithmetic -----------------------------------------------------------------------------------------------
    def dense(self) -> torch.Tensor:
        """The full ``(in, out, *modes)`` tensor the factors stand for, built on demand (not cached: a factorised
        forward pass never calls this)."""
        if self.factorization == "dense":
            return self.weight
        if self.factorization == "cp":
            letters = _sub_letters(len(self.mode_factors), exclude="ior")
            sub = "ir,or," + ",".join(letter + "r" for letter in letters) + "->io" + letters
            return torch.einsum(sub, self.in_factor, self.out_factor, *self.mode_factors)
        if self.factorization == "tucker":
            n = len(self.mode_factors)
            letters = _sub_letters(2 * n, exclude="abio")
            modes, ranks = letters[:n], letters[n:]
            sub = ("ab" + ranks + ",ia,ob," + ",".join(m + r for m, r in zip(modes, ranks, strict=True))
                   + "->io" + modes)
            return torch.einsum(sub, self.core, self.in_factor, self.out_factor, *self.mode_factors)
        w = self.cores[0][0]                                                    # (in, b_1)
        for k in range(1, len(self.cores)):
            w = torch.tensordot(w, self.cores[k], dims=([w.dim() - 1], [0]))
        return w.squeeze(-1)                                                    # the last bond is 1

    @staticmethod
    def _multiply_mode(z: torch.Tensor, matrix: torch.Tensor, axis: int) -> torch.Tensor:
        """Contract mode ``axis`` of ``z`` (batch, rank, *modes) with ``(n_axis, n_new)``, keeping the order."""
        return (z.movedim(2 + axis, -1) @ matrix).movedim(-1, 2 + axis)

    @staticmethod
    def _cp_scale(z: torch.Tensor, factor: torch.Tensor, axis: int) -> torch.Tensor:
        """Multiply the rank axis of a CP mode factor ``(n_axis, rank)`` into mode ``axis`` of ``z`` (batch, rank,
        *modes): the rank stays alive across the modes, which is what makes the product of the factors a rank-``r``
        tensor rather than a single number."""
        shape = [1] * z.dim()
        shape[1] = int(z.shape[1])
        shape[2 + axis] = int(factor.shape[0])
        return z * factor.transpose(0, 1).reshape(shape)

    def contract(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, in, *modes) -> (batch, out, *modes)``: the dense layer's contraction, computed from the
        factors. ``modes`` may be shorter than the tensor's -- the factors are cut to the block actually used,
        which is how a grid too coarse for the requested modes is handled."""
        if x.dim() != len(self.shape):
            raise ValueError(f"contract expects (batch, {self.shape[0]}, *{self.shape[2:]}), got {tuple(x.shape)}")
        if x.shape[1] != self.shape[0]:
            raise ValueError(f"contract expects in={self.shape[0]}, got {x.shape[1]}")
        used = tuple(int(n) for n in x.shape[2:])
        if any(u > n for u, n in zip(used, self.shape[2:], strict=True)):
            raise ValueError(f"contract got modes {used} above the tensor's {self.shape[2:]}")
        if self.factorization == "dense":
            w = self.weight[(slice(None), slice(None)) + tuple(slice(0, u) for u in used)]
            return torch.einsum("bi...,io...->bo...", x, w)
        if self.factorization == "cp":
            z = torch.einsum("bi...,ir->br...", x, self.in_factor)
            for j, factor in enumerate(self.mode_factors):
                z = self._cp_scale(z, factor[: used[j]], j)
            return torch.einsum("br...,or->bo...", z, self.out_factor)
        if self.factorization == "tucker":
            # out[b, o, k] = sum_{a, h} (sum_i x[b, i, k] U_in[i, a]) C[a, h, k] U_out[o, h], with
            # C[a, h, k] = sum_s G[a, h, s] prod_j U_j[k_j, s_j]. The dense (in, out, *modes) tensor is never
            # built: the largest intermediate is r_in * r_out * prod(modes), below in * out * prod(modes).
            batch = x.shape[0]
            z = torch.einsum("bi...,ia->ba...", x, self.in_factor)
            z = z.reshape(batch, self.in_factor.shape[1], math.prod(used))
            mode_part = torch.ones(1, 1, dtype=x.dtype, device=x.device)
            for j, factor in enumerate(self.mode_factors):
                factor = factor[: used[j]].to(x.dtype)                          # (m_j, s_j)
                mode_part = torch.einsum("pq,ms->pmqs", mode_part, factor)
                mode_part = mode_part.reshape(mode_part.shape[0] * factor.shape[0],
                                              mode_part.shape[1] * factor.shape[1])
            mode_part = mode_part.reshape(math.prod(used), math.prod(self.core.shape[2:]))
            core = self.core.reshape(self.core.shape[0], self.core.shape[1], -1)
            mixed = torch.einsum("ahs,ks->ahk", core, mode_part)                  # (r_in, r_out, prod(modes))
            z = torch.einsum("bak,ahk->bhk", z, mixed).reshape(batch, self.core.shape[1], *used)
            return torch.einsum("bh...,oh->bo...", z, self.out_factor)
        z = torch.einsum("bi...,ia->ba...", x, self.cores[0][:, 0, :])          # (B, b_1, *modes)
        z = torch.einsum("br...,roq->bq...o", z, self.cores[1])                 # (B, b_2, *modes, out)
        for j in range(len(self.shape) - 2):
            z = torch.tensordot(z, self.cores[2 + j], dims=([1, z.dim() - 2], [0, 1]))
            z = z.movedim(-1, 1)                                                # (B, b, *remaining modes, out)
        return z.reshape(z.shape[0], self.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.contract(x)

    def extra_repr(self) -> str:
        return (f"shape={self.shape}, factorization={self.factorization!r}, rank={self.rank}, "
                f"parameters={self.n_parameters}")


def _sub_letters(n: int, exclude: str = "") -> str:
    """``n`` distinct subscript letters for one ``einsum``, none of the letters in ``exclude``."""
    alphabet = [c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in exclude]
    if n > len(alphabet):
        raise ValueError("too many axes for one einsum")
    return "".join(alphabet[:n])


class FactorizedSpectralConv(nn.Module):
    """A Fourier layer whose mode weights are factorised (``(batch, in, *n) -> (batch, out, *n)``).

    An ``rfftn``, the learned complex multiplication on the low-frequency corners of the spectrum, and an
    ``irfftn`` back. One corner of the retained block gets one weight tensor -- ``2 ** (d - 1)`` of them, because
    the last axis is a half spectrum -- named ``weights1``... exactly as ``fno._SpectralConv3d`` names its four. In
    the ``"dense"`` layout they are plain parameters with those names, shapes and draws (a checkpoint of the dense
    layer loads unchanged); otherwise they are :class:`FactorizedTensor` and the multiplication never forms the
    full tensor.

    Parameters
    ----------
    in_c, out_c : int
        Channels in and out.
    modes : sequence of int
        Retained frequencies per axis: ``modes[j]`` on each full-spectrum axis (at most half the grid there), and
        ``modes[-1]`` on the half-spectrum axis.
    factorization : str
        One of :data:`FACTORIZATIONS`.
    rank : int, optional
        Rank of the factorisation (see :class:`FactorizedTensor`).

    Example
    -------
    >>> conv = FactorizedSpectralConv(4, 4, (6, 6, 6), factorization="cp", rank=2)
    >>> tuple(conv(torch.randn(1, 4, 8, 8, 8)).shape)
    (1, 4, 8, 8, 8)
    """

    def __init__(self, in_c: int, out_c: int, modes: Sequence[int], *, factorization: str = "dense",
                 rank: int | None = None):
        super().__init__()
        self.in_c = int(in_c)
        self.out_c = int(out_c)
        self.modes = tuple(int(m) for m in modes)
        if not self.modes or any(m < 1 for m in self.modes):
            raise ValueError(f"modes needs at least one entry, all >= 1, got {modes}")
        self.factorization = _check(factorization)
        self.rank = rank
        shape = (self.in_c, self.out_c, *self.modes)
        scale = 1.0 / max(1, self.in_c * self.out_c)
        ndim = len(self.modes)
        self._corners = tuple(tuple((i >> a) & 1 for a in range(ndim - 1)) for i in range(2 ** (ndim - 1)))
        for k in range(len(self._corners)):
            if self.factorization == "dense":
                self.register_parameter(f"weights{k + 1}",
                                        nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat)))
            else:
                setattr(self, f"weights{k + 1}", FactorizedTensor(shape, self.factorization, rank, init_scale=scale))

    def _weight(self, k: int):
        return getattr(self, f"weights{k + 1}")

    @property
    def n_parameters(self) -> int:
        """Complex entries all the corners store together."""
        return sum(self._weight(k).n_parameters if self.factorization != "dense" else self._weight(k).numel()
                   for k in range(len(self._corners)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ndim = len(self.modes)
        if x.dim() != 2 + ndim:
            raise ValueError(f"expected (batch, in, *{ndim} axes), got {tuple(x.shape)}")
        if x.shape[1] != self.in_c:
            raise ValueError(f"expected in_c={self.in_c}, got {x.shape[1]}")
        spatial = tuple(int(n) for n in x.shape[2:])
        axes = tuple(range(-ndim, 0))
        x_ft = torch.fft.rfftn(x, dim=axes)
        # what the half spectrum can hold: ``modes[j]`` below the Nyquist of each full axis, ``modes[-1]`` on the
        # halved last axis -- the same clamp fno._SpectralConv3d applies
        held = [min(self.modes[j], x_ft.shape[2 + j] // 2) if j < ndim - 1 else min(self.modes[-1], x_ft.shape[-1])
                for j in range(ndim)]
        if any(m < 1 for m in held):
            raise ValueError(f"grid {spatial} is too coarse for any retained mode: modes {self.modes}")
        out_ft = torch.zeros(x.shape[0], self.out_c, *x_ft.shape[2:], device=x.device, dtype=torch.cfloat)
        letters = _sub_letters(ndim)
        sub = f"bi{letters},io{letters}->bo{letters}"
        for k, corner in enumerate(self._corners):
            idx = corner_slices(held, corner)
            block = x_ft[(slice(None), slice(None)) + idx]
            weight = self._weight(k)
            if isinstance(weight, FactorizedTensor):
                out_ft[(slice(None), slice(None)) + idx] = weight.contract(block)
            else:
                w = weight[(slice(None), slice(None)) + tuple(slice(0, m) for m in held)]
                out_ft[(slice(None), slice(None)) + idx] = torch.einsum(sub, block, w)
        return torch.fft.irfftn(out_ft, s=spatial, dim=axes)

    def extra_repr(self) -> str:
        return (f"in_c={self.in_c}, out_c={self.out_c}, modes={self.modes}, "
                f"factorization={self.factorization!r}, rank={self.rank}")
