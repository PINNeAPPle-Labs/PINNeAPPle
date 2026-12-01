"""LatentPINN: a physics-informed network that takes the *code* of an instance, not just its coordinates.

The problem this solves is the one a plain PINN cannot: a PINN is trained for **one** instance of a PDE (one
coefficient field, one geometry, one set of boundary data), and a new instance means a new training run. A surrogate
trained on solved instances avoids the retraining but needs those solutions, and interpolates between them.

LatentPINN splits the difference, following Taufik & Alkhalifah, *LatentPINNs: Generative physics-informed neural
networks via a latent representation learning* (arXiv:2305.07671, 2023; they use a latent diffusion model for the
first stage, an autoencoder here):

1. **Stage 1** -- an autoencoder is trained on the *varying input* of the family (an initial condition, a coefficient
   field, boundary data). It maps an instance to a code ``z`` and back. No solution of the PDE is involved.
2. **Stage 2** -- a PINN :math:`\\hat u(x, t, z)` is trained on the PDE residual, sampled over a batch of codes drawn
   from that latent space, so the residual has to hold for every instance in the family rather than for one. The code
   is pinned to its instance by one condition at the coordinates where the input is known
   (:class:`.residuals.anchor_condition`), and by whatever other conditions the problem has (boundary values,
   measurements).

After stage 2 a **new instance costs one encoder pass**: encode the input, predict. No retraining. And because the
code is the only thing a solved instance differs by, an inverse problem is a search in the latent space:
:meth:`LatentPINN.search_latent_code` fits ``z`` to observations and decodes it back to the input that produced them.

The two stages are kept apart on purpose: the encoder is frozen in stage 2 (``train_encoder=False``), because a
residual-only loss lets an encoder trained jointly with the trunk collapse every instance into the loss's trivial
minimiser (``u = 0``). Freezing is what the paper does as well.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from ..autoencoders.base import AEBase
from ..autoencoders.dense_ae import DenseAutoencoder
from .residuals import ResidualTarget

if TYPE_CHECKING:  # pragma: no cover - annotation only
    from pinneapple_physics.symbolic_pde import SymbolicPDE

_ACTIVATIONS = {"tanh": nn.Tanh, "gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}


def infer_latent_dim(encoder: nn.Module) -> int:
    """The width of ``encoder``'s code, read from the first layer of its decoder.

    ``AEBase`` does not require subclasses to store their latent width, so it is read off the decoder's input size --
    which every autoencoder in ``pinneapple_neural.architectures.autoencoders`` has.
    """
    decoder = getattr(encoder, "decoder", None)
    if isinstance(decoder, nn.Sequential):
        for layer in decoder:
            if isinstance(layer, nn.Linear):
                return int(layer.in_features)
    latent = getattr(encoder, "latent_dim", None)
    if latent is not None:
        return int(latent)
    for module in (decoder or encoder).modules():
        if isinstance(module, nn.Linear):
            return int(module.in_features)
    raise ValueError(  # pragma: no cover - only for an encoder with no linear layer at all
        f"Cannot infer the latent width of {type(encoder).__name__}: pass latent_dim= explicitly."
    )


class LatentPINN(nn.Module):
    """A PINN whose input is ``(coordinates, latent code)``.

    Parameters
    ----------
    input_dim:
        Length of the flattened varying input the autoencoder compresses (e.g. the number of grid points the initial
        condition is sampled at).
    latent_dim:
        Width of the code. ``None`` reads it off ``encoder``.
    encoder:
        An :class:`~pinneapple_neural.architectures.autoencoders.base.AEBase` trained in stage 1. When omitted, a
        :class:`~pinneapple_neural.architectures.autoencoders.dense_ae.DenseAutoencoder` is built with
        ``latent_dim`` and ``encoder_hidden``, and :func:`fit_autoencoder` trains it.
    coord_dim:
        Number of coordinates the trunk takes ``(x, t)`` is 2.
    out_dim:
        Components of the predicted field.

    Notes
    -----
    ``forward`` accepts the code in three shapes, which is what makes it usable for a grid sweep and for a batch of
    instances without a loop:

    * ``z (latent_dim,)`` -- one instance, broadcast over every coordinate;
    * ``z (M, latent_dim)`` -- one code per coordinate (the collocation batch of a training step, where the points of
      several instances are interleaved);
    * ``z (B, latent_dim)`` with ``coords (M, coord_dim)`` -- every code against every coordinate, returning
      ``(B, M, out_dim)``. When ``B == M`` the two readings agree on the shapes and disagree on the meaning, so the
      per-point one wins by default; ``forward(coords, z, broadcast=True)`` asks for the batch reading
      explicitly, which is what the training loop does for the conditions.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int | None = None,
        *,
        coord_dim: int = 2,
        hidden_dim: int = 32,
        n_layers: int = 3,
        out_dim: int = 1,
        activation: str = "tanh",
        encoder: AEBase | None = None,
        encoder_hidden: tuple[int, ...] = (64,),
    ) -> None:
        super().__init__()
        if encoder is None:
            if latent_dim is None:
                raise ValueError("LatentPINN needs two of input_dim, latent_dim and encoder.")
            encoder = DenseAutoencoder(int(input_dim), int(latent_dim), hidden=list(encoder_hidden))
        self.encoder: AEBase = encoder
        self.latent_dim = int(latent_dim if latent_dim is not None else infer_latent_dim(encoder))
        self.input_dim = int(input_dim)
        self.coord_dim = int(coord_dim)
        self.out_dim = int(out_dim)

        act = _ACTIVATIONS.get(str(activation).lower(), nn.Tanh)
        layers: list[nn.Module] = [nn.Linear(self.coord_dim + self.latent_dim, hidden_dim), act()]
        for _ in range(max(int(n_layers) - 2, 0)):
            layers += [nn.Linear(hidden_dim, hidden_dim), act()]
        layers.append(nn.Linear(hidden_dim, self.out_dim))
        self.trunk = nn.Sequential(*layers)

    # -- the encoder defines what a code means ---------------------------------------------------
    def encode(self, instance: torch.Tensor) -> torch.Tensor:
        """``(n, input_dim)`` varying inputs -> ``(n, latent_dim)`` codes."""
        return self.encoder.encode(instance)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """``(n, latent_dim)`` codes -> the ``(n, input_dim)`` input each one stands for."""
        return self.encoder.decode(z)

    # -- the trunk -------------------------------------------------------------------------------
    def forward(
        self,
        coords: torch.Tensor,
        z: torch.Tensor | None = None,
        *,
        broadcast: bool | None = None,
    ) -> torch.Tensor:
        """Predict the field at ``coords`` for the code(s) ``z`` -- see the class docstring for the shapes.

        ``broadcast`` decides how a 2-D ``z`` is paired with ``coords`` when the two happen to have the same number of
        rows: ``None`` (the default) reads that as one code per coordinate, ``True`` always treats ``z`` as a batch of
        codes and returns ``(B, M, out_dim)``, ``False`` always requires the rows to line up. Pass ``True`` when the
        coincidence of sizes is not a pairing -- a condition evaluated at as many coordinates as there are codes is
        exactly that case.
        """
        if coords.ndim != 2 or coords.shape[1] != self.coord_dim:
            raise ValueError(f"LatentPINN expects coords of shape (M, {self.coord_dim}), got {tuple(coords.shape)}.")
        if z is None:
            z = torch.zeros(self.latent_dim, device=coords.device, dtype=coords.dtype)
        z = torch.as_tensor(z, device=coords.device, dtype=coords.dtype)

        if z.ndim == 1:
            if z.shape[0] != self.latent_dim:
                raise ValueError(f"LatentPINN: a single code must have {self.latent_dim} entries, got {z.shape[0]}.")
            return self.trunk(torch.cat([coords, z.unsqueeze(0).expand(coords.shape[0], -1)], dim=-1))

        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"LatentPINN: z must be ({self.latent_dim},) or (n, {self.latent_dim}), got {tuple(z.shape)}."
            )
        paired = (z.shape[0] == coords.shape[0]) if broadcast is None else not broadcast
        if paired:
            if z.shape[0] != coords.shape[0]:
                raise ValueError(
                    f"LatentPINN: {z.shape[0]} codes for {coords.shape[0]} coordinates with broadcast=False."
                )
            return self.trunk(torch.cat([coords, z], dim=-1))
        # every code against every coordinate -> (B, M, out_dim)
        mixed = torch.cat([coords.unsqueeze(0).expand(z.shape[0], -1, -1),
                           z.unsqueeze(1).expand(-1, coords.shape[0], -1)], dim=-1)
        return self.trunk(mixed)

    # -- a new instance: encode, then predict ----------------------------------------------------
    def forward_batch(self, batch: dict[str, Any]) -> torch.Tensor:
        """Dict-based interface used by the Arena / PINNAdapter: ``{"x": (M, coord_dim), "z": ...}``."""
        coords = batch.get("x") if batch.get("x") is not None else batch.get("x_col")
        if coords is None:
            raise KeyError("LatentPINN.forward_batch requires 'x' (or 'x_col') in the batch.")
        return self(coords, batch.get("z"))

    def solve(self, instance: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """The field of a new instance without retraining: encode the input, predict where asked.

        ``instance`` is ``(input_dim,)`` or ``(1, input_dim)``; ``coords`` is ``(M, coord_dim)``. Returns
        ``(M, out_dim)``.
        """
        batch = torch.as_tensor(instance, device=coords.device, dtype=coords.dtype).reshape(1, -1)
        z = self.encode(batch).reshape(-1)
        with torch.no_grad():
            return self.forward(coords, z)

    # -- an inverse problem: search the latent space ---------------------------------------------
    def search_latent_code(
        self,
        coords: torch.Tensor,
        values: torch.Tensor,
        *,
        n_starts: int = 4,
        steps: int = 300,
        lr: float = 0.05,
        seed: int = 0,
    ) -> LatentCodeSolution:
        """Recover the instance behind observations by fitting its code, then decoding it.

        A few thousand observations of ``u`` at ``coords`` are enough: gradient descent on ``z`` alone (the trunk is
        frozen), from ``n_starts`` random starting codes, keeping the best. The answer is the decoded input, i.e. the
        instance itself -- an inverse problem solved by search in a space whose dimension does not grow with the
        number of unknowns of the field.
        """
        return search_latent_code(self, coords, values, n_starts=n_starts, steps=steps, lr=lr, seed=seed)


# ---------------------------------------------------------------------------
# Stage 1: the latent representation
# ---------------------------------------------------------------------------

def fit_autoencoder(
    encoder: AEBase,
    instances: torch.Tensor,
    *,
    epochs: int = 300,
    lr: float = 1e-3,
    batch_size: int | None = None,
    seed: int = 0,
    log_every: int = 0,
) -> list[float]:
    """Stage 1: compress the family's varying input into a code.

    Uses the autoencoder's own contract -- ``forward(x).losses["total"]`` from
    :class:`~pinneapple_neural.architectures.autoencoders.base.AEBase` -- so every autoencoder in
    ``pinneapple_neural.architectures.autoencoders`` (dense, 2-D convolutional, VAE, Koopman) trains through the same
    call, with whatever reconstruction or regularisation term it defines. Returns the mean loss per epoch.
    """
    instances = torch.as_tensor(instances)
    if instances.ndim != 2:
        raise ValueError(f"fit_autoencoder expects (n, input_dim) instances, got {tuple(instances.shape)}.")
    size = int(batch_size or instances.shape[0])
    gen = torch.Generator().manual_seed(int(seed))
    opt = torch.optim.Adam(encoder.parameters(), lr=float(lr))
    history: list[float] = []
    encoder.train()
    for epoch in range(int(epochs)):
        order = torch.randperm(instances.shape[0], generator=gen)
        total, seen = 0.0, 0
        for start in range(0, instances.shape[0], size):
            batch = instances[order[start:start + size]]
            loss = encoder(batch).losses["total"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * batch.shape[0]
            seen += batch.shape[0]
        history.append(total / max(seen, 1))
        if log_every and (epoch + 1) % int(log_every) == 0:
            print(f"  ae epoch {epoch + 1:5d}/{epochs}  loss {history[-1]:.4e}", flush=True)
    encoder.eval()
    return history


# ---------------------------------------------------------------------------
# Stage 2: the physics in latent space
# ---------------------------------------------------------------------------

@dataclass
class LatentPINNHistory:
    """Per-epoch losses of :func:`fit_latent_pinn`; ``conditions`` is keyed by each condition's name."""
    total: list[float] = field(default_factory=list)
    residual: list[float] = field(default_factory=list)
    solution: list[float] = field(default_factory=list)
    conditions: dict[str, list[float]] = field(default_factory=dict)

    @property
    def epochs(self) -> int:
        return len(self.total)


class _LatentTrunk(nn.Module):
    """``coords -> model(coords, z)`` with the batch's codes held here, so ``SymbolicPDE`` can differentiate it.

    ``SymbolicPDE.to_residual_fn`` wants a callable of the coordinates alone (it differentiates with respect to them
    and nothing else); the code is data for a given step, not an input to differentiate. This adapter carries the
    step's codes so the callable is built once instead of once per step.
    """

    def __init__(self, model: LatentPINN) -> None:
        super().__init__()
        self.model = model
        self.z_rows: torch.Tensor | None = None

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if self.z_rows is None:  # pragma: no cover - set by the training loop before every call
            raise RuntimeError("_LatentTrunk was called before its codes were set.")
        return self.model(coords, self.z_rows, broadcast=False)


def fit_latent_pinn(
    model: LatentPINN,
    pde: SymbolicPDE,
    sample_instance: Any,
    *,
    collocation: torch.Tensor | Any,
    conditions: tuple[ResidualTarget, ...] = (),
    n_instances: int = 4,
    epochs: int = 300,
    lr: float = 1e-3,
    weight_residual: float = 1.0,
    sample_solution: Any = None,
    weight_solution: float = 1.0,
    train_encoder: bool = False,
    seed: int = 0,
    log_every: int = 0,
) -> LatentPINNHistory:
    """Stage 2: train the trunk on the PDE residual over a distribution of latent codes.

    Every step draws ``n_instances`` inputs from ``sample_instance``, encodes them (the decoder is frozen by
    default), and evaluates the residual at collocation points whose codes are taken from that batch -- so one step
    sees several instances and the trunk is asked to satisfy the PDE for all of them at once. Nothing here needs a
    solution of the PDE.

    Parameters
    ----------
    pde:
        A :class:`SymbolicPDE` with the default ``grad_method="autograd"``: the residual is differentiated through the
        trunk at scattered collocation points.
    sample_instance:
        ``sample_instance(generator) -> (n, input_dim)``, the varying input of the family. Called once per step.
    collocation:
        ``(M, coord_dim)`` points, or a callable ``collocation(generator) -> (M, coord_dim)`` resampled each step.
    conditions:
        The conditions that pin a code to its instance -- at least one, or the residual alone leaves ``z`` free to
        mean nothing. See :func:`.residuals.anchor_condition` and :func:`.residuals.value_condition`.
    sample_solution:
        Optional ``sample_solution(inputs, points) -> (M, out_dim)``: the *known solution* of those instances at those
        points. When given, the run is also trained against it, at the same points, in the same batches, with
        ``weight_solution``. With ``weight_residual=0`` this makes the run the **data-only baseline** the physics
        version is compared against: same model, same budget, solutions instead of the residual.
    train_encoder:
        Keep ``False`` (the default) unless the autoencoder was pre-trained and you deliberately want it to move: a
        residual-only loss collapses a jointly trained encoder.

    Returns
    -------
    LatentPINNHistory with one entry per epoch.
    """
    if not conditions:
        raise ValueError(
            "fit_latent_pinn needs at least one condition (see anchor_condition / value_condition): the PDE residual "
            "alone does not tie a latent code to the instance it stands for."
        )
    generator = torch.Generator().manual_seed(int(seed))
    history = LatentPINNHistory(conditions={c.name: [] for c in conditions})

    for parameter in model.encoder.parameters():
        parameter.requires_grad_(bool(train_encoder))
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=float(lr))

    adapter = _LatentTrunk(model)
    residual_fn = pde.to_residual_fn(adapter)          # built once; the codes move, the callable does not

    model.train()
    if not train_encoder:
        model.encoder.eval()

    t0 = time.time()
    for epoch in range(int(epochs)):
        inputs = sample_instance(generator)
        inputs = torch.as_tensor(inputs)
        if inputs.shape[0] != int(n_instances):
            raise ValueError(
                f"sample_instance returned {inputs.shape[0]} instances, expected n_instances={n_instances}."
            )
        z = model.encode(inputs)                                       # (n_instances, latent_dim)

        points = collocation(generator) if callable(collocation) else collocation
        points = torch.as_tensor(points)
        pick = torch.randint(0, z.shape[0], (points.shape[0],), generator=generator)
        adapter.z_rows = z[pick]
        residual = residual_fn(points)                                 # (M, 1)

        loss_residual = torch.mean(residual ** 2)
        total = float(weight_residual) * loss_residual
        loss_solution = None
        if sample_solution is not None:
            target = torch.as_tensor(sample_solution(inputs[pick], points)).reshape(points.shape[0], -1)
            prediction = model(points, z[pick], broadcast=False)
            if prediction.shape[-1] != target.shape[-1]:
                raise ValueError(
                    f"sample_solution returned {target.shape[-1]} components, the model predicts "
                    f"{prediction.shape[-1]}."
                )
            loss_solution = torch.mean((prediction - target) ** 2)
            total = total + float(weight_solution) * loss_solution
        per_condition: dict[str, torch.Tensor] = {}
        for condition in conditions:
            value = condition(model(condition.coords, z, broadcast=True), z)
            per_condition[condition.name] = value
            total = total + value

        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()

        history.total.append(float(total.detach()))
        history.residual.append(float(loss_residual.detach()))
        if loss_solution is not None:
            history.solution.append(float(loss_solution.detach()))
        for name, value in per_condition.items():
            history.conditions[name].append(float(value.detach()))
        if log_every and (epoch + 1) % int(log_every) == 0:
            print(
                f"  latent epoch {epoch + 1:5d}/{epochs}  total {history.total[-1]:.4e}  "
                f"residual {history.residual[-1]:.4e}  {time.time() - t0:5.0f}s",
                flush=True,
            )
    adapter.z_rows = None
    return history


# ---------------------------------------------------------------------------
# Inverse problems
# ---------------------------------------------------------------------------

@dataclass
class LatentCodeSolution:
    """The result of a latent search: the code, the input it decodes to, and how well it matches the observations."""
    z: torch.Tensor
    instance: torch.Tensor
    mismatch: float
    history: list[float] = field(default_factory=list)


def search_latent_code(
    model: LatentPINN,
    coords: torch.Tensor,
    values: torch.Tensor,
    *,
    n_starts: int = 4,
    steps: int = 300,
    lr: float = 0.05,
    seed: int = 0,
) -> LatentCodeSolution:
    """Fit a latent code to observations: ``min_z || model(coords, z) - values ||²``, from ``n_starts`` starts.

    The trunk and the decoder are frozen; only ``z`` moves, which is what makes this a search in a space of
    ``latent_dim`` numbers rather than an identification of the whole field. Returns the best code found, the input
    it decodes to (the instance that produced the observations), and the remaining mismatch.
    """
    coords = torch.as_tensor(coords)
    target = torch.as_tensor(values, device=coords.device, dtype=coords.dtype)
    target = target.reshape(coords.shape[0], -1)
    gen = torch.Generator().manual_seed(int(seed))
    best: LatentCodeSolution | None = None
    for _ in range(max(int(n_starts), 1)):
        z = torch.nn.Parameter(torch.randn(model.latent_dim, generator=gen))
        opt = torch.optim.Adam([z], lr=float(lr))
        history: list[float] = []
        for _ in range(int(steps)):
            prediction = model(coords, z).reshape(coords.shape[0], -1)
            loss = torch.mean((prediction - target) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append(float(loss))
        candidate = LatentCodeSolution(
            z=z.detach().reshape(-1), instance=model.decode(z.detach().reshape(1, -1)).reshape(-1),
            mismatch=history[-1], history=history,
        )
        if best is None or candidate.mismatch < best.mismatch:
            best = candidate
    assert best is not None
    return best


__all__ = [
    "LatentPINN",
    "LatentPINNHistory",
    "LatentCodeSolution",
    "fit_autoencoder",
    "fit_latent_pinn",
    "infer_latent_dim",
    "search_latent_code",
]
