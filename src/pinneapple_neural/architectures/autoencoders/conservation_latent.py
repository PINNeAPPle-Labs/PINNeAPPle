"""Conservation-constrained latent ROM: the conserved quantity lives in the latent coordinates (#636).

A nonlinear-manifold ROM (autoencoder + linear latent dynamics) loses the invariants of the full model: the decoded
field of an unconstrained autoencoder drifts in total mass as soon as the latent map is integrated, because nothing
ties the image of the decoder to a level set of the invariant. This module puts the invariant *inside* the
architecture, in three coupled constraints on the quantity ``g(z) = mass_w . z + mass_b``, the mass read out from
the latent coordinates themselves:

* **constrained encoder** -- ``z = E(x)`` is shifted along ``mass_w`` so that ``g(z) = sum(w * x)`` exactly: the
  code carries the mass of the field it was made from, not an approximation of it learned by a regression. Shape
  stays in the ``|mass_w|``-orthogonal complement, which is where the network does its work.
* **mass-preserving latent update** -- the one-step map is linear, ``z* = K z + b``, and the increment is projected
  onto the hyperplane where ``g`` is constant, ``z' = z* - ((mass_w . (z* - z)) / |mass_w|^2) mass_w``, so
  ``g(z') = g(z)`` to the last bit (two inner products, no tolerance). Integrating that update over ``N`` steps
  keeps ``g`` at its initial value up to floating-point round-off.
* **constrained decoder** -- for any latent ``z`` the decoded field is shifted by a constant so that its discrete
  mass equals ``g(z)``: ``u = D(z) - (sum(w * D(z)) - g(z)) / sum(w)``, hence ``sum(w * u) = g(z)`` by construction,
  not by clamping. A single constant is the whole correction a finite-volume field needs (``w`` are the cell
  volumes); the shape is left to the network.

Each of the three is needed and none is a clamp of the field: the encoder fixes the level, the latent map stays on
it, and the decoder maps that level onto the physical mass, so a rollout cannot leave the conservation manifold
even though the latent dynamics is a coarse linear map.

The mass readout ``mass_w, mass_b`` is the one direction the constraints need, and it is fitted once by least
squares to the encoded snapshots (:meth:`ConservationConstrainedAutoencoder.align_mass_readout`) and then refined
by the reconstruction, since the encoder is projected along it. The same class with ``constrained=False`` drops the
three constraints -- a plain autoencoder with a linear latent map, trained on the same pairs with the same losses
and budget -- which is the baseline the constrained model has to beat on conservation without losing accuracy. That
baseline is also given the explicit mass-consistency loss, so it sees the same supervision and can only approximate
what the constrained model gets exactly.

This is a reference implementation on a small periodic grid with a single linear invariant (mass, or any weighted
sum): one conserved scalar, a uniform time step, no adaptive basis, no time-dependent weights. Per the state of the
art, the model follows

* K. Lee and K. T. Carlberg, "Deep conservation: a latent-dynamics model for exact satisfaction of physical
  conservation laws", AAAI 2021 -- the constrained decoder and the invariant-augmented latent dynamics this
  reproduces in the simplest form;
* K. Lee and K. T. Carlberg, "Model reduction of dynamical systems on nonlinear manifolds using deep convolutional
  autoencoders", J. Comput. Phys. 404 (2020) 108973 -- the autoencoder-ROM (CD-ROM) the latent map comes from;
* E. J. Parish and K. T. Carlberg, "Time-series machine-learning-error estimators for multi-step surrogate models"
  (2023) and the structure-preserving latent-dynamics line (Hernandez et al., J. Comput. Phys. 2021) make the same
  point for energy and symplectic structure: build the invariant into the map, then check it on the rollout.

The conserved weight ``w`` is any positive vector on the cells (``dx`` for a finite-volume grid, mass weights for a
Galerkin discretisation). The checks in :meth:`conservation_checks` are what a trust card reports: the drift of the
invariant along the rollout and, when a reference trajectory is given, the field error at the same horizon.

Measured (``tests/pinneapple_neural/test_conservation_latent_rom.py``): 1-D periodic advection-diffusion on 64
cells, ``c = 1``, ``mu = 0.02``, ROM step 5e-3 s, latent 8, hidden ``(48, 48)``, 3000 one-step pairs, 300 Adam
epochs; each rollout is 500 steps (``t = 2.5``), averaged over four initial conditions never used for training:

===================================  ==============  ======================
quantity                             constrained     unconstrained
===================================  ==============  ======================
relative mass drift over 500 steps   7.1e-15 (max)   6.2e-2 (max)
field error against the full solver  0.069             0.097
one-step field error                 0.055             0.056
===================================  ==============  ======================

The baseline is trained with the same architecture, data, seed, optimiser and losses, and is equally accurate over
one step, so the difference in conservation is the constraints and not the budget. The mass drift of the constrained
model is the round-off of two inner products per step; the drift of the baseline is the latent map slowly leaving
the mass level set, which is what a conservation-constrained formulation is for.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import AEBase, AEOutput
from .dense_ae import _mlp

__all__ = [
    "ConservationConstrainedAutoencoder",
    "conservation_checks",
    "fit_snapshots",
]

_ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "gelu": nn.GELU}


def _weights(cell_weights, input_dim: int, dtype) -> torch.Tensor:
    """The conserved weight vector: ``cell_weights`` if given, otherwise unit cells."""
    if cell_weights is None:
        return torch.ones(input_dim, dtype=dtype)
    w = torch.as_tensor(cell_weights, dtype=dtype).flatten()
    if w.numel() != input_dim:
        raise ValueError(f"cell_weights has {w.numel()} entries, the field has {input_dim}")
    if torch.any(w <= 0):
        raise ValueError("cell_weights must be positive (a negative weight is not a volume or a mass)")
    return w


class ConservationConstrainedAutoencoder(AEBase):
    """Autoencoder ROM whose latent dynamics preserves ``sum(w * u)`` exactly.

    Args:
      input_dim: number of cells (the flattened field dimension).
      latent_dim: bottleneck dimension.
      hidden: hidden widths, encoder only (the decoder mirrors them).
      activation: ``"tanh"``, ``"relu"`` or ``"gelu"``.
      cell_weights: conserved weights on the cells (for example ``dx``); ``None`` means unit cells.
      constrained: ``True`` for the conservation-constrained model; ``False`` is the unconstrained baseline --
        plain encoder, plain decoder and plain linear latent map, everything else identical.
      koopman_weight, pred_weight, conservation_weight: weights of the latent one-step loss, the decoded one-step
        loss and the mass-consistency loss (identically zero for the constrained model, where the encoder already
        carries the mass of the field).

    Contract:
      ``encode(x)`` -> ``z`` with ``latent_mass(z) = mass(x)`` (constrained model);
      ``decode(z)`` -> field with ``mass(u) = latent_mass(z)`` (constrained model);
      ``step(z)`` -> next latent with ``latent_mass`` unchanged (constrained model); ``rollout(z0, steps)``.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden: list[int] | tuple[int, ...] = (64, 64),
        activation: str = "tanh",
        cell_weights=None,
        constrained: bool = True,
        koopman_weight: float = 1.0,
        pred_weight: float = 1.0,
        conservation_weight: float = 1.0,
    ):
        super().__init__()
        act = _ACTIVATIONS.get(str(activation).lower(), nn.Tanh)
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.constrained = bool(constrained)
        self.koopman_weight = float(koopman_weight)
        self.pred_weight = float(pred_weight)
        self.conservation_weight = float(conservation_weight)

        hidden = list(hidden)
        self.encoder = _mlp([self.input_dim, *hidden, self.latent_dim], act(), last_act=False)
        self.decoder = _mlp([self.latent_dim, *reversed(hidden), self.input_dim], act(), last_act=False)

        # latent dynamics: z* = K z + b
        self.K = nn.Parameter(torch.eye(self.latent_dim))
        self.b = nn.Parameter(torch.zeros(self.latent_dim))

        # the conserved quantity, read in latent coordinates: g(z) = mass_w . z + mass_b.
        # Initialised along the sum of the latent directions, which is the mass direction of a linear encoder, and
        # then identified by least squares against the encoded snapshots (``align_mass_readout``), since the shape
        # lives in the complement of this direction. At that point K = I, so the projection changes nothing.
        self.mass_w = nn.Parameter(torch.ones(self.latent_dim))
        self.mass_b = nn.Parameter(torch.zeros(1))

        self.register_buffer("cell_weights", _weights(cell_weights, self.input_dim, torch.get_default_dtype()))

    # ------------------------------------------------------------------ encoding, decoding, mass
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Latent for a field. Constrained: ``latent_mass(encode(x)) == mass(x)`` by construction."""
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=self.K.dtype)
        z = self.encoder(x.reshape(x.shape[0], -1))
        if not self.constrained:
            return z
        w = self.mass_w
        shift = (self.mass(x) - self.latent_mass(z)) / (w @ w)
        return z + shift.unsqueeze(-1) * w

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Field for latent ``z``. Constrained: its weighted sum is ``latent_mass(z)`` by construction."""
        raw = self.decoder(z)
        if not self.constrained:
            return raw
        w = self.cell_weights
        total = torch.sum(raw * w, dim=-1)
        return raw + ((self.latent_mass(z) - total) / torch.sum(w)).unsqueeze(-1)

    def latent_mass(self, z: torch.Tensor) -> torch.Tensor:
        """The conserved quantity in latent coordinates, ``g(z) = mass_w . z + mass_b``, one value per row."""
        return z @ self.mass_w + self.mass_b.reshape(())

    def mass(self, fields: torch.Tensor) -> torch.Tensor:
        """The conserved quantity of a field (or a stack of fields along the last axis)."""
        return torch.sum(torch.as_tensor(fields) * self.cell_weights, dim=-1)

    # ------------------------------------------------------------------ latent dynamics
    def step(self, z: torch.Tensor) -> torch.Tensor:
        """One step of the latent map; the constrained model keeps ``latent_mass`` fixed exactly."""
        z_next = z @ self.K.t() + self.b
        if not self.constrained:
            return z_next
        w = self.mass_w
        increment = z_next - z
        shift = (increment @ w) / (w @ w)
        return z_next - shift.unsqueeze(-1) * w

    @torch.no_grad()
    def rollout(self, z0: torch.Tensor, steps: int) -> torch.Tensor:
        """Latent trajectory ``(B, steps + 1, latent_dim)`` from ``z0``."""
        z = z0
        out = [z]
        for _ in range(int(steps)):
            z = self.step(z)
            out.append(z)
        return torch.stack(out, dim=1)

    @torch.no_grad()
    def decode_rollout(self, x0: torch.Tensor, steps: int) -> torch.Tensor:
        """Decoded trajectory ``(B, steps + 1, input_dim)`` from the field ``x0``."""
        z0 = self.encode(x0)
        latent = self.rollout(z0, steps).reshape(-1, self.latent_dim)
        return self.decode(latent).reshape(z0.shape[0], int(steps) + 1, self.input_dim)

    # ------------------------------------------------------------------ training
    @torch.no_grad()
    def align_mass_readout(self, x, *, ridge: float = 1e-10) -> float:
        """Least-squares fit of ``g(z) = mass_w . z + mass_b`` to the mass of the given fields.

        ``mass_w`` is the direction the encoder is projected along, so it decides how much room the network keeps
        for the shape: a ridge least-squares fit of ``g(encoder(x))`` to ``mass(x)`` -- the EDMD-style solve the
        Koopman autoencoder also uses for its operator -- puts it along the direction the untrained encoder already
        uses for the mass, instead of leaving it to gradient noise. Returns the relative residual of the fit.
        """
        x = torch.as_tensor(x, dtype=self.K.dtype).reshape(-1, self.input_dim)
        z = self.encode(x)
        target = self.mass(x)
        design = torch.cat([z, torch.ones(z.shape[0], 1, dtype=z.dtype, device=z.device)], dim=1)
        gram = design.t() @ design + float(ridge) * torch.eye(design.shape[1], dtype=z.dtype, device=z.device)
        coef = torch.linalg.solve(gram, design.t() @ target)
        self.mass_w.copy_(coef[:self.latent_dim].to(self.mass_w.dtype))
        self.mass_b.copy_(coef[self.latent_dim:].to(self.mass_b.dtype))
        residual = torch.linalg.norm(design @ coef - target) / torch.clamp(torch.linalg.norm(target), min=1e-30)
        return float(residual)

    def forward(self, x: torch.Tensor, *, x_next: torch.Tensor | None = None) -> AEOutput:
        """Reconstruction always; with ``x_next`` the one-step (or multi-step) latent and decoded losses.

        ``x_next`` is ``(B, n)`` for one-step supervision or ``(B, H, n)`` for a window of ``H``: the latent map is
        integrated for ``H`` steps and every decoded step is compared with its field, which is what makes the
        operator accurate over a long rollout rather than over one step only.
        """
        z = self.encode(x)
        x_hat = self.decode(z)
        losses = self.loss_from_parts(x_hat=x_hat, z=z, x=x)
        extras: dict[str, torch.Tensor] = {"K": self.K, "latent_mass": self.latent_mass(z)}

        if x_next is not None:
            seq = torch.as_tensor(x_next)
            if seq.dim() == 3:
                seq = seq.reshape(x.shape[0], seq.shape[1], -1)
            else:
                seq = seq.reshape(x.shape[0], 1, -1)
            steps = seq.shape[1]

            z_step = z
            latent = x.new_zeros(())
            pred = x.new_zeros(())
            fields = []
            for k in range(steps):
                z_step = self.step(z_step)
                field = self.decode(z_step)
                fields.append(field)
                latent = latent + torch.mean((self.encode(seq[:, k, :]) - z_step) ** 2)
                pred = pred + torch.mean((seq[:, k, :] - field) ** 2)

            losses["latent"] = latent / steps
            losses["pred"] = pred / steps
            losses["total"] = (losses["total"] + self.koopman_weight * losses["latent"]
                               + self.pred_weight * losses["pred"])
            extras.update({"z_pred": z_step, "x_pred": fields[-1]})

        return AEOutput(x_hat=x_hat, z=z, losses=losses, extras=extras)

    def loss_from_parts(self, *, x_hat, z, x) -> dict[str, torch.Tensor]:
        """Reconstruction, plus the mass consistency of the code (identically zero when ``constrained``)."""
        recon = torch.mean((x_hat - x) ** 2)
        mass = torch.mean((self.latent_mass(z) - self.mass(x)) ** 2)
        return {"recon": recon, "mass": mass, "total": recon + self.conservation_weight * mass}

    # ------------------------------------------------------------------ physics checks
    def conservation_checks(
        self,
        fields,
        *,
        reference=None,
        mass_tolerance: float = 1e-6,
        error_tolerance: float | None = None,
    ) -> list[dict]:
        """Checks of a decoded trajectory (trust-card style ``code`` / ``status`` / ``detail``).

        ``fields`` is ``(steps + 1, n)`` or ``(B, steps + 1, n)``; ``reference`` the full-solver trajectory of the
        same shape. The mass check is the relative drift of ``sum(w * u)`` against its own initial value, the
        reference check the same against the reference mass, and the error check the relative space-time L2 error.
        """
        return conservation_checks(
            fields,
            cell_weights=self.cell_weights,
            reference=reference,
            mass_tolerance=mass_tolerance,
            error_tolerance=error_tolerance,
        )


def conservation_checks(
    fields,
    *,
    cell_weights=None,
    reference=None,
    mass_tolerance: float = 1e-6,
    error_tolerance: float | None = None,
) -> list[dict]:
    """Physics checks of a trajectory against its own invariant and, if given, against a reference trajectory.

    The invariant is ``sum(w * u)`` on the last axis; its relative drift is ``max_k |M_k - M_0| / |M_0|``. The
    field error is ``||u - ref|| / ||ref||`` over the whole trajectory (space and time), the same reduction the
    reduced-order workflow reports.
    """
    u = torch.as_tensor(fields, dtype=torch.float64)
    n = u.shape[-1]
    w = _weights(cell_weights, n, torch.float64) if cell_weights is not None else torch.ones(n, dtype=torch.float64)
    m = torch.sum(u * w, dim=-1)
    m0 = m[..., :1]
    scale = torch.clamp(m0.abs(), min=torch.finfo(torch.float64).tiny)
    drift = float(torch.max((m - m0).abs() / scale))

    checks = [{
        "code": "latent.mass",
        "status": "pass" if drift <= mass_tolerance else "fail",
        "value": drift,
        "detail": f"mass drift {drift:.3g} over {u.shape[-2] - 1} steps (<= {mass_tolerance:g})",
    }]
    if reference is not None:
        r = torch.as_tensor(reference, dtype=torch.float64)
        mr = torch.sum(r * w, dim=-1)
        ref_drift = float(torch.max((m - mr[..., :1]).abs() / torch.clamp(mr[..., :1].abs(),
                                                                          min=torch.finfo(torch.float64).tiny)))
        checks.append({
            "code": "latent.mass_reference",
            "status": "pass" if ref_drift <= mass_tolerance else "fail",
            "value": ref_drift,
            "detail": f"mass drift against the full solver {ref_drift:.3g} (<= {mass_tolerance:g})",
        })
        err = float(torch.linalg.norm(u - r) / torch.linalg.norm(r))
        status = "pass" if (error_tolerance is None or err <= error_tolerance) else "fail"
        detail = f"relative field error {err:.3g}"
        if error_tolerance is not None:
            detail += f" (<= {error_tolerance:g})"
        checks.append({"code": "latent.field", "status": status, "value": err, "detail": detail})
    return checks


def fit_snapshots(
    model: AEBase,
    x0,
    x1,
    *,
    epochs: int = 600,
    lr: float = 2e-3,
    batch_size: int = 64,
    seed: int = 0,
) -> list[float]:
    """Train an autoencoder ROM on snapshot pairs ``(x0[k], x1[k])`` with Adam.

    ``x1`` may be ``(B, n)`` (one step ahead) or ``(B, H, n)`` (a window of ``H`` fields) for multi-step
    supervision. The minibatches are drawn from a local generator, so the same seed gives the same run whatever the
    global RNG state is: two models compared at equal budget see the same pairs in the same order.
    """
    x0 = torch.as_tensor(x0, dtype=model.K.dtype)
    x1 = torch.as_tensor(x1, dtype=model.K.dtype)
    x0 = x0.reshape(x0.shape[0], -1)
    x1 = x1.reshape(x1.shape[0], *x1.shape[1:-1], -1)
    gen = torch.Generator().manual_seed(int(seed))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[float] = []
    model.train()
    for _ in range(int(epochs)):
        order = torch.randperm(x0.shape[0], generator=gen)
        total = 0.0
        for start in range(0, x0.shape[0], batch_size):
            idx = order[start:start + batch_size]
            out = model(x0[idx], x_next=x1[idx])
            loss = out.losses["total"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * idx.numel()
        history.append(total / x0.shape[0])
    model.eval()
    return history
