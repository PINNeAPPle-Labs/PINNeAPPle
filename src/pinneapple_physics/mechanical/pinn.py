"""The learned response: the forward PINN through the solver, the inverse PINN through the trainer, both as a response.

The point of putting these here is not that a network is the right tool for a linear oscillator -- it is not, a
closed form costs microseconds -- but that the verification layer should be able to say what a learned response is
worth **in the same terms as the numerical ones**. Both functions return a :class:`~.response.Response` carrying
displacement, velocity and acceleration, so :func:`pinneapple_veriphysics.structural_dynamics.verify` runs on them
without knowing a network was involved.

Two routes, both library calls and neither a training loop written here:

* :func:`forward_pinn` builds the problem as an :class:`~pinneapple_physics.biology.ode_system.ODESystem` (the
  library's symbolic ODE form), asks it for a ``reaction_kinetics_network`` problem specification and solves it with
  ``pp.solve(problem, "pinn")``. Velocity is the second state the network predicts; acceleration is the derivative of
  that prediction, taken by autograd through the network -- not recomputed from the equation, which would make the
  residual check vacuous.
* :func:`inverse_pinn` hands the physics to :class:`pinneapple_neural.trainer.inverse_pinn.InversePINN`, which
  optimises the network weights and the unknown physical parameters together against sparse sensor readings.

Why ``modified_mlp`` is the default architecture
------------------------------------------------
Measured on the free response of ``M = 1 kg, C = 0.5 N.s/m, K = 10 N/m`` over 6 s, 300 sensors, 2000 epochs: a plain
tanh MLP reaches ``K = 8.63`` and ``C = 1.14`` (truth 10 and 0.5) and a SIREN does not converge at all, while
``modified_mlp`` reaches ``K = 10.21`` and ``C = 0.46``. A tanh network has to represent five oscillation cycles and
its spectral bias works against the high harmonics of a decaying sinusoid; the modified MLP's input embedding does not.
The default is the architecture that was measured to work, and the measurement is here so it can be repeated.

What this module does not claim
-------------------------------
A learned response is not better than the closed form on this problem, and the verification report usually says so:
:func:`forward_pinn` on a 1500-epoch budget produces a residual of about 4 % of the force scale and fails the
reference, frequency and phase checks. That is the report working, not a defect of the module -- raise the budget and
watch the numbers fall.
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .mass_spring_damper import MassSpringDamper
from .response import Response

__all__ = ["PINNFit", "forward_pinn", "inverse_pinn"]


@dataclass(frozen=True)
class PINNFit:
    """A learned response, what it cost to learn, and -- for the inverse case -- what it identified."""

    response: Response
    identified: dict[str, float] = field(default_factory=dict)
    wall_time_s: float = 0.0
    epochs: int = 0
    history: dict[str, Any] = field(default_factory=dict)
    model: Any = None
    solution: Any = None
    meta: dict[str, Any] = field(default_factory=dict)

    def errors_against(self, system: MassSpringDamper) -> dict[str, float]:
        """Relative error of each identified parameter against ``system`` -- only for a known answer."""
        out = {}
        for name, value in self.identified.items():
            truth = float(getattr(system, name, float("nan")))
            if math.isfinite(truth) and truth != 0:
                out[name] = abs(value - truth) / abs(truth)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"response": self.response.to_dict(), "identified": dict(self.identified),
                "wall_time_s": self.wall_time_s, "epochs": self.epochs, "meta": dict(self.meta)}

    def __str__(self) -> str:
        head = f"PINNFit({self.response}, {self.epochs} epochs, {self.wall_time_s:.1f} s)"
        if not self.identified:
            return head
        return head + "; identified " + ", ".join(f"{k}={v:.6g}" for k, v in self.identified.items())


def _system_ode(system: MassSpringDamper):
    """The component as the library's symbolic ODE system (states ``u`` and ``v``)."""
    from pinneapple_physics.biology.ode_system import ODESystem

    return ODESystem.from_strings(
        f"msd:{system.name}",
        {"u": "v", "v": "(-c*v - k*u + f)/m"},
        {"u": system.initial_displacement, "v": system.initial_velocity},
        {"m": system.mass, "c": system.damping, "k": system.stiffness, "f": 0.0},
    )


def _model_output(model: Any, t):
    """``model(t)`` as a tensor: the registered architectures return a ``ModelOutput`` wrapper."""
    out = model(t)
    return out.y if hasattr(out, "y") else out


def _channels_from_model(model: Any, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``u``, ``v`` and ``a`` from a network that predicts ``u`` (and optionally ``v``), with autograd derivatives."""
    import torch

    grid = torch.tensor(np.asarray(t, dtype=np.float32).reshape(-1, 1), requires_grad=True)
    y = _model_output(model, grid)
    if y.ndim == 1:
        y = y[:, None]
    u = y[:, 0]
    du = torch.autograd.grad(u, grid, torch.ones_like(u), create_graph=True)[0][:, 0]
    if y.shape[1] > 1:                              # the problem carries velocity as a second field
        v = y[:, 1]
        dv = torch.autograd.grad(v, grid, torch.ones_like(v), create_graph=True)[0][:, 0]
        acc = dv
    else:
        v = du
        acc = torch.autograd.grad(du, grid, torch.ones_like(du), create_graph=True)[0][:, 0]
    with torch.no_grad():
        return (u.detach().double().numpy(), v.detach().double().numpy(), acc.detach().double().numpy())


def forward_pinn(system: MassSpringDamper, t_end: float, *, epochs: int = 3000, n_collocation: int = 1024,
                 hidden_dim: int = 48, n_layers: int = 3, n_points: int = 1001, seed: int = 0,
                 **solve_kwargs: Any) -> PINNFit:
    """Solve the component's free response with the library's PINN and return the response it produces.

    ``solve_kwargs`` go to ``pp.solve`` (``architecture``, ``lr``, ``device``, ...). The grid is
    ``n_points`` equally spaced times on ``[0, t_end]``; velocity and acceleration come from the network's own
    prediction and its derivative, so the residual the verification measures is the one the network actually has.
    """
    import pinneapple as pp
    from pinneapple_physics.physical_problem import PhysicalProblem

    t_end = float(t_end)
    if not t_end > 0:
        raise ValueError(f"t_end must be positive, got {t_end}")
    problem = PhysicalProblem.from_pde_spec(_system_ode(system).to_problem_spec(t_end))
    started = time.perf_counter()
    solution = pp.solve(problem, "pinn", epochs=epochs, n_collocation=n_collocation, hidden_dim=hidden_dim,
                        n_layers=n_layers, seed=seed, **solve_kwargs)
    wall = time.perf_counter() - started

    t = np.linspace(0.0, t_end, int(n_points))
    u, v, a = _channels_from_model(solution.model, t)
    response = Response(t, u, v, a, label="pinn",
                        meta={"architecture": solution.model.__class__.__name__, "epochs": epochs,
                              "n_collocation": n_collocation, "wall_time_s": wall, "route": "pp.solve"})
    return PINNFit(response=response, wall_time_s=wall, epochs=epochs,
                   history={"train": solution.history}, model=solution.model, solution=solution,
                   meta={"problem": problem.name, "method": solution.method})


def inverse_pinn(system: MassSpringDamper, t: Sequence[float], displacement: Sequence[float], *,
                 unknown: Sequence[str] = ("stiffness", "damping"),
                 initial: Mapping[str, float] | None = None, epochs: int = 2000, architecture: str = "modified_mlp",
                 hidden_dim: int = 48, n_layers: int = 3, n_col: int = 512, lr: float = 3e-3,
                 lr_params: float = 3e-2, patience: int | None = None, seed: int = 0,
                 n_points: int = 501) -> PINNFit:
    """Identify ``unknown`` from sparse readings, jointly with the field, through the library's ``InversePINN``.

    The observations are the times and the measured displacements of the **free** response; the component supplies
    the mass, any parameter not in ``unknown``, and the initial guess of the ones that are (overridable through
    ``initial``). The returned response is the learned one, so it can be verified like any other -- including its
    acceleration, which is the second derivative of the network.

    Unlike :func:`~pinneapple_analysis.inverse_problems.identify_mass_spring_damper`, this quotes a point estimate
    and no interval: a network has no Cramer-Rao bound. When both are available, the interval is the number to quote
    and this one is the cross-check.
    """
    import torch
    import torch.nn as nn

    import pinneapple as pp
    from pinneapple_neural.trainer.inverse_pinn import InverseParam, InversePINN

    t = np.asarray(t, dtype=float).ravel()
    u = np.asarray(displacement, dtype=float).ravel()
    if t.size != u.size or t.size < 4:
        raise ValueError(f"need at least four observations, got t of {t.size} and displacement of {u.size}")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing")
    bad = [name for name in unknown if name not in ("mass", "damping", "stiffness")]
    if bad:
        raise KeyError(f"unknown parameter(s) {bad}; the inverse PINN identifies mass, damping or stiffness")

    guesses = {name: float(getattr(system, name)) for name in unknown}
    guesses.update({k: float(v) for k, v in (initial or {}).items()})

    class _TensorModel(nn.Module):
        """The registered PINNs return a ``ModelOutput``; the trainer wants a tensor."""

        def __init__(self, core: nn.Module) -> None:
            super().__init__()
            self.core = core

        def forward(self, x):
            return _model_output(self.core, x)

    torch.manual_seed(int(seed))
    core = pp.build_model(architecture, in_dim=1, out_dim=1, hidden_dim=hidden_dim, n_layers=n_layers)
    model = _TensorModel(core)
    params = [InverseParam(value, log_space=value > 0, name=name) for name, value in guesses.items()]

    fixed = {name: float(getattr(system, name)) for name in ("mass", "damping", "stiffness") if name not in unknown}

    def residual_fn(net, t_col, p):
        t_col = t_col.requires_grad_(True)
        y = net(t_col)
        du = torch.autograd.grad(y, t_col, torch.ones_like(y), create_graph=True)[0]
        d2u = torch.autograd.grad(du, t_col, torch.ones_like(du), create_graph=True)[0]
        mass = p["mass"] if "mass" in p else fixed["mass"]
        damping = p["damping"] if "damping" in p else fixed["damping"]
        stiffness = p["stiffness"] if "stiffness" in p else fixed["stiffness"]
        return mass * d2u + damping * du + stiffness * y

    inverse = InversePINN(model, params, residual_fn, torch.tensor(t[:, None], dtype=torch.float32),
                          torch.tensor(u[:, None], dtype=torch.float32), domain_bounds=[(float(t[0]), float(t[-1]))],
                          n_col=int(n_col), lr=lr, lr_params=lr_params, patience=patience)
    started = time.perf_counter()
    history = inverse.train(n_epochs=int(epochs))
    wall = time.perf_counter() - started
    identified = {k: float(v) for k, v in inverse.get_identified_params().items()}

    grid = np.linspace(float(t[0]), float(t[-1]), int(n_points))
    ug, vg, ag = _channels_from_model(model, grid)
    response = Response(grid, ug, vg, ag, label="inverse-pinn",
                        meta={"architecture": architecture, "epochs": epochs, "identified": identified,
                              "wall_time_s": wall, "route": "InversePINN"})
    return PINNFit(response=response, identified=identified, wall_time_s=wall, epochs=int(epochs),
                   history={"losses": {k: v for k, v in history.items() if k != "params"},
                            "param_path": history.get("params", {})},
                   model=model, meta={"unknown": list(unknown), "initial_guess": guesses, "fixed": fixed})
