"""Pass-2 multi-family benchmark for inference-time PDE defect correction (#3662).

Evaluates :mod:`pinneapple_analysis.surrogate.defect_families` with **real frozen PyTorch
surrogates** (SHA-256 weight digests verified unchanged before and after inference) across
three PDE families beyond 1-D semilinear reaction-diffusion:

1. **2-D Variable-Coefficient Semilinear Elliptic PDE** (:class:`Elliptic2DProblem`):
   ``-div(a(x, y) grad u) + u^3 = f(x, y)`` with non-homogeneous Dirichlet BCs and exact
   manufactured solution; compares an in-instance native :class:`VanillaPINN` trained via
   :class:`Trainer`, sparse & 2-D geometric multigrid defect correction, and direct Newton.
2. **1-D Quasilinear Viscous Burgers Equation** (:class:`Burgers1DProblem`):
   ``u_t + 0.5 (u^2)_x - nu u_xx = 0`` (periodic) against a 4x-refined reference; compares
   a held-out frozen FNO stepper, FNO + defect correction (end-to-end), and direct CN-Newton.
3. **Coupled 2-Species FitzHugh-Nagumo Reaction-Diffusion** (:class:`CoupledReactionDiffusion1DProblem`):
   excitable activator-inhibitor system against a 4x-refined coupled reference; compares a
   held-out frozen 2-species neural stepper, coupled defect correction (end-to-end), and
   direct coupled Crank-Nicolson.

Also includes explicit failure/degradation diagnostic cases (misspecified diffusivity ->
``residual_only_error_degraded``, zero-initial-PDE equilibrium -> ``pde_residual_degraded``)
where ``win=False``.

Usage::

    python benchmarks/multifamily_defect_correction.py
    python benchmarks/multifamily_defect_correction.py --repeats 11 --json results/multifamily.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pinneapple_analysis.benchmark.builtin.fields import _operator_model
from pinneapple_analysis.surrogate.defect_correction import (
    BoundarySpec,
    DefectConfig,
    evaluate_defect_correction,
)
from pinneapple_analysis.surrogate.defect_families import (
    Burgers1DProblem,
    CoupledReactionDiffusion1DProblem,
    Elliptic2DProblem,
    FrozenMultiFamilyCorrector,
    run_defect_correction,
)
from pinneapple_analysis.validation.pinn import d
from pinneapple_neural.architectures.base import as_tensor
from pinneapple_neural.architectures.pinns.vanilla import VanillaPINN
from pinneapple_neural.trainer.trainer import TrainConfig, Trainer
from pinneapple_neural.utils import fit_supervised


def _state_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(pred - ref) / max(float(np.linalg.norm(ref)), 1e-12))


def _time_repeated(fn: Callable[[], Any], *, repeats: int, warmup: int = 1) -> tuple[Any, float, float]:
    out = None
    for _ in range(warmup):
        out = fn()
    ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        ms.append(1e3 * (time.perf_counter() - t0))
    arr = np.asarray(ms, dtype=float)
    return out, float(np.median(arr)), float(np.percentile(arr, 95))


# ---------------------------------------------------------------------------
# Family 1: 2-D Variable-Coefficient Semilinear Elliptic + native VanillaPINN
# ---------------------------------------------------------------------------


class _Elliptic2DLoader:
    def __init__(self, n_col: int, seed: int) -> None:
        self.n_col = n_col
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        pts = self.rng.uniform(0.0, 1.0, size=(self.n_col, 2))
        xy = torch.tensor(pts, dtype=torch.float32, requires_grad=True)
        yield {"x_col": xy}


def _train_frozen_elliptic_pinn(
    x: np.ndarray,
    y: np.ndarray,
    u_star: np.ndarray,
    *,
    epochs: int,
    seed: int = 0,
) -> VanillaPINN:
    """Train an in-instance native VanillaPINN on 2-D variable-coeff elliptic via Trainer."""
    torch.manual_seed(seed)
    model = VanillaPINN(2, 1, hidden=[48, 48, 48], activation="tanh")

    X, Y = np.meshgrid(x, y, indexing="xy")
    mask = np.zeros_like(X, dtype=bool)
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = True
    bc_pts = torch.tensor(np.stack([X[mask], Y[mask]], axis=1), dtype=torch.float32)
    bc_vals = torch.tensor(u_star[mask][:, None], dtype=torch.float32)

    def loss_fn(net: torch.nn.Module, y_hat: torch.Tensor, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        xy = batch["x_col"]
        u = as_tensor(y_hat)
        px, py = xy[:, 0:1], xy[:, 1:2]
        a_t = 1.0 + 0.5 * torch.sin(np.pi * px) * torch.sin(np.pi * py)
        ax_t = 0.5 * np.pi * torch.cos(np.pi * px) * torch.sin(np.pi * py)
        ay_t = 0.5 * np.pi * torch.sin(np.pi * px) * torch.cos(np.pi * py)

        u_exact = torch.sin(np.pi * px) * torch.sin(np.pi * py) + 0.25 * torch.cos(np.pi * px) * torch.cos(np.pi * py)
        ux_e = np.pi * torch.cos(np.pi * px) * torch.sin(np.pi * py) - 0.25 * np.pi * torch.sin(np.pi * px) * torch.cos(np.pi * py)
        uy_e = np.pi * torch.sin(np.pi * px) * torch.cos(np.pi * py) - 0.25 * np.pi * torch.cos(np.pi * px) * torch.sin(np.pi * py)
        f_t = -(ax_t * ux_e + ay_t * uy_e + a_t * (-2.0 * (np.pi**2) * u_exact)) + u_exact**3

        u_x = d(u, xy, 0, order=1)
        u_y = d(u, xy, 1, order=1)
        u_xx = d(u_x, xy, 0, order=1)
        u_yy = d(u_y, xy, 1, order=1)
        res = -(ax_t * u_x + ay_t * u_y + a_t * (u_xx + u_yy)) + u**3 - f_t
        loss_pde = (res**2).mean()

        bc_pred = as_tensor(net(bc_pts.to(device=xy.device, dtype=xy.dtype)))
        loss_bc = ((bc_pred - bc_vals.to(device=xy.device, dtype=xy.dtype)) ** 2).mean()
        return {"total": loss_pde + 20.0 * loss_bc, "pde": loss_pde, "bc": loss_bc}

    loader = _Elliptic2DLoader(n_col=512, seed=seed)
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainConfig(
            epochs=epochs,
            lr=3e-3,
            device="cpu",
            seed=seed,
            log_dir=tmpdir,
            run_name="elliptic_2d_pinn",
            save_best=False,
        )
        Trainer(model, loss_fn=loss_fn, metrics=[]).fit(loader, cfg=cfg)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _bench_elliptic_2d(repeats: int, *, full: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    nx, ny = 33, 33
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")

    a = 1.0 + 0.5 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    ax = 0.5 * np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y)
    ay = 0.5 * np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y)
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y) + 0.25 * np.cos(np.pi * X) * np.cos(np.pi * Y)
    ux = np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y) - 0.25 * np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y)
    uy = np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y) - 0.25 * np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y)
    forcing = -(ax * ux + ay * uy + a * (-2.0 * (np.pi**2) * u_star)) + u_star**3

    prob = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=forcing,
        diffusivity=a,
        reaction=lambda u: u**3,
        reaction_prime=lambda u: 3.0 * u**2,
        boundary_kind="dirichlet",
        boundary_values=u_star,
        name="elliptic_2d_semilinear",
    )

    pinn = _train_frozen_elliptic_pinn(x, y, u_star, epochs=450 if full else 180, seed=0)
    dig_before = _state_digest(pinn)

    cfg_full = DefectConfig(max_iter=8, abs_tol=1e-9, rel_tol=1e-7)
    cfg_1 = DefectConfig(max_iter=1, abs_tol=1e-9, rel_tol=1e-7)
    cfg_mg = DefectConfig(
        max_iter=8, abs_tol=1e-9, rel_tol=1e-7, linear_solver="matrix_free", preconditioner="multigrid", krylov_tol=1e-10
    )

    corr = FrozenMultiFamilyCorrector(
        pinn, mode="coords", config=cfg_full, name="frozen_vanilla_pinn (in-instance fit)"
    )

    u_zero = np.zeros_like(u_star)
    res_dir_s, dir_s_med, dir_s_p95 = _time_repeated(
        lambda: run_defect_correction(prob, u_zero, cfg_full), repeats=repeats
    )
    res_dir_mg, dir_mg_med, dir_mg_p95 = _time_repeated(
        lambda: run_defect_correction(prob, u_zero, cfg_mg), repeats=repeats
    )
    (u_raw, _), raw_med, raw_p95 = _time_repeated(lambda: corr.predict_raw(prob), repeats=repeats)
    (res_1, _), e2e_1_med, e2e_1_p95 = _time_repeated(
        lambda: corr.predict(prob, config=cfg_1), repeats=repeats
    )
    (res_full, _), e2e_full_med, e2e_full_p95 = _time_repeated(
        lambda: corr.predict(prob, config=cfg_full), repeats=repeats
    )
    (res_mg, _), e2e_mg_med, e2e_mg_p95 = _time_repeated(
        lambda: corr.predict(prob, config=cfg_mg), repeats=repeats
    )

    raw_def = prob.compute_defect(u_raw)
    baselines = [
        {"family": "elliptic_2d", "method": "direct_newton_sparse (from 0)", "regime": "direct_solver", "rel_l2": _rel_l2(res_dir_s.u_corrected, u_star), "pde_res": res_dir_s.final_defect.pde_rms, "median_ms": dir_s_med, "p95_ms": dir_s_p95, "iters": res_dir_s.iterations},
        {"family": "elliptic_2d", "method": "direct_newton_mg2d (from 0)", "regime": "direct_solver", "rel_l2": _rel_l2(res_dir_mg.u_corrected, u_star), "pde_res": res_dir_mg.final_defect.pde_rms, "median_ms": dir_mg_med, "p95_ms": dir_mg_p95, "iters": res_dir_mg.iterations},
        {"family": "elliptic_2d", "method": "frozen_vanilla_pinn (alone)", "regime": "in_instance_fit", "rel_l2": _rel_l2(u_raw, u_star), "pde_res": raw_def.pde_rms, "median_ms": raw_med, "p95_ms": raw_p95, "iters": 0},
        {"family": "elliptic_2d", "method": "frozen_vanilla_pinn + defect_sparse (1 iter)", "regime": "in_instance_fit", "rel_l2": _rel_l2(res_1.u_corrected, u_star), "pde_res": res_1.final_defect.pde_rms, "median_ms": e2e_1_med, "p95_ms": e2e_1_p95, "iters": res_1.iterations},
        {"family": "elliptic_2d", "method": "frozen_vanilla_pinn + defect_sparse (full)", "regime": "in_instance_fit", "rel_l2": _rel_l2(res_full.u_corrected, u_star), "pde_res": res_full.final_defect.pde_rms, "median_ms": e2e_full_med, "p95_ms": e2e_full_p95, "iters": res_full.iterations},
        {"family": "elliptic_2d", "method": "frozen_vanilla_pinn + defect_mg2d (full)", "regime": "in_instance_fit", "rel_l2": _rel_l2(res_mg.u_corrected, u_star), "pde_res": res_mg.final_defect.pde_rms, "median_ms": e2e_mg_med, "p95_ms": e2e_mg_p95, "iters": res_mg.iterations},
    ]

    # Failure case: misspecified diffusivity a_wrong = 2*a -> residual drops, error degrades
    wrong_prob = Elliptic2DProblem(
        x=x, y=y, forcing=forcing, diffusivity=2.0 * a,
        reaction=lambda u: u**3, reaction_prime=lambda u: 3.0 * u**2,
        boundary_kind="dirichlet", boundary_values=u_star, name="elliptic_2d_misspecified_a",
    )
    res_wrong = run_defect_correction(wrong_prob, u_raw, cfg_full)
    comp_ok = evaluate_defect_correction(
        res_full, u_star, surrogate_time_s=raw_med * 1e-3, case_name="elliptic_2d_semilinear", surrogate_name=corr.name
    )
    comp_wrong = evaluate_defect_correction(
        res_wrong, u_star, surrogate_time_s=raw_med * 1e-3, case_name="elliptic_2d_misspecified_a", surrogate_name=corr.name
    )
    return baselines, [comp_ok.to_dict(), comp_wrong.to_dict()], dig_before == _state_digest(pinn)


# ---------------------------------------------------------------------------
# Family 2: 1-D Quasilinear Viscous Burgers + held-out frozen FNO stepper
# ---------------------------------------------------------------------------


def _burgers_ic(x: np.ndarray, length: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = np.zeros_like(x)
    for m in range(1, 5):
        u += (0.45 / m) * rng.standard_normal() * np.sin(2.0 * np.pi * m * x / length + rng.uniform(0, 2.0 * np.pi))
    return u


def _bench_burgers_1d(repeats: int, *, full: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    nx, nt = 64, 21
    length = 2.0
    x = length * np.arange(nx) / nx
    t = np.linspace(0.0, 0.5, nt)
    nu = 0.02

    # Generate training trajectories via exact Burgers1DProblem solver
    n_train = 24 if full else 12
    X_list, Y_list = [], []
    ref_cfg = DefectConfig(max_iter=10, abs_tol=1e-10)
    for s in range(n_train):
        u0_s = _burgers_ic(x, length, seed=s)
        p_s = Burgers1DProblem(x=x, t=t, u0=u0_s, viscosity=nu, boundary=BoundarySpec("periodic"))
        tr = run_defect_correction(p_s, np.repeat(u0_s[None, :], nt, axis=0), ref_cfg).u_corrected
        X_list.append(tr[:-1])
        Y_list.append(tr[1:])
    X_tr, Y_tr = np.concatenate(X_list), np.concatenate(Y_list)
    dY_tr = Y_tr - X_tr
    scale = float(np.std(dY_tr)) or 1.0

    torch.manual_seed(0)
    fno = _operator_model("fno", {"width": 24, "modes": 12}, (nx,))
    fit_supervised(fno, X_tr, dY_tr / scale, steps=600 if full else 250, lr=2e-3, batch=64)
    fno.eval()
    for p in fno.parameters():
        p.requires_grad_(False)
    dig_before = _state_digest(fno)

    def rollout_fno(prob_arg: Burgers1DProblem) -> np.ndarray:
        traj = np.empty(prob_arg.shape, dtype=float)
        traj[0] = prob_arg.u0
        with torch.no_grad():
            for n in range(len(prob_arg.t) - 1):
                inp = torch.as_tensor(traj[n][None], dtype=torch.float32)
                delta = as_tensor(fno(inp)).detach().cpu().numpy()[0].astype(float)
                traj[n + 1] = traj[n] + scale * delta
        return traj

    # Held-out test initial condition (seed=101) with 4x temporally refined reference
    u0_test = _burgers_ic(x, length, seed=101)
    t_fine = np.linspace(0.0, 0.5, 4 * (nt - 1) + 1)
    prob_fine = Burgers1DProblem(x=x, t=t_fine, u0=u0_test, viscosity=nu, boundary=BoundarySpec("periodic"))
    ref = run_defect_correction(
        prob_fine, np.repeat(u0_test[None, :], len(t_fine), axis=0), DefectConfig(max_iter=10, abs_tol=1e-11)
    ).u_corrected[::4]

    prob = Burgers1DProblem(x=x, t=t, u0=u0_test, viscosity=nu, boundary=BoundarySpec("periodic"), name="burgers_1d")
    u_const = np.repeat(u0_test[None, :], nt, axis=0)
    cfg_full = DefectConfig(max_iter=8, abs_tol=1e-9, rel_tol=1e-7)
    cfg_1 = DefectConfig(max_iter=1, abs_tol=1e-9, rel_tol=1e-7)
    corr = FrozenMultiFamilyCorrector(rollout_fno, mode="problem", config=cfg_full, name="frozen_fno")

    res_dir, dir_med, dir_p95 = _time_repeated(
        lambda: run_defect_correction(prob, u_const, cfg_full), repeats=repeats
    )
    (u_raw, _), raw_med, raw_p95 = _time_repeated(lambda: corr.predict_raw(prob), repeats=repeats)
    (res_1, _), e2e_1_med, e2e_1_p95 = _time_repeated(
        lambda: corr.predict(prob, config=cfg_1), repeats=repeats
    )
    (res_full, _), e2e_full_med, e2e_full_p95 = _time_repeated(
        lambda: corr.predict(prob, config=cfg_full), repeats=repeats
    )

    raw_def = prob.compute_defect(u_raw)
    baselines = [
        {"family": "burgers_1d", "method": "direct_cn_newton (from u0)", "regime": "direct_solver", "rel_l2": _rel_l2(res_dir.u_corrected, ref), "pde_res": res_dir.final_defect.pde_rms, "median_ms": dir_med, "p95_ms": dir_p95, "iters": res_dir.iterations},
        {"family": "burgers_1d", "method": "frozen_fno (alone)", "regime": "held_out", "rel_l2": _rel_l2(u_raw, ref), "pde_res": raw_def.pde_rms, "median_ms": raw_med, "p95_ms": raw_p95, "iters": 0},
        {"family": "burgers_1d", "method": "frozen_fno + defect_newton (1 iter)", "regime": "held_out", "rel_l2": _rel_l2(res_1.u_corrected, ref), "pde_res": res_1.final_defect.pde_rms, "median_ms": e2e_1_med, "p95_ms": e2e_1_p95, "iters": res_1.iterations},
        {"family": "burgers_1d", "method": "frozen_fno + defect_newton (full)", "regime": "held_out", "rel_l2": _rel_l2(res_full.u_corrected, ref), "pde_res": res_full.final_defect.pde_rms, "median_ms": e2e_full_med, "p95_ms": e2e_full_p95, "iters": res_full.iterations},
    ]
    comp = evaluate_defect_correction(
        res_full, ref, surrogate_time_s=raw_med * 1e-3, case_name="burgers_1d_heldout", surrogate_name="frozen_fno"
    )
    return baselines, [comp.to_dict()], dig_before == _state_digest(fno)


# ---------------------------------------------------------------------------
# Family 3: Coupled 2-Species FitzHugh-Nagumo + held-out frozen neural stepper
# ---------------------------------------------------------------------------


def _fhn_ic(x: np.ndarray, length: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = 0.35 * rng.standard_normal() * np.cos(2.0 * np.pi * x / length + rng.uniform(0, 2.0 * np.pi))
    v = 0.2 * rng.standard_normal() * np.sin(2.0 * np.pi * x / length + rng.uniform(0, 2.0 * np.pi))
    return np.stack([u, v], axis=0)


def _bench_coupled_fhn(repeats: int, *, full: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    nx, nt = 48, 21
    length = 4.0
    x = length * np.arange(nx) / nx
    t = np.linspace(0.0, 1.0, nt)

    n_train = 24 if full else 12
    X_list, Y_list = [], []
    ref_cfg = DefectConfig(max_iter=10, abs_tol=1e-10)
    for s in range(n_train):
        u0_s = _fhn_ic(x, length, seed=s)
        p_s = CoupledReactionDiffusion1DProblem(x=x, t=t, u0=u0_s, diffusion=(2e-2, 5e-3), reaction="fitzhugh_nagumo")
        tr = run_defect_correction(p_s, np.repeat(u0_s[None, :, :], nt, axis=0), ref_cfg).u_corrected
        X_list.append(tr[:-1].reshape(nt - 1, 2 * nx))
        Y_list.append(tr[1:].reshape(nt - 1, 2 * nx))
    X_tr, Y_tr = np.concatenate(X_list), np.concatenate(Y_list)
    dY_tr = Y_tr - X_tr
    scale = float(np.std(dY_tr)) or 1.0

    torch.manual_seed(1)
    stepper_net = torch.nn.Sequential(
        torch.nn.Linear(2 * nx, 128),
        torch.nn.Tanh(),
        torch.nn.Linear(128, 128),
        torch.nn.Tanh(),
        torch.nn.Linear(128, 2 * nx),
    )
    fit_supervised(stepper_net, X_tr, dY_tr / scale, steps=600 if full else 250, lr=2e-3, batch=64)
    stepper_net.eval()
    for p in stepper_net.parameters():
        p.requires_grad_(False)
    dig_before = _state_digest(stepper_net)

    def rollout_coupled(prob_arg: CoupledReactionDiffusion1DProblem) -> np.ndarray:
        traj = np.empty(prob_arg.shape, dtype=float)
        traj[0] = prob_arg.u0
        with torch.no_grad():
            for n in range(len(prob_arg.t) - 1):
                flat = traj[n].reshape(1, -1)
                delta = stepper_net(torch.as_tensor(flat, dtype=torch.float32)).detach().cpu().numpy()[0]
                traj[n + 1] = traj[n] + scale * delta.reshape(2, -1)
        return traj

    # Held-out test initial condition (seed=101) + 4x temporally refined reference
    u0_test = _fhn_ic(x, length, seed=101)
    t_fine = np.linspace(0.0, 1.0, 4 * (nt - 1) + 1)
    prob_fine = CoupledReactionDiffusion1DProblem(
        x=x, t=t_fine, u0=u0_test, diffusion=(2e-2, 5e-3), reaction="fitzhugh_nagumo"
    )
    ref = run_defect_correction(
        prob_fine, np.repeat(u0_test[None, :, :], len(t_fine), axis=0), DefectConfig(max_iter=10, abs_tol=1e-11)
    ).u_corrected[::4]

    prob = CoupledReactionDiffusion1DProblem(
        x=x, t=t, u0=u0_test, diffusion=(2e-2, 5e-3), reaction="fitzhugh_nagumo", name="coupled_fhn_1d"
    )
    u_const = np.repeat(u0_test[None, :, :], nt, axis=0)
    cfg_full = DefectConfig(max_iter=8, abs_tol=1e-9, rel_tol=1e-7)
    cfg_1 = DefectConfig(max_iter=1, abs_tol=1e-9, rel_tol=1e-7)
    corr = FrozenMultiFamilyCorrector(rollout_coupled, mode="problem", config=cfg_full, name="frozen_coupled_mlp")

    res_dir, dir_med, dir_p95 = _time_repeated(
        lambda: run_defect_correction(prob, u_const, cfg_full), repeats=repeats
    )
    (u_raw, _), raw_med, raw_p95 = _time_repeated(lambda: corr.predict_raw(prob), repeats=repeats)
    (res_1, _), e2e_1_med, e2e_1_p95 = _time_repeated(
        lambda: corr.predict(prob, config=cfg_1), repeats=repeats
    )
    (res_full, _), e2e_full_med, e2e_full_p95 = _time_repeated(
        lambda: corr.predict(prob, config=cfg_full), repeats=repeats
    )

    raw_def = prob.compute_defect(u_raw)
    baselines = [
        {"family": "coupled_fhn_1d", "method": "direct_coupled_cn (from u0)", "regime": "direct_solver", "rel_l2": _rel_l2(res_dir.u_corrected, ref), "pde_res": res_dir.final_defect.pde_rms, "median_ms": dir_med, "p95_ms": dir_p95, "iters": res_dir.iterations},
        {"family": "coupled_fhn_1d", "method": "frozen_coupled_mlp (alone)", "regime": "held_out", "rel_l2": _rel_l2(u_raw, ref), "pde_res": raw_def.pde_rms, "median_ms": raw_med, "p95_ms": raw_p95, "iters": 0},
        {"family": "coupled_fhn_1d", "method": "frozen_coupled_mlp + coupled_defect (1 iter)", "regime": "held_out", "rel_l2": _rel_l2(res_1.u_corrected, ref), "pde_res": res_1.final_defect.pde_rms, "median_ms": e2e_1_med, "p95_ms": e2e_1_p95, "iters": res_1.iterations},
        {"family": "coupled_fhn_1d", "method": "frozen_coupled_mlp + coupled_defect (full)", "regime": "held_out", "rel_l2": _rel_l2(res_full.u_corrected, ref), "pde_res": res_full.final_defect.pde_rms, "median_ms": e2e_full_med, "p95_ms": e2e_full_p95, "iters": res_full.iterations},
    ]

    # Failure case: zero-initial-PDE equilibrium surrogate with IC perturbation -> pde_residual_degraded
    u_eq = -1.2
    for _ in range(15):
        u_eq -= (u_eq - u_eq**3 - (u_eq + 0.7) / 0.8) / (1.0 - 3.0 * u_eq**2 - 1.0 / 0.8)
    v_eq = (u_eq + 0.7) / 0.8
    t_zero = np.array([0.0, 0.1], dtype=float)
    u0_zero = np.stack([np.full(8, u_eq + 0.15), np.full(8, v_eq)], axis=0)
    x_zero = 2.0 * np.arange(8) / 8
    p_zero = CoupledReactionDiffusion1DProblem(x=x_zero, t=t_zero, u0=u0_zero, diffusion=(0.0, 0.0), reaction="fitzhugh_nagumo")
    t_zf = np.linspace(0.0, 0.1, 41)
    ref_zero = run_defect_correction(
        CoupledReactionDiffusion1DProblem(x=x_zero, t=t_zf, u0=u0_zero, diffusion=(0.0, 0.0), reaction="fitzhugh_nagumo"),
        np.repeat(u0_zero[None, :, :], len(t_zf), axis=0),
        DefectConfig(max_iter=10, abs_tol=1e-12),
    ).u_corrected[[0, -1]]
    u_eq_surr = np.repeat(np.stack([np.full(8, u_eq), np.full(8, v_eq)], axis=0)[None, :, :], 2, axis=0)
    res_zero = run_defect_correction(p_zero, u_eq_surr, DefectConfig(max_iter=1))

    comp_ok = evaluate_defect_correction(
        res_full, ref, surrogate_time_s=raw_med * 1e-3, case_name="coupled_fhn_1d_heldout", surrogate_name="frozen_coupled_mlp"
    )
    comp_zero = evaluate_defect_correction(
        res_zero, ref_zero, surrogate_time_s=0.0, case_name="failure_fhn_zero_initial_pde", surrogate_name="equilibrium_surrogate"
    )
    return baselines, [comp_ok.to_dict(), comp_zero.to_dict()], dig_before == _state_digest(stepper_net)


def run_benchmark(*, full: bool = False, repeats: int | None = None) -> dict[str, Any]:
    n_repeats = repeats if repeats is not None else (11 if full else 7)
    b1, c1, ok1 = _bench_elliptic_2d(n_repeats, full=full)
    b2, c2, ok2 = _bench_burgers_1d(n_repeats, full=full)
    b3, c3, ok3 = _bench_coupled_fhn(n_repeats, full=full)
    return {
        "benchmark": "multifamily_pde_defect_correction_pass2",
        "mode": "full" if full else "standard",
        "timing_repeats": n_repeats,
        "weights_frozen_verified": bool(ok1 and ok2 and ok3),
        "baselines": b1 + b2 + b3,
        "cases": c1 + c2 + c3,
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [
        "# Multi-Family Inference-Time PDE Defect Correction Benchmark (#3662, Pass 2)",
        "",
        f"- **Timing**: median and p95 wall-clock latency over `{report['timing_repeats']}` runs (1 warmup)",
        "- **Tolerances**: `abs_tol=1e-9`, `rel_tol=1e-7`, `krylov_tol=1e-10`, `max_iter=8`",
        f"- **Surrogate weights frozen verified**: `{report['weights_frozen_verified']}`",
        "- **Note**: `frozen_vanilla_pinn` on `elliptic_2d` is an in-instance fit trained via `Trainer`; "
        "`frozen_fno` (`burgers_1d`) and `frozen_coupled_mlp` (`coupled_fhn_1d`) are evaluated on unseen held-out initial conditions.",
        "",
        "| Family | Method | Regime | Rel L2 | PDE Res | Median ms | p95 ms | Iters |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in report["baselines"]:
        lines.append(
            f"| {r['family']} | {r['method']} | `{r['regime']}` | {r['rel_l2']:.3e} | {r['pde_res']:.2e} "
            f"| {r['median_ms']:.2f} | {r['p95_ms']:.2f} | {r['iters']} |"
        )
    lines.extend(["", "## Honest Evaluation Verdicts", ""])
    for c in report["cases"]:
        lines.append(
            f"- **{c['case_name']} ({c['surrogate_name']})**: `{c['status']}` (`win={c['win']}`) — "
            f"Rel L2 `{c['rel_l2_before']:.3e} -> {c['rel_l2_after']:.3e}`, "
            f"PDE Res `{c['pde_residual_before']:.2e} -> {c['pde_residual_after']:.2e}` ({c['note']})"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pass-2 multi-family PDE defect correction benchmark")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    report = run_benchmark(full=args.full, repeats=args.repeats)
    print(format_report(report))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
