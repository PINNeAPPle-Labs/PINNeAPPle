"""Allen-Cahn 1D benchmark task.

PDE  : u_t = eps^2 * u_xx + 5u - 5u^3,  x in [-1,1], t in [0,1]
IC   : u(x,0) = x^2 * cos(pi*x)
BC   : u(-1,t) = u(1,t) = -1
eps  : 0.01 (standard benchmark, thin interface)

Reference solution computed with method-of-lines + RK4 on fine grid.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from pinneapple_tools.benchmark_suite.benchmark import BenchmarkTaskBase


class AllenCahn1DTask(BenchmarkTaskBase):
    task_id = "allen_cahn_1d"
    in_dim = 2
    out_dim = 1

    def __init__(self, eps: float = 0.01, build_reference: bool = True) -> None:
        self.eps = float(eps)
        self._ref_x: np.ndarray = np.array([])
        self._ref_t: np.ndarray = np.array([])
        self._ref_u: np.ndarray = np.array([])
        if build_reference:
            self._build_reference()

    # ── Reference solution ────────────────────────────────────────────────────

    def _build_reference(self, N: int = 512, nt_store: int = 101, T: float = 1.0) -> None:
        if N < 3 or nt_store < 2 or T <= 0 or not np.isfinite(T):
            raise ValueError("N >= 3, nt_store >= 2 and finite positive T required")
        x = np.linspace(-1.0, 1.0, N)
        dx = x[1] - x[0]
        u = (x ** 2 * np.cos(np.pi * x)).copy()
        u[0] = -1.0
        u[-1] = -1.0

        # Stable dt for diffusion: dt < 0.5 * dx^2 / eps^2
        dt = min(2e-4, 0.3 * dx ** 2 / max(self.eps ** 2, 1e-10))
        t_store = np.linspace(0, T, nt_store)

        solutions = [u.copy()]

        def rhs(u_: np.ndarray) -> np.ndarray:
            du = np.zeros_like(u_)
            u_xx = np.zeros_like(u_)
            u_xx[1:-1] = (u_[2:] - 2.0 * u_[1:-1] + u_[:-2]) / dx ** 2
            # Dirichlet BCs: u[0]=u[-1]=-1, so u_xx at boundaries is 0 (no flux update needed)
            du[1:-1] = self.eps ** 2 * u_xx[1:-1] + 5.0 * u_[1:-1] - 5.0 * u_[1:-1] ** 3
            return du

        # Integrate to each requested output time exactly, including non-integer
        # ratios of output spacing to the stability step.
        for left, right in zip(t_store[:-1], t_store[1:], strict=True):
            n_sub = max(1, int(np.ceil((right - left) / dt)))
            h = (right - left) / n_sub
            for _ in range(n_sub):
                k1 = rhs(u)
                k2 = rhs(u + 0.5 * h * k1)
                k3 = rhs(u + 0.5 * h * k2)
                k4 = rhs(u + h * k3)
                u = u + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                u[0] = -1.0
                u[-1] = -1.0
                if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 1.0 + 1e-8:
                    raise FloatingPointError("Allen-Cahn reference left its invariant interval")
            solutions.append(u.copy())

        self._ref_x = x
        self._ref_t = t_store
        self._ref_u = np.stack(solutions[:nt_store], axis=0)  # (nt_store, N)

    # ── Sampling ──────────────────────────────────────────────────────────────

    def sample_collocation(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1.0, 1.0, n)
        t = rng.uniform(0.0, 1.0, n)
        return np.stack([x, t], axis=-1).astype(np.float32)

    def sample_boundary(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        n_half = n // 2
        t_left = rng.uniform(0.0, 1.0, n_half)
        t_right = rng.uniform(0.0, 1.0, n - n_half)
        X_left = np.stack([-np.ones(n_half), t_left], axis=-1)
        X_right = np.stack([np.ones(n - n_half), t_right], axis=-1)
        X_bc = np.concatenate([X_left, X_right], axis=0).astype(np.float32)
        Y_bc = -np.ones((n, 1), dtype=np.float32)
        return X_bc, Y_bc

    def sample_ic(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1.0, 1.0, n)
        t = np.zeros(n)
        X_ic = np.stack([x, t], axis=-1).astype(np.float32)
        U_ic = (x ** 2 * np.cos(np.pi * x)).reshape(-1, 1).astype(np.float32)
        return X_ic, U_ic

    # ── PDE residual ──────────────────────────────────────────────────────────

    def pde_residual(self, model: nn.Module, X: torch.Tensor) -> torch.Tensor:
        u = model(X)
        if hasattr(u, "y"):
            u = u.y

        grads = torch.autograd.grad(u.sum(), X, create_graph=True)[0]
        u_x = grads[:, 0:1]
        u_t = grads[:, 1:2]
        u_xx = torch.autograd.grad(u_x.sum(), X, create_graph=True)[0][:, 0:1]

        eps2 = torch.tensor(self.eps ** 2, device=X.device)
        res = u_t - eps2 * u_xx - 5.0 * u + 5.0 * u ** 3
        return (res ** 2).mean()

    # ── Evaluation ────────────────────────────────────────────────────────────

    def eval_grid(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        if self._ref_u.size == 0:
            self._build_reference()
        nt, nx = self._ref_u.shape
        rng = np.random.default_rng(0)
        ti = rng.integers(0, nt, n)
        xi = rng.integers(0, nx, n)
        X_eval = np.stack([self._ref_x[xi], self._ref_t[ti]], axis=-1).astype(np.float32)
        U_ref = self._ref_u[ti, xi].reshape(-1, 1).astype(np.float32)
        return X_eval, U_ref
