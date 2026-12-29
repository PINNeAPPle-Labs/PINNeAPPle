"""First-pass benchmark for inference-time PDE defect correction (#3662).

Problem
-------
1-D periodic Allen-Cahn reaction-diffusion equation:

.. math::

    u_t = D\\,u_{xx} + u - u^3, \\qquad x \\in [0, 2),\\; t \\in [0, T],\\; D = 0.01

Reference solution
------------------
High-accuracy spectral ETDRK4 trajectory computed by
:class:`pinneapple_simulation.numerical_solvers.reaction_diffusion.ReactionDiffusion1D`
(cross-checked against a 4x refined time step to verify reference error).

Protocol
--------
1. Train neural surrogates (FNO stepper, DeepONet stepper, and an in-instance coordinate
   MLP PINN trained via :class:`pinneapple_neural.trainer.Trainer`) and **freeze** their
   parameters (SHA-256 weight digests verified before and after inference).
2. On the same test cases and output grid ``(nt, nx)``, compare:
   - **Surrogate alone**
   - **Surrogate + defect correction (end-to-end)**
   - **Direct numerical solvers** (ETDRK4, Crank-Nicolson FD2 sparse, Crank-Nicolson spectral)
3. Report reference relative L2 error, PDE residual, documented solver tolerances,
   iteration count, residual history, and **median / p95 latency** over repeated runs.
4. Explicitly include failure/edge cases where correction **stalls / falls back** or where
   **a lower PDE residual increases the solution error** (flagged as ``win=False``).

Usage::

    python benchmarks/reaction_diffusion_defect_correction.py
    python benchmarks/reaction_diffusion_defect_correction.py --full --repeats 15 --json results/rd_defect.json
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
    DefectComparisonResult,
    DefectConfig,
    FrozenSurrogateCorrector,
    SemilinearParabolicProblem,
    compute_defect,
    correct_semilinear_parabolic,
    evaluate_defect_correction,
)
from pinneapple_analysis.validation.pinn import d, mlp
from pinneapple_neural.trainer.trainer import TrainConfig, Trainer
from pinneapple_neural.utils import fit_supervised
from pinneapple_simulation.numerical_solvers.reaction_diffusion import ReactionDiffusion1D


def _state_digest(model: torch.nn.Module) -> str:
    """SHA-256 digest of all model parameters to prove the surrogate stays frozen."""
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(pred - ref) / max(float(np.linalg.norm(ref)), 1e-12))


def _time_repeated(fn: Callable[[], Any], *, repeats: int, warmup: int = 1) -> tuple[Any, float, float]:
    """Run ``fn`` repeatedly and return ``(last_result, median_ms, p95_ms)``."""
    out = None
    for _ in range(warmup):
        out = fn()
    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times_ms.append(1e3 * (time.perf_counter() - t0))
    arr = np.asarray(times_ms, dtype=float)
    return out, float(np.median(arr)), float(np.percentile(arr, 95))


def _formed_initial_state(
    solver: ReactionDiffusion1D,
    seed: int,
    *,
    amplitude: float = 0.35,
    modes: int = 6,
    warmup_steps: int = 40,
) -> np.ndarray:
    """Generate a smooth periodic initial condition after initial transient smoothing."""
    return solver.step(solver.initial_state(seed=seed, amplitude=amplitude, modes=modes), warmup_steps)


def _train_frozen_stepper(
    method: str,
    cfg: dict[str, Any],
    X: np.ndarray,
    dY: np.ndarray,
    *,
    steps: int,
    lr: float,
    seed: int = 0,
) -> tuple[torch.nn.Module, Any]:
    """Train a neural operator increment stepper and freeze its parameters."""
    scale = float(np.std(dY)) or 1.0
    torch.manual_seed(seed)
    model = _operator_model(method, cfg, (X.shape[1],))
    fit_supervised(model, X, dY / scale, steps=steps, lr=lr, batch=64)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def step(u: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            inp = torch.as_tensor(u[None], dtype=torch.float32)
            out = model(inp)
            if isinstance(out, tuple | list):
                out = out[0]
            return u + scale * out.detach().cpu().numpy()[0].astype(float)

    return model, step


class _CollocationLoader:
    """Iterable yielding one fresh collocation batch per epoch for :class:`Trainer`."""

    def __init__(self, *, length: float, t_end: float, n_col: int, n_bc: int, seed: int) -> None:
        self.length = length
        self.t_end = t_end
        self.n_col = n_col
        self.n_bc = n_bc
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        xc = self.rng.uniform(0.0, self.length, size=(self.n_col, 1))
        tc = self.rng.uniform(0.0, self.t_end, size=(self.n_col, 1))
        xt = torch.tensor(np.hstack([xc, tc]), dtype=torch.float32, requires_grad=True)
        tb = self.rng.uniform(0.0, self.t_end, size=(self.n_bc, 1))
        x_left = torch.tensor(np.hstack([np.zeros_like(tb), tb]), dtype=torch.float32, requires_grad=True)
        x_right = torch.tensor(
            np.hstack([np.full_like(tb, self.length), tb]), dtype=torch.float32, requires_grad=True
        )
        yield {"x_col": xt, "x_left": x_left, "x_right": x_right}


def _train_frozen_pinn(
    x: np.ndarray,
    t: np.ndarray,
    u0: np.ndarray,
    *,
    diffusion: float,
    length: float,
    epochs: int,
    seed: int = 0,
) -> torch.nn.Module:
    """Train a compact in-instance coordinate MLP PINN via :class:`Trainer` and freeze it."""
    torch.manual_seed(seed)
    net = mlp(2, 1, width=48, depth=3)

    t_end = float(t[-1])
    x_t0 = torch.tensor(np.stack([x, np.zeros_like(x)], axis=1), dtype=torch.float32)
    u0_t = torch.tensor(u0[:, None], dtype=torch.float32)

    def loss_fn(model: torch.nn.Module, y_hat: torch.Tensor, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        xt = batch["x_col"]
        u_t = d(y_hat, xt, 1, order=1)
        u_xx = d(y_hat, xt, 0, order=2)
        res = u_t - diffusion * u_xx - (y_hat - y_hat**3)
        loss_pde = (res**2).mean()

        ic_x = x_t0.to(device=xt.device, dtype=xt.dtype)
        ic_u = u0_t.to(device=xt.device, dtype=xt.dtype)
        loss_ic = ((model(ic_x) - ic_u) ** 2).mean()

        xl, xr = batch["x_left"], batch["x_right"]
        ul, ur = model(xl), model(xr)
        ul_x = d(ul, xl, 0, order=1)
        ur_x = d(ur, xr, 0, order=1)
        loss_bc = ((ul - ur) ** 2).mean() + ((ul_x - ur_x) ** 2).mean()

        total = loss_pde + 10.0 * loss_ic + 5.0 * loss_bc
        return {"total": total, "pde": loss_pde, "ic": loss_ic, "bc": loss_bc}

    loader = _CollocationLoader(length=length, t_end=t_end, n_col=512, n_bc=64, seed=seed)
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainConfig(
            epochs=epochs,
            lr=3e-3,
            device="cpu",
            seed=seed,
            log_dir=tmpdir,
            run_name="allen_cahn_pinn",
            save_best=False,
        )
        trainer = Trainer(net, loss_fn=loss_fn, metrics=[])
        trainer.fit(loader, cfg=cfg)

    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def run_benchmark(*, full: bool = False, repeats: int | None = None) -> dict[str, Any]:
    """Run the 1-D Allen-Cahn reaction-diffusion defect correction benchmark.

    Parameters
    ----------
    full : when ``False`` (default), uses compact training budgets; when ``True``,
        uses larger training datasets and longer training runs.
    repeats : number of timed repetitions for median/p95 latency (default 7, or 15 in
        ``--full`` mode).

    Returns
    -------
    Dictionary with problem metadata, solver tolerances, reference verification,
    direct-solver baselines, per-case comparisons, weight-freeze audit, and summary.
    """
    n_repeats = repeats if repeats is not None else (15 if full else 7)
    diffusion = 1e-2
    n_x = 64
    length = 2.0
    dt_step = 0.05
    n_frames = 20  # T = 1.0
    t_grid = np.arange(n_frames + 1, dtype=float) * dt_step

    solver = ReactionDiffusion1D("allen_cahn", diffusion=diffusion, n=n_x, length=length, dt=dt_step)
    fine_solver = ReactionDiffusion1D(
        "allen_cahn", diffusion=diffusion, n=n_x, length=length, dt=dt_step / 4.0
    )

    # Verify reference ETDRK4 trajectory accuracy against 4x refined time step
    u0_check = _formed_initial_state(solver, seed=101)
    ref_base = solver.trajectory(u0_check, n_frames, every=1)
    ref_fine = fine_solver.trajectory(u0_check, n_frames, every=4)
    ref_self_error = _rel_l2(ref_base, ref_fine)

    # Build training dataset for FNO and DeepONet steppers (held-out generalization models)
    n_train = 45 if full else 20
    fno_steps = 900 if full else 350
    don_steps = 1200 if full else 450
    pinn_epochs = 600 if full else 250

    X_list, Y_list = [], []
    for seed in range(n_train):
        u0_tr = _formed_initial_state(solver, seed=seed)
        tr = solver.trajectory(u0_tr, n_frames, every=1)
        X_list.append(tr[:-1])
        Y_list.append(tr[1:])
    X_train = np.concatenate(X_list, axis=0)
    Y_train = np.concatenate(Y_list, axis=0)

    fno_model, fno_step = _train_frozen_stepper(
        "fno", {"width": 24, "modes": 12}, X_train, Y_train - X_train, steps=fno_steps, lr=2e-3, seed=0
    )
    don_model, don_step = _train_frozen_stepper(
        "deeponet", {"hidden": 96, "p": 48, "depth": 2}, X_train, Y_train - X_train, steps=don_steps, lr=1e-3, seed=1
    )

    # Test initial conditions (unseen by FNO/DeepONet; case 0 used for in-instance PINN fit)
    test_cases = [
        ("in_dist_seed_101", _formed_initial_state(solver, seed=101, amplitude=0.35, modes=6)),
        ("in_dist_seed_202", _formed_initial_state(solver, seed=202, amplitude=0.35, modes=6)),
        ("ood_high_mode_303", _formed_initial_state(solver, seed=303, amplitude=0.65, modes=10, warmup_steps=15)),
    ]

    # Train a frozen coordinate PINN via Trainer directly on test case 0 (in-instance fit, NOT held-out)
    pinn_model = _train_frozen_pinn(
        solver.x,
        t_grid,
        test_cases[0][1],
        diffusion=diffusion,
        length=length,
        epochs=pinn_epochs,
        seed=2,
    )

    digests_before = {
        "fno": _state_digest(fno_model),
        "deeponet": _state_digest(don_model),
        "pinn": _state_digest(pinn_model),
    }

    default_cfg = DefectConfig(
        max_iter=8,
        abs_tol=1e-8,
        rel_tol=1e-6,
        krylov_tol=1e-10,
        linear_solver="auto",
        trust_radius=2.0,
    )
    one_step_cfg = DefectConfig(
        max_iter=1,
        abs_tol=1e-8,
        rel_tol=1e-6,
        krylov_tol=1e-10,
        linear_solver="auto",
        trust_radius=2.0,
    )
    fd2_sparse_cfg = DefectConfig(
        max_iter=8,
        abs_tol=1e-8,
        rel_tol=1e-6,
        formulation="newton",
        linear_solver="sparse",
        trust_radius=2.0,
    )
    qp_mg_cfg = DefectConfig(
        max_iter=8,
        abs_tol=1e-8,
        rel_tol=1e-6,
        krylov_tol=1e-10,
        formulation="constrained_qp",
        linear_solver="matrix_free",
        preconditioner="multigrid",
        regularization=1e-10,
    )

    fno_corrector = FrozenSurrogateCorrector(fno_step, mode="stepper", config=default_cfg, name="frozen_fno")
    don_corrector = FrozenSurrogateCorrector(don_step, mode="stepper", config=default_cfg, name="frozen_deeponet")
    pinn_corrector = FrozenSurrogateCorrector(
        pinn_model, mode="coords", config=default_cfg, name="frozen_pinn (in-instance fit)"
    )

    comparisons: list[DefectComparisonResult] = []
    baseline_rows: list[dict[str, Any]] = []

    # 1. Held-out (FNO/DeepONet) + in-instance (PINN) evaluation vs. direct-solver baselines
    for case_name, u0_test in test_cases:
        ref_traj = fine_solver.trajectory(u0_test, n_frames, every=4)
        problem = SemilinearParabolicProblem(
            x=solver.x,
            t=t_grid,
            u0=u0_test,
            diffusion=diffusion,
            reaction="allen_cahn",
            boundary=BoundarySpec("periodic"),
            spatial_scheme="spectral",
            theta=0.5,
            bounds=(-1.05, 1.05),
            name=case_name,
        )
        problem_fd2 = SemilinearParabolicProblem(
            x=solver.x,
            t=t_grid,
            u0=u0_test,
            diffusion=diffusion,
            reaction="allen_cahn",
            boundary=BoundarySpec("periodic"),
            spatial_scheme="fd2",
            theta=0.5,
            bounds=(-1.05, 1.05),
            name=f"{case_name}_fd2",
        )

        # --- Direct solver baselines (same output grid (nt, nx), no surrogate) ---
        u_etd, etd_med_ms, etd_p95_ms = _time_repeated(
            lambda u0=u0_test: solver.trajectory(u0, n_frames, every=1), repeats=n_repeats
        )
        etd_def = compute_defect(problem, u_etd)
        baseline_rows.append(
            {
                "case": case_name,
                "method": "direct_etdrk4 (dt=0.05)",
                "regime": "direct_solver",
                "rel_l2": _rel_l2(u_etd, ref_traj),
                "pde_residual": etd_def.pde_rms,
                "median_ms": etd_med_ms,
                "p95_ms": etd_p95_ms,
                "iters": 0,
            }
        )

        u_const = np.repeat(u0_test[None, :], len(t_grid), axis=0)
        res_dir_fd2, dir_fd2_med_ms, dir_fd2_p95_ms = _time_repeated(
            lambda p=problem_fd2, u=u_const: correct_semilinear_parabolic(p, u, fd2_sparse_cfg),
            repeats=n_repeats,
        )
        baseline_rows.append(
            {
                "case": case_name,
                "method": "direct_cn_fd2_sparse",
                "regime": "direct_solver",
                "rel_l2": _rel_l2(res_dir_fd2.u_corrected, ref_traj),
                "pde_residual": res_dir_fd2.final_defect.pde_rms,
                "median_ms": dir_fd2_med_ms,
                "p95_ms": dir_fd2_p95_ms,
                "iters": res_dir_fd2.iterations,
            }
        )

        res_dir_spec, dir_spec_med_ms, dir_spec_p95_ms = _time_repeated(
            lambda p=problem, u=u_const: correct_semilinear_parabolic(p, u, default_cfg),
            repeats=n_repeats,
        )
        baseline_rows.append(
            {
                "case": case_name,
                "method": "direct_cn_spectral",
                "regime": "direct_solver",
                "rel_l2": _rel_l2(res_dir_spec.u_corrected, ref_traj),
                "pde_residual": res_dir_spec.final_defect.pde_rms,
                "median_ms": dir_spec_med_ms,
                "p95_ms": dir_spec_p95_ms,
                "iters": res_dir_spec.iterations,
            }
        )

        # --- Surrogate alone vs. Surrogate + Defect Correction (end-to-end repeated timing) ---
        for corr, regime_label in [
            (fno_corrector, "held_out"),
            (don_corrector, "held_out"),
        ]:
            (u_raw, _), surr_med_ms, surr_p95_ms = _time_repeated(
                lambda c=corr, p=problem: c.predict_raw(p), repeats=n_repeats
            )
            raw_def = compute_defect(problem, u_raw)
            baseline_rows.append(
                {
                    "case": case_name,
                    "method": f"{corr.name} (alone)",
                    "regime": regime_label,
                    "rel_l2": _rel_l2(u_raw, ref_traj),
                    "pde_residual": raw_def.pde_rms,
                    "median_ms": surr_med_ms,
                    "p95_ms": surr_p95_ms,
                    "iters": 0,
                }
            )

            (res_e2e, _), e2e_med_ms, e2e_p95_ms = _time_repeated(
                lambda c=corr, p=problem: c.predict(p, config=default_cfg), repeats=n_repeats
            )
            comp_e2e = evaluate_defect_correction(
                res_e2e,
                ref_traj,
                surrogate_time_s=surr_med_ms * 1e-3,
                case_name=case_name,
                surrogate_name=corr.name,
            )
            comparisons.append(comp_e2e)
            baseline_rows.append(
                {
                    "case": case_name,
                    "method": f"{corr.name} + defect_spectral",
                    "regime": regime_label,
                    "rel_l2": comp_e2e.rel_l2_after,
                    "pde_residual": comp_e2e.pde_residual_after,
                    "median_ms": e2e_med_ms,
                    "p95_ms": e2e_p95_ms,
                    "iters": res_e2e.iterations,
                }
            )

        # Extra speed/accuracy variants on case 0 for FNO + in-instance PINN
        if case_name == test_cases[0][0]:
            (res_1, _), e2e_1_med, e2e_1_p95 = _time_repeated(
                lambda p=problem: fno_corrector.predict(p, config=one_step_cfg), repeats=n_repeats
            )
            comp_fno_1 = evaluate_defect_correction(
                res_1, ref_traj, surrogate_time_s=0.0, case_name=f"{case_name}_1iter", surrogate_name="frozen_fno"
            )
            comparisons.append(comp_fno_1)
            baseline_rows.append(
                {
                    "case": case_name,
                    "method": "frozen_fno + defect_spectral (1 iter)",
                    "regime": "held_out",
                    "rel_l2": comp_fno_1.rel_l2_after,
                    "pde_residual": comp_fno_1.pde_residual_after,
                    "median_ms": e2e_1_med,
                    "p95_ms": e2e_1_p95,
                    "iters": res_1.iterations,
                }
            )

            (res_fd2, _), e2e_fd2_med, e2e_fd2_p95 = _time_repeated(
                lambda p=problem_fd2: fno_corrector.predict(p, config=fd2_sparse_cfg), repeats=n_repeats
            )
            comp_fno_fd2 = evaluate_defect_correction(
                res_fd2, ref_traj, surrogate_time_s=0.0, case_name=f"{case_name}_fd2_sparse", surrogate_name="frozen_fno"
            )
            comparisons.append(comp_fno_fd2)
            baseline_rows.append(
                {
                    "case": case_name,
                    "method": "frozen_fno + defect_fd2_sparse",
                    "regime": "held_out",
                    "rel_l2": comp_fno_fd2.rel_l2_after,
                    "pde_residual": comp_fno_fd2.pde_residual_after,
                    "median_ms": e2e_fd2_med,
                    "p95_ms": e2e_fd2_p95,
                    "iters": res_fd2.iterations,
                }
            )

            comp_qp_mg, _ = fno_corrector.evaluate(
                problem_fd2, ref_traj, case_name=f"{case_name}_qp_multigrid", config=qp_mg_cfg
            )
            comparisons.append(comp_qp_mg)

            # In-instance PINN (explicitly labeled as in-instance fit, not held-out generalization)
            (u_pinn_raw, _), pinn_med_ms, pinn_p95_ms = _time_repeated(
                lambda p=problem: pinn_corrector.predict_raw(p), repeats=n_repeats
            )
            pinn_raw_def = compute_defect(problem, u_pinn_raw)
            baseline_rows.append(
                {
                    "case": case_name,
                    "method": "frozen_pinn (in-instance fit, alone)",
                    "regime": "in_instance_fit",
                    "rel_l2": _rel_l2(u_pinn_raw, ref_traj),
                    "pde_residual": pinn_raw_def.pde_rms,
                    "median_ms": pinn_med_ms,
                    "p95_ms": pinn_p95_ms,
                    "iters": 0,
                }
            )
            (res_pinn, _), pinn_e2e_med, pinn_e2e_p95 = _time_repeated(
                lambda p=problem: pinn_corrector.predict(p, config=default_cfg), repeats=n_repeats
            )
            comp_pinn = evaluate_defect_correction(
                res_pinn,
                ref_traj,
                surrogate_time_s=pinn_med_ms * 1e-3,
                case_name=f"{case_name} [in-instance fit]",
                surrogate_name="frozen_pinn (in-instance fit)",
            )
            comparisons.append(comp_pinn)
            baseline_rows.append(
                {
                    "case": case_name,
                    "method": "frozen_pinn (in-instance fit) + defect_spectral",
                    "regime": "in_instance_fit",
                    "rel_l2": comp_pinn.rel_l2_after,
                    "pde_residual": comp_pinn.pde_residual_after,
                    "median_ms": pinn_e2e_med,
                    "p95_ms": pinn_e2e_p95,
                    "iters": res_pinn.iterations,
                }
            )

    # 2. Failure mode A: Lower PDE residual that INCREASES solution error (NOT a win!)
    u0_mismatch = test_cases[0][1]
    ref_mismatch = fine_solver.trajectory(u0_mismatch, n_frames, every=4)
    u_fno_raw, t_fno_raw = fno_corrector.predict_raw(
        SemilinearParabolicProblem(
            x=solver.x, t=t_grid, u0=u0_mismatch, diffusion=diffusion, reaction="allen_cahn"
        )
    )
    misspecified_problem = SemilinearParabolicProblem(
        x=solver.x,
        t=t_grid,
        u0=u0_mismatch,
        diffusion=5.0 * diffusion,  # mismatched physics parameter
        reaction="allen_cahn",
        boundary=BoundarySpec("periodic"),
        spatial_scheme="spectral",
        theta=0.5,
        name="failure_misspecified_diffusion",
    )
    res_mismatch = correct_semilinear_parabolic(misspecified_problem, u_fno_raw, config=default_cfg)
    comp_mismatch = evaluate_defect_correction(
        res_mismatch,
        ref_mismatch,
        surrogate_time_s=t_fno_raw,
        case_name="failure_misspecified_diffusion",
        surrogate_name="frozen_fno",
    )
    comparisons.append(comp_mismatch)

    # Coarse Backward-Euler corrector (dt = 0.50, theta = 1.0, FD2) on an already-accurate surrogate
    coarse_stride = 10
    t_coarse = t_grid[::coarse_stride]
    ref_coarse = ref_mismatch[::coarse_stride]
    rng_acc = np.random.default_rng(7)
    u_accurate_surrogate = ref_coarse + 0.002 * rng_acc.standard_normal(ref_coarse.shape)
    coarse_problem = SemilinearParabolicProblem(
        x=solver.x,
        t=t_coarse,
        u0=u0_mismatch,
        diffusion=diffusion,
        reaction="allen_cahn",
        boundary=BoundarySpec("periodic"),
        spatial_scheme="fd2",
        theta=1.0,
        name="failure_coarse_discretization",
    )
    res_coarse = correct_semilinear_parabolic(coarse_problem, u_accurate_surrogate, config=default_cfg)
    comp_coarse = evaluate_defect_correction(
        res_coarse,
        ref_coarse,
        surrogate_time_s=0.001,
        case_name="failure_coarse_discretization",
        surrogate_name="accurate_surrogate",
    )
    comparisons.append(comp_coarse)

    # 3. Failure mode B: Early stall under a severe perturbation + tight trust region
    u_corrupt = ref_mismatch.copy()
    u_corrupt[1:] = 8.0 * np.sign(ref_mismatch[1:] + 1e-3)
    stiff_problem = SemilinearParabolicProblem(
        x=solver.x,
        t=t_grid,
        u0=u0_mismatch,
        diffusion=diffusion,
        reaction="allen_cahn",
        boundary=BoundarySpec("periodic"),
        spatial_scheme="fd2",
        theta=0.5,
        bounds=(-1.05, 1.05),
        name="failure_early_stall_tight_tr",
    )
    stall_cfg = DefectConfig(
        max_iter=3,
        trust_radius=1e-4,
        min_trust_radius=5e-5,
        max_backtracks=1,
        min_relative_progress=0.05,
    )
    res_stall = correct_semilinear_parabolic(stiff_problem, u_corrupt, config=stall_cfg)
    comp_stall = evaluate_defect_correction(
        res_stall,
        ref_mismatch,
        surrogate_time_s=0.0,
        case_name="failure_early_stall_tight_tr",
        surrogate_name="corrupted_surrogate",
    )
    comparisons.append(comp_stall)

    # 4. Failure mode C: Complete rejection / safe fallback on a singular slab
    t_sing = np.array([0.0, 1.0], dtype=float)
    ref_sing = np.stack([u0_mismatch, ref_mismatch[-1]], axis=0)
    u_sing = np.stack([u0_mismatch, np.zeros_like(u0_mismatch)], axis=0)
    singular_problem = SemilinearParabolicProblem(
        x=solver.x,
        t=t_sing,
        u0=u0_mismatch,
        diffusion=diffusion,
        reaction="allen_cahn",
        boundary=BoundarySpec("periodic"),
        spatial_scheme="fd2",
        theta=1.0,
        bounds=None,
        name="failure_singular_fallback",
    )
    fallback_cfg = DefectConfig(
        max_iter=3,
        formulation="newton",
        linear_solver="sparse",
        regularization=0.0,
        max_backtracks=2,
    )
    res_fb = correct_semilinear_parabolic(singular_problem, u_sing, config=fallback_cfg)
    comp_fb = evaluate_defect_correction(
        res_fb,
        ref_sing,
        surrogate_time_s=0.0,
        case_name="failure_singular_fallback",
        surrogate_name="zero_collapse_surrogate",
    )
    comparisons.append(comp_fb)

    digests_after = {
        "fno": _state_digest(fno_model),
        "deeponet": _state_digest(don_model),
        "pinn": _state_digest(pinn_model),
    }
    weights_unchanged = digests_before == digests_after

    return {
        "benchmark": "1d_allen_cahn_reaction_diffusion_defect_correction",
        "mode": "full" if full else "standard",
        "timing_repeats": n_repeats,
        "pde": {
            "equation": "u_t = D * u_xx + u - u^3",
            "diffusion": diffusion,
            "domain": [0.0, length],
            "nx": n_x,
            "nt": len(t_grid),
            "dt": dt_step,
            "boundary": "periodic",
            "reference_solver": "ReactionDiffusion1D (4x-refined spectral ETDRK4, dt=0.0125)",
            "reference_temporal_self_error_rel_l2": ref_self_error,
        },
        "solver_tolerances": {
            "abs_tol": default_cfg.abs_tol,
            "rel_tol": default_cfg.rel_tol,
            "krylov_tol": default_cfg.krylov_tol,
            "max_iter": default_cfg.max_iter,
        },
        "weights_frozen_verified": weights_unchanged,
        "baselines": baseline_rows,
        "cases": [c.to_dict() for c in comparisons],
        "summary": {
            "total_cases": len(comparisons),
            "wins": sum(1 for c in comparisons if c.win),
            "residual_only_error_degraded": sum(
                1 for c in comparisons if c.status == "residual_only_error_degraded"
            ),
            "stalled_or_fallback": sum(
                1 for c in comparisons if c.status in ("stalled", "fallback") or c.stalled
            ),
        },
    }


def format_report(report: dict[str, Any]) -> str:
    """Render a readable Markdown summary table, direct-solver baseline, and convergence notes."""
    tol = report["solver_tolerances"]
    lines = [
        "# Reaction-Diffusion Inference-Time Defect Correction Benchmark (#3662)",
        "",
        f"- **PDE**: `{report['pde']['equation']}` (D={report['pde']['diffusion']}, "
        f"nx={report['pde']['nx']}, nt={report['pde']['nt']}, dt={report['pde']['dt']}, periodic)",
        f"- **Reference**: {report['pde']['reference_solver']} "
        f"(dt=0.05 vs dt=0.0125 self-check rel L2 = {report['pde']['reference_temporal_self_error_rel_l2']:.2e})",
        f"- **Defect/Direct CN tolerances**: `abs_tol={tol['abs_tol']:.0e}`, `rel_tol={tol['rel_tol']:.0e}`, "
        f"`krylov_tol={tol['krylov_tol']:.0e}`, `max_iter={tol['max_iter']}`",
        f"- **Timing**: median and p95 wall-clock latency over `{report['timing_repeats']}` runs (1 warmup)",
        f"- **Surrogate weights frozen verified**: `{report['weights_frozen_verified']}`",
        "- **Note on PINN**: `frozen_pinn (in-instance fit)` was trained via `Trainer` on `in_dist_seed_101` "
        "and is reported as an in-instance fit, not held-out generalization.",
        "",
        "## End-to-End Comparison vs. Direct-Solver Baselines (Same Grid & Reference)",
        "",
        "| Case | Method | Regime | Rel L2 | PDE Res | Median ms | p95 ms | Iters |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["baselines"]:
        lines.append(
            f"| {row['case']} | {row['method']} | `{row['regime']}` "
            f"| {row['rel_l2']:.3e} | {row['pde_residual']:.2e} "
            f"| {row['median_ms']:.2f} | {row['p95_ms']:.2f} | {row['iters']} |"
        )

    lines.extend(
        [
            "",
            "## Before-vs-After Defect Correction (Including Failure & Degradation Cases)",
            "",
            "| Case | Surrogate | Rel L2 Before | Rel L2 After | Err Δ | PDE Res Before | PDE Res After | +Defect ms | Iters | Status | Win |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for c in report["cases"]:
        sign = "-" if c["error_reduction_pct"] >= 0 else "+"
        err_delta = f"{sign}{abs(c['error_reduction_pct']):.1f}%"
        lines.append(
            f"| {c['case_name']} | {c['surrogate_name']} "
            f"| {c['rel_l2_before']:.3e} | {c['rel_l2_after']:.3e} | {err_delta} "
            f"| {c['pde_residual_before']:.2e} | {c['pde_residual_after']:.2e} "
            f"| {c['added_time_ms']:.2f} "
            f"| {c['iterations']}/{c['attempted_iterations']} | `{c['status']}` | {c['win']} |"
        )

    lines.extend(["", "## Residual Histories & Failure Notes", ""])
    for c in report["cases"]:
        hist = ", ".join(f"{v:.2e}" for v in c["residual_history"])
        lines.append(f"- **{c['case_name']} ({c['surrogate_name']})**: [{hist}] — {c['note']}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="1-D reaction-diffusion defect correction benchmark (#3662)")
    ap.add_argument("--full", action="store_true", help="larger training set and longer surrogate training")
    ap.add_argument("--repeats", type=int, default=None, help="timed repetitions for median/p95 latency")
    ap.add_argument("--json", type=Path, default=None, help="optional path to write JSON report")
    args = ap.parse_args()

    report = run_benchmark(full=args.full, repeats=args.repeats)
    print(format_report(report))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json}")


if __name__ == "__main__":
    main()
