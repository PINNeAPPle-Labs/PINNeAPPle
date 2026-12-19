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
1. Train neural surrogates (FNO stepper, DeepONet stepper, and a coordinate MLP PINN)
   and **freeze** their parameters (SHA-256 weight digests verified before and after
   inference).
2. On the same held-out test cases, compare each frozen surrogate **before** and **after**
   inference-time physics-constrained defect correction (:mod:`pinneapple_analysis.surrogate.defect_correction`).
3. Report solution error against the reference, PDE residual, added inference time,
   iteration count, and residual history.
4. Explicitly include failure/edge cases where correction **stalls / falls back** or where
   **a lower PDE residual increases the solution error** (flagged as ``win=False``).

Usage::

    python benchmarks/reaction_diffusion_defect_correction.py
    python benchmarks/reaction_diffusion_defect_correction.py --full --json results/rd_defect.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
    correct_semilinear_parabolic,
    evaluate_defect_correction,
)
from pinneapple_analysis.validation.pinn import d, mlp
from pinneapple_neural.utils import fit_supervised
from pinneapple_simulation.numerical_solvers.reaction_diffusion import ReactionDiffusion1D


def _state_digest(model: torch.nn.Module) -> str:
    """SHA-256 digest of all model parameters to prove the surrogate stays frozen."""
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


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
            if isinstance(out, (tuple, list)):
                out = out[0]
            return u + scale * out.detach().cpu().numpy()[0].astype(float)

    return model, step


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
    """Train a compact coordinate MLP PINN on periodic Allen-Cahn and freeze it."""
    torch.manual_seed(seed)
    net = mlp(2, 1, width=48, depth=3)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)

    t_end = float(t[-1])
    x_t0 = torch.tensor(np.stack([x, np.zeros_like(x)], axis=1), dtype=torch.float32)
    u0_t = torch.tensor(u0[:, None], dtype=torch.float32)

    rng = np.random.default_rng(seed)
    n_col = 512
    n_bc = 64

    for _ in range(epochs):
        opt.zero_grad()
        # Collocation points in (0, L) x (0, T)
        xc = rng.uniform(0.0, length, size=(n_col, 1))
        tc = rng.uniform(0.0, t_end, size=(n_col, 1))
        xt = torch.tensor(np.hstack([xc, tc]), dtype=torch.float32, requires_grad=True)
        u = net(xt)
        u_t = d(u, xt, 1, order=1)
        u_xx = d(u, xt, 0, order=2)
        res = u_t - diffusion * u_xx - (u - u**3)
        loss_pde = (res**2).mean()

        # Initial condition loss
        loss_ic = ((net(x_t0) - u0_t) ** 2).mean()

        # Periodic boundary loss: u(0, t) = u(L, t) and u_x(0, t) = u_x(L, t)
        tb = rng.uniform(0.0, t_end, size=(n_bc, 1))
        x_left = torch.tensor(np.hstack([np.zeros_like(tb), tb]), dtype=torch.float32, requires_grad=True)
        x_right = torch.tensor(np.hstack([np.full_like(tb, length), tb]), dtype=torch.float32, requires_grad=True)
        ul, ur = net(x_left), net(x_right)
        ul_x = d(ul, x_left, 0, order=1)
        ur_x = d(ur, x_right, 0, order=1)
        loss_bc = ((ul - ur) ** 2).mean() + ((ul_x - ur_x) ** 2).mean()

        loss = loss_pde + 10.0 * loss_ic + 5.0 * loss_bc
        loss.backward()
        opt.step()

    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def run_benchmark(*, full: bool = False) -> dict[str, Any]:
    """Run the 1-D Allen-Cahn reaction-diffusion defect correction benchmark.

    Parameters
    ----------
    full : when ``False`` (default), uses compact training budgets (~10-15 s on CPU);
        when ``True``, uses larger training datasets and longer training runs.

    Returns
    -------
    Dictionary with problem metadata, reference verification, per-case comparisons,
    weight-freeze audit, and aggregate statistics.
    """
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
    ref_self_error = float(
        np.linalg.norm(ref_base - ref_fine) / max(float(np.linalg.norm(ref_fine)), 1e-12)
    )

    # Build training dataset for FNO and DeepONet steppers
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

    # Held-out test initial conditions (same problem, unseen seeds; one OOD higher-mode case)
    test_cases = [
        ("in_dist_seed_101", _formed_initial_state(solver, seed=101, amplitude=0.35, modes=6)),
        ("in_dist_seed_202", _formed_initial_state(solver, seed=202, amplitude=0.35, modes=6)),
        ("ood_high_mode_303", _formed_initial_state(solver, seed=303, amplitude=0.65, modes=10, warmup_steps=15)),
    ]

    # Train a frozen coordinate PINN specifically on test case 0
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
        linear_solver="auto",
        trust_radius=2.0,
    )

    fno_corrector = FrozenSurrogateCorrector(fno_step, mode="stepper", config=default_cfg, name="frozen_fno")
    don_corrector = FrozenSurrogateCorrector(don_step, mode="stepper", config=default_cfg, name="frozen_deeponet")
    pinn_corrector = FrozenSurrogateCorrector(pinn_model, mode="coords", config=default_cfg, name="frozen_pinn")

    comparisons: list[DefectComparisonResult] = []

    # 1. Standard held-out evaluation on identical test cases: FNO, DeepONet, and PINN
    for case_name, u0_test in test_cases:
        ref_traj = solver.trajectory(u0_test, n_frames, every=1)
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

        comp_fno, _ = fno_corrector.evaluate(problem, ref_traj, case_name=case_name)
        comparisons.append(comp_fno)

        # Also measure 1-step budget and constrained_qp+multigrid on the first case
        if case_name == test_cases[0][0]:
            one_step_cfg = DefectConfig(
                max_iter=1,
                abs_tol=1e-8,
                rel_tol=1e-6,
                linear_solver="auto",
                trust_radius=2.0,
            )
            comp_fno_1, _ = fno_corrector.evaluate(
                problem, ref_traj, case_name=f"{case_name}_1iter", config=one_step_cfg
            )
            comparisons.append(comp_fno_1)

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
                name=f"{case_name}_qp_mg",
            )
            qp_mg_cfg = DefectConfig(
                max_iter=8,
                abs_tol=1e-8,
                rel_tol=1e-6,
                formulation="constrained_qp",
                linear_solver="matrix_free",
                preconditioner="multigrid",
                regularization=1e-10,
            )
            comp_qp_mg, _ = fno_corrector.evaluate(
                problem_fd2, ref_traj, case_name=f"{case_name}_qp_multigrid", config=qp_mg_cfg
            )
            comparisons.append(comp_qp_mg)

        comp_don, _ = don_corrector.evaluate(problem, ref_traj, case_name=case_name)
        comparisons.append(comp_don)

        if case_name == test_cases[0][0]:
            comp_pinn, _ = pinn_corrector.evaluate(problem, ref_traj, case_name=case_name)
            comparisons.append(comp_pinn)

    # 2. Failure mode A: Lower PDE residual that INCREASES solution error (NOT a win!)
    #    Case A1: Misspecified PDE parameter (wrong diffusion D_corr = 5 * D) applied to
    #    the frozen FNO rollout on test case 0.
    u0_mismatch = test_cases[0][1]
    ref_mismatch = solver.trajectory(u0_mismatch, n_frames, every=1)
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

    #    Case A2: Coarse Backward-Euler corrector (dt = 0.50, theta = 1.0, FD2) applied to an
    #    already-accurate surrogate (0.3% initial error) -> residual drops to ~1e-10 while
    #    coarse discretization truncation error worsens solution error against exact ETDRK4.
    coarse_stride = 10  # dt_coarse = 0.50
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
        theta=1.0,  # 1st-order temporal truncation error dominates at dt=0.50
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

    # 4. Failure mode C: Complete rejection / safe fallback when the linearized slab operator
    #    is singular (stiff reaction with dt=1.0, theta=1.0, u_hat=0 => 1/dt - theta*R'(0) = 0
    #    on zero-frequency mode, causing Newton step rejection and safe fallback to u_hat).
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
        "pde": {
            "equation": "u_t = D * u_xx + u - u^3",
            "diffusion": diffusion,
            "domain": [0.0, length],
            "nx": n_x,
            "nt": len(t_grid),
            "dt": dt_step,
            "boundary": "periodic",
            "reference_solver": "ReactionDiffusion1D (spectral ETDRK4)",
            "reference_temporal_self_error_rel_l2": ref_self_error,
        },
        "weights_frozen_verified": weights_unchanged,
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
    """Render a readable Markdown summary table and convergence notes."""
    lines = [
        "# Reaction-Diffusion Inference-Time Defect Correction Benchmark (#3662)",
        "",
        f"- **PDE**: `{report['pde']['equation']}` (D={report['pde']['diffusion']}, "
        f"nx={report['pde']['nx']}, nt={report['pde']['nt']}, dt={report['pde']['dt']}, periodic)",
        f"- **Reference**: {report['pde']['reference_solver']} "
        f"(4x-refined temporal check rel L2 = {report['pde']['reference_temporal_self_error_rel_l2']:.2e})",
        f"- **Surrogate weights frozen verified**: `{report['weights_frozen_verified']}`",
        "",
        "| Case | Surrogate | Rel L2 Before | Rel L2 After | Err Δ | PDE Res Before | PDE Res After | Surrogate ms | +Defect ms | Iters | Status | Win |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for c in report["cases"]:
        sign = "-" if c["error_reduction_pct"] >= 0 else "+"
        err_delta = f"{sign}{abs(c['error_reduction_pct']):.1f}%"
        lines.append(
            f"| {c['case_name']} | {c['surrogate_name']} "
            f"| {c['rel_l2_before']:.3e} | {c['rel_l2_after']:.3e} | {err_delta} "
            f"| {c['pde_residual_before']:.2e} | {c['pde_residual_after']:.2e} "
            f"| {1e3 * c['surrogate_time_s']:.2f} | {c['added_time_ms']:.2f} "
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
    ap.add_argument("--json", type=Path, default=None, help="optional path to write JSON report")
    args = ap.parse_args()

    report = run_benchmark(full=args.full)
    print(format_report(report))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json}")


if __name__ == "__main__":
    main()
