"""Unit and integration tests for inference-time PDE defect correction (#3662)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from pinneapple_analysis.surrogate.defect_correction import (
    BoundarySpec,
    DefectConfig,
    FrozenSurrogateCorrector,
    SemilinearParabolicProblem,
    _krylov_tol_kwargs,
    _make_slab_matvecs,
    compute_defect,
    correct_semilinear_parabolic,
    evaluate_defect_correction,
)
from pinneapple_simulation.numerical_solvers.reaction_diffusion import ReactionDiffusion1D


def _manufactured_allen_cahn(
    x: np.ndarray,
    t: np.ndarray,
    *,
    diffusion: float,
    k: float,
    decay: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact manufactured solution u*(x, t) = exp(-decay * t) * sin(k * x) for Allen-Cahn."""
    X, T = np.meshgrid(x, t, indexing="xy")
    u_star = np.exp(-decay * T) * np.sin(k * X)
    u_t = -decay * u_star
    u_xx = -(k**2) * u_star
    forcing = u_t - diffusion * u_xx - (u_star - u_star**3)
    return u_star, forcing


# ---------------------------------------------------------------------------
# Manufactured solutions across boundary conditions and spatial schemes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spatial_scheme", ["spectral", "fd2"])
def test_manufactured_periodic_convergence(spatial_scheme: str) -> None:
    nx, nt = 48, 25
    length = 2.0 * np.pi
    x = length * np.arange(nx) / nx
    t = np.linspace(0.0, 0.5, nt)
    diffusion = 0.05

    u_star, forcing = _manufactured_allen_cahn(x, t, diffusion=diffusion, k=1.0, decay=0.4)
    problem = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=u_star[0],
        diffusion=diffusion,
        reaction="allen_cahn",
        forcing=forcing,
        boundary=BoundarySpec("periodic"),
        spatial_scheme=spatial_scheme,
        theta=0.5,
    )

    rng = np.random.default_rng(0)
    u_hat = u_star + 0.15 * rng.standard_normal(u_star.shape)
    res = correct_semilinear_parabolic(problem, u_hat, DefectConfig(max_iter=8))
    comp = evaluate_defect_correction(res, u_star, case_name=f"periodic_{spatial_scheme}")

    assert res.converged
    assert not res.stalled
    assert not res.fallback_triggered
    assert res.iterations <= 5
    assert comp.win is True
    assert comp.status == "improved"
    assert comp.rel_l2_after < 5e-3
    assert comp.rel_l2_after < comp.rel_l2_before * 0.05
    assert comp.total_residual_after < 1e-7
    assert res.residual_history[0] > res.residual_history[-1]


def test_manufactured_dirichlet_nonhomogeneous() -> None:
    nx, nt = 41, 21
    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, 0.4, nt)
    diffusion = 0.08
    X, T = np.meshgrid(x, t, indexing="xy")

    # Non-zero time-varying Dirichlet boundaries
    u_star = 0.3 + 0.5 * np.exp(-0.5 * T) * np.cos(np.pi * X)
    u_t = -0.25 * np.exp(-0.5 * T) * np.cos(np.pi * X)
    u_xx = -(np.pi**2) * 0.5 * np.exp(-0.5 * T) * np.cos(np.pi * X)
    forcing = u_t - diffusion * u_xx - u_star * (1.0 - u_star)

    bc = BoundarySpec(
        kind="dirichlet",
        left=u_star[:, 0],
        right=u_star[:, -1],
    )
    problem = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=u_star[0],
        diffusion=diffusion,
        reaction="fisher",
        forcing=forcing,
        boundary=bc,
        spatial_scheme="fd2",
        theta=0.5,
    )

    rng = np.random.default_rng(1)
    u_hat = u_star + 0.2 * rng.standard_normal(u_star.shape)
    res = correct_semilinear_parabolic(problem, u_hat, DefectConfig(max_iter=8))
    comp = evaluate_defect_correction(res, u_star, case_name="dirichlet_fisher")

    assert res.converged
    assert comp.win is True
    assert comp.ic_residual_after < 1e-12
    assert comp.bc_residual_after < 1e-12
    assert comp.rel_l2_after < 1e-3


def test_manufactured_neumann_nonhomogeneous() -> None:
    nx, nt = 41, 21
    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, 0.4, nt)
    diffusion = 0.05
    X, T = np.meshgrid(x, t, indexing="xy")

    u_star = np.exp(-0.3 * T) * np.sin(0.5 * np.pi * X + 0.2)
    u_t = -0.3 * u_star
    u_xx = -((0.5 * np.pi) ** 2) * u_star
    forcing = u_t - diffusion * u_xx - (u_star - u_star**3)

    q_left = 0.5 * np.pi * np.exp(-0.3 * t) * np.cos(0.2)
    q_right = 0.5 * np.pi * np.exp(-0.3 * t) * np.cos(0.5 * np.pi + 0.2)
    problem = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=u_star[0],
        diffusion=diffusion,
        reaction="allen_cahn",
        forcing=forcing,
        boundary=BoundarySpec(kind="neumann", left=q_left, right=q_right),
        spatial_scheme="fd2",
        theta=0.5,
    )

    rng = np.random.default_rng(2)
    u_hat = u_star + 0.15 * rng.standard_normal(u_star.shape)
    res = correct_semilinear_parabolic(problem, u_hat, DefectConfig(max_iter=8))
    comp = evaluate_defect_correction(res, u_star, case_name="neumann_allen_cahn")

    assert res.converged
    assert comp.win is True
    assert comp.rel_l2_after < 2e-3
    assert comp.bc_residual_after < comp.bc_residual_before


# ---------------------------------------------------------------------------
# Solver formulations, matrix-free JVP, multigrid preconditioning, custom R(u)
# ---------------------------------------------------------------------------


def test_sparse_matrix_free_qp_and_multigrid_parity() -> None:
    solver = ReactionDiffusion1D("allen_cahn", diffusion=1e-2, n=32, length=2.0, dt=0.05)
    u0 = solver.step(solver.initial_state(seed=3, amplitude=0.3, modes=4), 20)
    ref = solver.trajectory(u0, n_frames=10, every=1)
    t = np.arange(len(ref)) * solver.dt

    prob = SemilinearParabolicProblem(
        x=solver.x,
        t=t,
        u0=u0,
        diffusion=1e-2,
        reaction="allen_cahn",
        boundary=BoundarySpec("periodic"),
        spatial_scheme="fd2",
        theta=0.5,
    )
    rng = np.random.default_rng(4)
    u_hat = ref + 0.1 * rng.standard_normal(ref.shape)

    res_sparse = correct_semilinear_parabolic(
        prob, u_hat, DefectConfig(formulation="newton", linear_solver="sparse")
    )
    res_mf = correct_semilinear_parabolic(
        prob,
        u_hat,
        DefectConfig(formulation="newton", linear_solver="matrix_free", preconditioner="jacobi"),
    )
    res_mg = correct_semilinear_parabolic(
        prob,
        u_hat,
        DefectConfig(formulation="newton", linear_solver="matrix_free", preconditioner="multigrid"),
    )
    res_qp_sparse = correct_semilinear_parabolic(
        prob,
        u_hat,
        DefectConfig(formulation="constrained_qp", linear_solver="sparse", regularization=1e-12),
    )
    res_qp_mg = correct_semilinear_parabolic(
        prob,
        u_hat,
        DefectConfig(
            formulation="constrained_qp",
            linear_solver="matrix_free",
            preconditioner="multigrid",
            regularization=1e-10,
        ),
    )

    for res in (res_sparse, res_mf, res_mg, res_qp_sparse, res_qp_mg):
        assert res.converged
        assert res.final_defect.total_residual < 1e-7

    np.testing.assert_allclose(res_sparse.u_corrected, res_mf.u_corrected, atol=1e-6)
    np.testing.assert_allclose(res_sparse.u_corrected, res_mg.u_corrected, atol=1e-6)
    np.testing.assert_allclose(res_sparse.u_corrected, res_qp_sparse.u_corrected, atol=1e-6)
    np.testing.assert_allclose(res_sparse.u_corrected, res_qp_mg.u_corrected, atol=1e-5)
    assert res_mg.preconditioner_used == "multigrid"
    assert res_qp_mg.formulation_used == "constrained_qp"


def test_custom_reaction_auto_derivative_matches_exact() -> None:
    nx, nt = 32, 11
    x = 2.0 * np.pi * np.arange(nx) / nx
    t = np.linspace(0.0, 0.25, nt)
    u0 = 0.4 * np.sin(x)
    rng = np.random.default_rng(5)
    u_hat = np.repeat(u0[None, :], nt, axis=0) + 0.08 * rng.standard_normal((nt, nx))

    prob_exact = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=u0,
        diffusion=0.05,
        reaction=lambda u: 0.5 * u * (1.0 - u**2),
        reaction_prime=lambda u: 0.5 * (1.0 - 3.0 * u**2),
    )
    prob_fd = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=u0,
        diffusion=0.05,
        reaction=lambda u: 0.5 * u * (1.0 - u**2),
    )

    res_exact = correct_semilinear_parabolic(prob_exact, u_hat)
    res_fd = correct_semilinear_parabolic(prob_fd, u_hat)
    assert res_exact.converged and res_fd.converged
    np.testing.assert_allclose(res_exact.u_corrected, res_fd.u_corrected, atol=1e-6)


# ---------------------------------------------------------------------------
# Admissibility bounds, fallback, stall detection, and honest verdict rule
# ---------------------------------------------------------------------------


def test_admissibility_bounds_enforced_on_fisher_kpp() -> None:
    solver = ReactionDiffusion1D("fisher", diffusion=1e-2, n=48, length=2.0, dt=0.05)
    u0 = solver.initial_state(seed=7, amplitude=0.25, modes=4)
    ref = solver.trajectory(u0, n_frames=12, every=1)
    t = np.arange(len(ref)) * solver.dt

    prob = SemilinearParabolicProblem(
        x=solver.x,
        t=t,
        u0=u0,
        diffusion=1e-2,
        reaction="fisher",
        spatial_scheme="spectral",
        bounds=(0.0, 1.0),
    )
    # Surrogate prediction that violates physical [0, 1] concentration bounds
    rng = np.random.default_rng(8)
    u_hat = ref + 0.25 * rng.standard_normal(ref.shape)
    u_hat[2, 0] = -0.35
    u_hat[4, 5] = 1.45

    assert compute_defect(prob, u_hat).bound_violation > 0.3
    res = correct_semilinear_parabolic(prob, u_hat)
    comp = evaluate_defect_correction(res, ref)

    assert res.final_defect.bound_violation == 0.0
    assert np.min(res.u_corrected) >= 0.0
    assert np.max(res.u_corrected) <= 1.0
    assert comp.win is True
    assert comp.rel_l2_after < comp.rel_l2_before * 0.05


def test_lower_residual_higher_error_never_counts_as_win() -> None:
    """Honest rule from #3662: lower PDE residual is NOT a win if reference error increases."""
    solver = ReactionDiffusion1D("allen_cahn", diffusion=1e-2, n=48, length=2.0, dt=0.05)
    u0 = solver.step(solver.initial_state(seed=11, amplitude=0.35, modes=5), 30)
    ref = solver.trajectory(u0, n_frames=16, every=1)
    t = np.arange(len(ref)) * solver.dt

    # Accurate frozen surrogate (~0.5% error against true reference)
    rng = np.random.default_rng(12)
    u_accurate = ref + 0.003 * rng.standard_normal(ref.shape)

    # Misspecified PDE operator (wrong diffusion D_corr = 6 * D)
    wrong_prob = SemilinearParabolicProblem(
        x=solver.x,
        t=t,
        u0=u0,
        diffusion=6e-2,
        reaction="allen_cahn",
        spatial_scheme="spectral",
    )
    res = correct_semilinear_parabolic(wrong_prob, u_accurate)
    comp = evaluate_defect_correction(res, ref, case_name="misspecified_diffusion")

    assert comp.residual_improved is True
    assert comp.error_improved is False
    assert comp.rel_l2_after > comp.rel_l2_before
    assert comp.win is False
    assert comp.status == "residual_only_error_degraded"
    assert "NOT counted as a win" in comp.note


def test_singular_linear_step_triggers_safe_fallback() -> None:
    """Singular slab (1/dt - theta*R'(0) = 0 on constant mode) safely falls back to u_init."""
    nx = 16
    x = 2.0 * np.arange(nx) / nx
    t = np.array([0.0, 1.0], dtype=float)
    u0 = 0.25 * np.sin(np.pi * x) + 0.3
    u_init = np.stack([u0, np.zeros(nx)], axis=0)
    u_ref = np.stack([u0, u0], axis=0)

    prob = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=u0,
        diffusion=1e-2,
        reaction="allen_cahn",
        boundary=BoundarySpec("periodic"),
        spatial_scheme="fd2",
        theta=1.0,  # at u=0: 1/dt - theta*R'(0) = 1 - 1 = 0 => singular constant mode!
    )
    res = correct_semilinear_parabolic(
        prob,
        u_init,
        DefectConfig(formulation="newton", linear_solver="sparse", regularization=0.0),
    )
    comp = evaluate_defect_correction(res, u_ref, case_name="singular_fallback")

    assert res.final_defect.total_residual <= res.initial_defect.total_residual
    assert res.stalled or res.fallback_triggered
    if res.iterations == 0:
        np.testing.assert_array_equal(res.u_corrected, u_init)
        assert comp.status == "fallback"
        assert comp.win is False


def test_already_converged_surrogate_is_unchanged() -> None:
    nx, nt = 24, 6
    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, 0.2, nt)
    u_zero = np.zeros((nt, nx), dtype=float)
    prob = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=np.zeros(nx),
        diffusion=0.1,
        reaction="none",
        boundary=BoundarySpec("dirichlet", 0.0, 0.0),
    )
    res = correct_semilinear_parabolic(prob, u_zero)
    comp = evaluate_defect_correction(res, u_zero)
    assert res.iterations == 0
    assert res.converged is True
    assert comp.status == "unchanged"
    assert comp.win is False


def test_input_validation_errors() -> None:
    x = np.linspace(0.0, 1.0, 10)
    t = np.linspace(0.0, 0.5, 5)
    u0 = np.zeros(10)

    with pytest.raises(ValueError, match="periodic"):
        SemilinearParabolicProblem(
            x=x, t=t, u0=u0, boundary=BoundarySpec("dirichlet"), spatial_scheme="spectral"
        )
    with pytest.raises(ValueError, match="uniform"):
        SemilinearParabolicProblem(x=np.array([0.0, 0.1, 0.4, 1.0]), t=t, u0=np.zeros(4))
    with pytest.raises(ValueError, match="non-finite"):
        prob = SemilinearParabolicProblem(x=x, t=t, u0=u0)
        u_bad = np.zeros((5, 10))
        u_bad[1, 2] = np.nan
        correct_semilinear_parabolic(prob, u_bad)


# ---------------------------------------------------------------------------
# Frozen PyTorch surrogate integration (weights strictly frozen)
# ---------------------------------------------------------------------------


def test_frozen_torch_pinn_corrector_preserves_weights_and_improves_prediction() -> None:
    torch = pytest.importorskip("torch")

    solver = ReactionDiffusion1D("allen_cahn", diffusion=1e-2, n=32, length=2.0, dt=0.05)
    u0 = solver.step(solver.initial_state(seed=21, amplitude=0.35, modes=4), 25)
    ref = solver.trajectory(u0, n_frames=10, every=1)
    t = np.arange(len(ref)) * solver.dt

    prob = SemilinearParabolicProblem(
        x=solver.x,
        t=t,
        u0=u0,
        diffusion=1e-2,
        reaction="allen_cahn",
        spatial_scheme="spectral",
        bounds=(-1.05, 1.05),
    )

    # Tiny frozen Torch MLP predicting approximate solution from (x, t)
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(2, 24),
        torch.nn.Tanh(),
        torch.nn.Linear(24, 1),
    )
    net.eval()
    digest_before = hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()

    corrector = FrozenSurrogateCorrector(net, mode="coords", name="frozen_mlp")
    comp, res = corrector.evaluate(prob, ref, case_name="frozen_mlp_ac")

    digest_after = hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()

    assert digest_before == digest_after
    assert not net.training
    assert comp.win is True
    assert comp.status == "improved"
    assert comp.rel_l2_after < 2e-3
    assert comp.rel_l2_after < comp.rel_l2_before * 0.01
    assert comp.surrogate_time_s >= 0.0
    assert comp.correction_time_s > 0.0
    # Ensure both result and comparison serialize cleanly to JSON
    json.dumps(res.to_dict())
    json.dumps(comp.to_dict())


def test_frozen_stepper_corrector_and_constrained_qp_fallback_recovery() -> None:
    """Autoregressive stepper mode improves accuracy; constrained_qp handles stiff slab."""
    solver = ReactionDiffusion1D("allen_cahn", diffusion=1e-2, n=32, length=2.0, dt=0.05)
    u0 = solver.step(solver.initial_state(seed=31, amplitude=0.3, modes=4), 20)
    ref = solver.trajectory(u0, n_frames=10, every=1)
    t = np.arange(len(ref)) * solver.dt

    prob = SemilinearParabolicProblem(
        x=solver.x,
        t=t,
        u0=u0,
        diffusion=1e-2,
        reaction="allen_cahn",
        spatial_scheme="spectral",
    )

    # Biased frozen autoregressive stepper (explicit Euler with wrong diffusion)
    def biased_stepper(u: np.ndarray) -> np.ndarray:
        return u + 0.05 * (u - u**3)

    corrector = FrozenSurrogateCorrector(biased_stepper, mode="stepper", name="biased_euler")
    comp, _ = corrector.evaluate(prob, ref, case_name="stepper_ac")
    assert comp.win is True
    assert comp.rel_l2_after < comp.rel_l2_before * 0.05

    # On the singular dt=1.0 Backward-Euler slab, constrained_qp with regularization stays SPD
    t_sing = np.array([0.0, 1.0], dtype=float)
    u_sing = np.stack([u0, np.zeros_like(u0)], axis=0)
    sing_prob = SemilinearParabolicProblem(
        x=solver.x,
        t=t_sing,
        u0=u0,
        diffusion=1e-2,
        reaction="allen_cahn",
        spatial_scheme="fd2",
        theta=1.0,
    )
    res_qp = correct_semilinear_parabolic(
        sing_prob,
        u_sing,
        DefectConfig(
            formulation="constrained_qp",
            linear_solver="matrix_free",
            regularization=1e-2,
            max_iter=6,
        ),
    )
    assert res_qp.final_defect.total_residual < res_qp.initial_defect.total_residual
    assert res_qp.iterations >= 1


# ---------------------------------------------------------------------------
# PR #3747 review regressions: Dirichlet adjoint, admissibility, SciPy floor,
# and PyTorch float64 dtype/device handling
# ---------------------------------------------------------------------------


def test_matrix_free_dirichlet_adjoint_dot_product() -> None:
    """Verify exact adjointness <A v, w> == <v, A^T w> with nonzero diffusion and Dirichlet BCs."""
    x = np.linspace(0.0, 1.0, 12)
    t = np.linspace(0.0, 0.2, 5)
    prob = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=np.sin(np.pi * x),
        diffusion=0.08,
        reaction="allen_cahn",
        boundary=BoundarySpec("dirichlet", left=0.0, right=0.0),
        spatial_scheme="fd2",
        theta=0.5,
    )
    rng = np.random.default_rng(101)
    diag_shift = 1.0 / 0.05 - 0.5 * (1.0 - 3.0 * rng.uniform(-0.8, 0.8, size=len(x)) ** 2)
    matvec_a, rmatvec_a = _make_slab_matvecs(prob, diag_shift, is_dirichlet=True)

    for _ in range(10):
        v = rng.standard_normal(len(x))
        w = rng.standard_normal(len(x))
        lhs = float(np.dot(matvec_a(v), w))
        rhs = float(np.dot(v, rmatvec_a(w)))
        np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("nx", [4, 16])
def test_dirichlet_wrong_bc_sparse_vs_matrix_free_constrained_qp(nx: int) -> None:
    """With wrong predicted Dirichlet BCs and nonzero diffusion, matrix-free CG matches sparse QP."""
    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, 0.3, 6)
    # Initial condition consistent with Dirichlet endpoints (0.25, -0.15) at t = 0
    u0 = 0.25 * (1.0 - x) - 0.15 * x + np.sin(np.pi * x)
    prob = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=u0,
        diffusion=0.1,
        reaction="none" if nx == 4 else "allen_cahn",
        boundary=BoundarySpec("dirichlet", left=0.25, right=-0.15),
        spatial_scheme="fd2",
        theta=0.5,
    )
    rng = np.random.default_rng(202 + nx)
    u_hat = np.repeat(u0[None, :], len(t), axis=0) + 0.2 * rng.standard_normal(prob.shape)
    # Intentionally corrupt boundary predictions so boundary columns are strongly active
    u_hat[:, 0] = -1.5
    u_hat[:, -1] = 2.0

    cfg_sparse = DefectConfig(
        formulation="constrained_qp",
        linear_solver="sparse",
        regularization=1e-12,
        max_iter=8,
    )
    cfg_mf = DefectConfig(
        formulation="constrained_qp",
        linear_solver="matrix_free",
        preconditioner="jacobi",
        regularization=1e-12,
        max_iter=8,
    )
    res_sparse = correct_semilinear_parabolic(prob, u_hat, cfg_sparse)
    res_mf = correct_semilinear_parabolic(prob, u_hat, cfg_mf)

    assert res_sparse.converged
    assert res_mf.converged
    assert not res_mf.fallback_triggered
    assert res_mf.final_defect.bc_linf < 1e-10
    np.testing.assert_allclose(res_mf.u_corrected, res_sparse.u_corrected, atol=1e-6)


def test_out_of_bounds_near_zero_residual_not_converged_early() -> None:
    """An initially out-of-bounds field with ~0 PDE residual must not be accepted as converged."""
    x = 2.0 * np.arange(8) / 8
    t = np.array([0.0, 2.0], dtype=float)
    u0 = np.zeros(8, dtype=float)
    prob = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=u0,
        diffusion=0.0,
        reaction="allen_cahn",
        boundary=BoundarySpec("periodic"),
        spatial_scheme="fd2",
        theta=1.0,
        bounds=(-0.5, 0.5),
    )
    # Spatially constant [0, sqrt(0.5)] solves (u1 - 0)/2 - (u1 - u1^3) = 0 to machine precision
    # yet violates bounds=(-0.5, 0.5) by ~0.207.
    u_out = np.vstack([np.zeros(8), np.full(8, np.sqrt(0.5))])
    init_def = compute_defect(prob, u_out)
    assert init_def.total_residual < 1e-14
    assert init_def.bound_violation > 0.2

    # Early-return path with max_iter=0 must NOT claim convergence
    res_zero = correct_semilinear_parabolic(prob, u_out, DefectConfig(max_iter=0))
    assert not res_zero.converged
    assert res_zero.final_defect.bound_violation > 0.2

    # With iterations allowed, projecting to 0.5 lands where the unconstrained Newton step points
    # outward toward sqrt(0.5), so projected backtracking must reject and keep converged=False
    # while enforcing bound_violation == 0.0 (never falsely reporting convergence).
    res_corr = correct_semilinear_parabolic(prob, u_out, DefectConfig(max_iter=8))
    assert not res_corr.converged
    assert res_corr.stalled
    assert res_corr.final_defect.bound_violation == 0.0
    assert res_corr.final_defect.total_residual > 1e-2


def test_scipy_110_krylov_tol_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Krylov solver calls dispatch ``tol`` on SciPy 1.10-1.11 and ``rtol`` on >=1.12."""
    from scipy.sparse import linalg as spla

    import pinneapple_analysis.surrogate.defect_correction as dc

    def _legacy_sig(A, b, M=None, tol=1e-5, atol=None, maxiter=None, callback=None):
        return None, 0

    def _modern_sig(A, b, M=None, rtol=1e-5, atol=None, maxiter=None, callback=None):
        return None, 0

    assert _krylov_tol_kwargs(_legacy_sig, 1e-9) == {"tol": 1e-9}
    assert _krylov_tol_kwargs(_modern_sig, 1e-9) == {"rtol": 1e-9}

    # Exercise both GMRES and CG through legacy tol-only wrappers
    real_gmres = spla.gmres
    real_cg = spla.cg
    seen_kw: list[tuple[str, float]] = []

    def legacy_gmres(A, b, M=None, tol=1e-5, atol=0.0, maxiter=None, callback=None, callback_type=None):
        seen_kw.append(("gmres", tol))
        return real_gmres(
            A, b, M=M, atol=atol, maxiter=maxiter, callback=callback, callback_type=callback_type,
            **_krylov_tol_kwargs(real_gmres, tol),
        )

    def legacy_cg(A, b, M=None, tol=1e-5, atol=0.0, maxiter=None, callback=None):
        seen_kw.append(("cg", tol))
        return real_cg(
            A, b, M=M, atol=atol, maxiter=maxiter, callback=callback,
            **_krylov_tol_kwargs(real_cg, tol),
        )

    monkeypatch.setattr(dc, "gmres", legacy_gmres)
    monkeypatch.setattr(dc, "cg", legacy_cg)

    x = 2.0 * np.pi * np.arange(16) / 16
    t = np.linspace(0.0, 0.2, 5)
    u0 = 0.2 * np.sin(x)
    prob = SemilinearParabolicProblem(
        x=x, t=t, u0=u0, diffusion=0.05, reaction="allen_cahn", spatial_scheme="spectral"
    )
    u_hat = np.repeat(u0[None, :], len(t), axis=0)

    res_g = correct_semilinear_parabolic(
        prob, u_hat, DefectConfig(formulation="newton", linear_solver="matrix_free", krylov_tol=1e-9)
    )
    res_c = correct_semilinear_parabolic(
        prob, u_hat, DefectConfig(formulation="constrained_qp", linear_solver="matrix_free", krylov_tol=1e-9)
    )
    assert res_g.converged and res_c.converged
    assert ("gmres", 1e-9) in seen_kw
    assert ("cg", 1e-9) in seen_kw


def test_frozen_torch_float64_model_dtype_preserved() -> None:
    """FrozenSurrogateCorrector must inherit float64 dtype from a CPU double-precision Module."""
    torch = pytest.importorskip("torch")

    x = 2.0 * np.arange(16) / 16
    t = np.linspace(0.0, 0.2, 5)
    u0 = 0.2 * np.sin(np.pi * x)
    prob = SemilinearParabolicProblem(
        x=x, t=t, u0=u0, diffusion=1e-2, reaction="allen_cahn", spatial_scheme="spectral"
    )

    torch.manual_seed(0)
    net_f64 = torch.nn.Sequential(
        torch.nn.Linear(2, 12),
        torch.nn.Tanh(),
        torch.nn.Linear(12, 1),
    ).double()
    net_f64.eval()

    corrector = FrozenSurrogateCorrector(net_f64, mode="coords", name="frozen_mlp_f64")
    res, surr_s = corrector.predict(prob)
    assert surr_s >= 0.0
    assert res.converged
    assert res.final_defect.total_residual < 1e-7
    assert next(net_f64.parameters()).dtype == torch.float64


def test_zero_initial_pde_residual_degradation_not_counted_as_win() -> None:
    """IC-only merit reduction that increases PDE RMS from 0 must not count as win=True."""
    nx = 8
    x = 2.0 * np.arange(nx) / nx
    t = np.array([0.0, 0.1], dtype=float)
    u0_val = 0.9
    u0 = np.full(nx, u0_val, dtype=float)

    prob = SemilinearParabolicProblem(
        x=x,
        t=t,
        u0=u0,
        diffusion=0.0,
        reaction="allen_cahn",
        boundary=BoundarySpec("periodic"),
        spatial_scheme="fd2",
        theta=0.5,
    )
    # Exact analytical ODE solution of u_t = u - u^3 with u(0) = u0_val
    u_exact_t = u0_val * np.exp(t) / np.sqrt(1.0 - u0_val**2 + (u0_val**2) * np.exp(2.0 * t))
    u_ref = np.repeat(u_exact_t[:, None], nx, axis=1)

    # Constant u=1 satisfies PDE exactly (pde_rms = 0) but violates IC (ic_rms = 0.1)
    u_ones = np.ones((2, nx), dtype=float)
    res = correct_semilinear_parabolic(prob, u_ones, DefectConfig(max_iter=1))
    comp = evaluate_defect_correction(res, u_ref, case_name="zero_initial_pde_regression")

    assert comp.pde_residual_before < 1e-14
    assert comp.pde_residual_after > 1e-2
    assert comp.total_residual_improved is True
    assert comp.error_improved is True
    assert comp.pde_residual_improved is False
    assert comp.residual_improved is False
    assert comp.win is False
    assert comp.status == "pde_residual_degraded"


@pytest.mark.parametrize("model_kind", ["vanilla_pinn", "modified_mlp"])
@pytest.mark.parametrize("use_float64", [False, True])
@pytest.mark.parametrize("initial_training", [False, True])
def test_native_pinneapple_models_unwrapped_and_state_preserved(
    model_kind: str,
    use_float64: bool,
    initial_training: bool,
) -> None:
    """Native PINNOutput/ModelOutput models work in mode='coords' while preserving dtype/device/state."""
    torch = pytest.importorskip("torch")
    from pinneapple_neural.architectures.modified_mlp import ModifiedMLP
    from pinneapple_neural.architectures.pinns.vanilla import VanillaPINN

    x = 2.0 * np.arange(16) / 16
    t = np.linspace(0.0, 0.2, 5)
    u0 = 0.2 * np.sin(np.pi * x)
    prob = SemilinearParabolicProblem(
        x=x, t=t, u0=u0, diffusion=1e-2, reaction="allen_cahn", spatial_scheme="spectral"
    )

    torch.manual_seed(0)
    if model_kind == "vanilla_pinn":
        model: torch.nn.Module = VanillaPINN(2, 1, hidden=[16, 16])
    else:
        model = ModifiedMLP(2, 1, hidden_dim=16, n_layers=2)
    if use_float64:
        model = model.double()
    model.train(initial_training)

    expected_dtype = torch.float64 if use_float64 else torch.float32
    expected_device = next(model.parameters()).device
    digest_before = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()

    corrector = FrozenSurrogateCorrector(model, mode="coords", name=model_kind)
    res, surr_s = corrector.predict(prob)

    digest_after = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()

    assert surr_s >= 0.0
    assert res.converged
    assert res.final_defect.total_residual < 1e-7
    assert digest_before == digest_after
    assert model.training is initial_training
    assert next(model.parameters()).dtype == expected_dtype
    assert next(model.parameters()).device == expected_device
