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
