"""Unit and integration tests for Pass-2 multi-family PDE defect correction (#3662)."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from pinneapple_analysis.surrogate.defect_correction import (
    BoundarySpec,
    DefectConfig,
    _krylov_tol_kwargs,
    evaluate_defect_correction,
)
from pinneapple_analysis.surrogate.defect_families import (
    Burgers1DProblem,
    CoupledReactionDiffusion1DProblem,
    Elliptic2DProblem,
    FrozenMultiFamilyCorrector,
    run_defect_correction,
)

# ---------------------------------------------------------------------------
# Family 1: 2-D Variable-Coefficient Elliptic PDE
# ---------------------------------------------------------------------------


def test_elliptic_2d_variable_coeff_dirichlet_manufactured() -> None:
    nx, ny = 25, 25
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")

    a = 1.0 + 0.4 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    ax = 0.4 * np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y)
    ay = 0.4 * np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y)

    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y) + 0.2 * np.cos(np.pi * X) * np.cos(np.pi * Y)
    ux = np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y) - 0.2 * np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y)
    uy = np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y) - 0.2 * np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y)
    lap_u = -2.0 * (np.pi**2) * u_star
    forcing = -(ax * ux + ay * uy + a * lap_u) + u_star**3

    prob = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=forcing,
        diffusivity=a,
        reaction=lambda u: u**3,
        reaction_prime=lambda u: 3.0 * u**2,
        boundary_kind="dirichlet",
        boundary_values=u_star,
    )

    rng = np.random.default_rng(1)
    u_hat = u_star + 0.15 * rng.standard_normal(u_star.shape)
    # Deliberately corrupt Dirichlet boundaries
    u_hat[0, :] = -1.0
    u_hat[-1, :] = 1.5

    res_sparse = run_defect_correction(prob, u_hat, DefectConfig(max_iter=8))
    res_qp_sparse = run_defect_correction(
        prob,
        u_hat,
        DefectConfig(
            formulation="constrained_qp",
            linear_solver="sparse",
            regularization=1e-12,
            max_iter=8,
        ),
    )
    res_mf_gmres = run_defect_correction(
        prob,
        u_hat,
        DefectConfig(
            formulation="newton",
            linear_solver="matrix_free",
            preconditioner="jacobi",
            krylov_maxiter=400,
            max_iter=8,
        ),
    )

    comp = evaluate_defect_correction(res_sparse, u_star, case_name="elliptic_2d")
    assert res_sparse.converged
    assert res_qp_sparse.converged
    assert res_mf_gmres.converged
    assert comp.win is True
    assert comp.bc_residual_after < 1e-12
    assert comp.rel_l2_after < 5e-3
    np.testing.assert_allclose(res_qp_sparse.u_corrected, res_sparse.u_corrected, atol=1e-6)
    np.testing.assert_allclose(res_mf_gmres.u_corrected, res_sparse.u_corrected, atol=1e-5)

    # Also verify matrix-free CG constrained_qp parity on a compact 11x11 2-D Dirichlet grid
    x_s = np.linspace(0.0, 1.0, 11)
    y_s = np.linspace(0.0, 1.0, 11)
    Xs, Ys = np.meshgrid(x_s, y_s, indexing="xy")
    u_s = np.sin(np.pi * Xs) * np.sin(np.pi * Ys)
    prob_s = Elliptic2DProblem(
        x=x_s, y=y_s, forcing=2.0 * (np.pi**2) * u_s + u_s**3, reaction=lambda u: u**3,
        boundary_kind="dirichlet", boundary_values=u_s,
    )
    u_hat_s = u_s + 0.1 * rng.standard_normal(u_s.shape)
    u_hat_s[0, :] = -0.5
    r_s = run_defect_correction(prob_s, u_hat_s, DefectConfig(formulation="constrained_qp", linear_solver="sparse", regularization=1e-12))
    r_m = run_defect_correction(prob_s, u_hat_s, DefectConfig(formulation="constrained_qp", linear_solver="matrix_free", preconditioner="jacobi", regularization=1e-12, krylov_maxiter=600))
    assert r_s.converged and r_m.converged
    np.testing.assert_allclose(r_m.u_corrected, r_s.u_corrected, atol=1e-5)


def test_elliptic_2d_jacobian_adjoint_dot_product() -> None:
    x = np.linspace(0.0, 1.0, 8)
    y = np.linspace(0.0, 1.0, 7)
    X, Y = np.meshgrid(x, y, indexing="xy")
    prob = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=np.zeros_like(X),
        diffusivity=1.0 + 0.3 * X,
        reaction=lambda u: u**3,
        boundary_kind="dirichlet",
    )
    rng = np.random.default_rng(2)
    u = rng.standard_normal(prob.shape)
    jac = prob.build_jacobian(u, enforce_bc=True)
    for _ in range(5):
        v = rng.standard_normal(u.size)
        w = rng.standard_normal(u.size)
        np.testing.assert_allclose(float(np.dot(jac @ v, w)), float(np.dot(v, jac.T @ w)), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Family 2: 1-D Viscous Burgers Equation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bc_kind", ["periodic", "dirichlet"])
def test_burgers_1d_manufactured_convergence(bc_kind: str) -> None:
    nx, nt = 40, 21
    length = 2.0 * np.pi
    x = length * np.arange(nx) / nx if bc_kind == "periodic" else np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, 0.3, nt)
    nu = 0.05
    X, T = np.meshgrid(x, t, indexing="xy")
    k = 1.0 if bc_kind == "periodic" else np.pi

    u_star = 0.5 * np.exp(-0.4 * T) * np.sin(k * X)
    u_t = -0.4 * u_star
    u_x = 0.5 * k * np.exp(-0.4 * T) * np.cos(k * X)
    u_xx = -(k**2) * u_star
    forcing = u_t + u_star * u_x - nu * u_xx

    bc = (
        BoundarySpec("periodic")
        if bc_kind == "periodic"
        else BoundarySpec("dirichlet", left=u_star[:, 0], right=u_star[:, -1])
    )
    prob = Burgers1DProblem(x=x, t=t, u0=u_star[0], viscosity=nu, forcing=forcing, boundary=bc)

    rng = np.random.default_rng(3)
    u_hat = u_star + 0.12 * rng.standard_normal(u_star.shape)
    res = run_defect_correction(prob, u_hat, DefectConfig(max_iter=8))
    comp = evaluate_defect_correction(res, u_star, case_name=f"burgers_{bc_kind}")

    assert res.converged
    assert comp.win is True
    assert comp.rel_l2_after < 5e-3
    assert comp.rel_l2_after < comp.rel_l2_before * 0.05


# ---------------------------------------------------------------------------
# Family 3: Coupled 2-Species 1-D Reaction-Diffusion Systems
# ---------------------------------------------------------------------------


def test_coupled_fitzhugh_nagumo_manufactured() -> None:
    nx, nt = 32, 16
    length = 2.0 * np.pi
    x = length * np.arange(nx) / nx
    t = np.linspace(0.0, 0.4, nt)
    X, T = np.meshgrid(x, t, indexing="xy")

    du, dv = 0.05, 0.02
    u_star = 0.5 * np.exp(-0.3 * T) * np.sin(X)
    v_star = 0.3 * np.exp(-0.2 * T) * np.cos(X)
    f_u = (-0.3 * u_star) - du * (-u_star) - (u_star - u_star**3 - v_star)
    f_v = (-0.2 * v_star) - dv * (-v_star) - 0.08 * (u_star + 0.7 - 0.8 * v_star)

    uv_star = np.stack([u_star, v_star], axis=1)
    forcing = np.stack([f_u, f_v], axis=1)

    prob = CoupledReactionDiffusion1DProblem(
        x=x,
        t=t,
        u0=uv_star[0],
        diffusion=(du, dv),
        reaction="fitzhugh_nagumo",
        forcing=forcing,
        boundary_kind="periodic",
    )

    rng = np.random.default_rng(4)
    uv_hat = uv_star + 0.15 * rng.standard_normal(uv_star.shape)
    res_newton = run_defect_correction(prob, uv_hat, DefectConfig(max_iter=8))
    res_qp = run_defect_correction(
        prob,
        uv_hat,
        DefectConfig(formulation="constrained_qp", linear_solver="matrix_free", regularization=1e-12),
    )

    comp = evaluate_defect_correction(res_newton, uv_star, case_name="fhn_coupled")
    assert res_newton.converged
    assert res_qp.converged
    assert comp.win is True
    assert comp.rel_l2_after < 5e-3
    np.testing.assert_allclose(res_qp.u_corrected, res_newton.u_corrected, atol=1e-5)


def test_coupled_gray_scott_admissibility_and_neumann() -> None:
    nx, nt = 24, 11
    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, 0.25, nt)
    u0 = np.stack([0.8 - 0.1 * np.cos(np.pi * x), 0.15 + 0.05 * np.cos(np.pi * x)], axis=0)

    prob = CoupledReactionDiffusion1DProblem(
        x=x,
        t=t,
        u0=u0,
        diffusion=(2e-2, 1e-2),
        reaction="gray_scott",
        boundary_kind="neumann",
        bounds=(0.0, 1.0),
    )

    rng = np.random.default_rng(5)
    uv_hat = np.repeat(u0[None, :, :], nt, axis=0) + 0.25 * rng.standard_normal(prob.shape)
    uv_hat[2, 0, 3] = 1.4
    uv_hat[4, 1, 5] = -0.3

    assert prob.compute_defect(uv_hat).bound_violation > 0.3
    res = run_defect_correction(prob, uv_hat, DefectConfig(max_iter=8))
    assert res.converged
    assert res.final_defect.bound_violation == 0.0
    assert np.min(res.u_corrected) >= 0.0
    assert np.max(res.u_corrected) <= 1.0


# ---------------------------------------------------------------------------
# Matching PR #3747 error-check regressions across Pass-2 PDE families
# ---------------------------------------------------------------------------


def test_burgers_dirichlet_wrong_bc_sparse_vs_matrix_free_constrained_qp() -> None:
    """With corrupted Dirichlet BCs on viscous Burgers, matrix-free CG matches sparse QP."""
    nx, nt = 12, 5
    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, 0.2, nt)
    u0 = 0.2 * (1.0 - x) - 0.1 * x + 0.3 * np.sin(np.pi * x)
    prob = Burgers1DProblem(
        x=x,
        t=t,
        u0=u0,
        viscosity=0.08,
        boundary=BoundarySpec("dirichlet", left=0.2, right=-0.1),
    )
    rng = np.random.default_rng(77)
    u_hat = np.repeat(u0[None, :], nt, axis=0) + 0.1 * rng.standard_normal((nt, nx))
    u_hat[:, 0] = -1.2
    u_hat[:, -1] = 1.4

    res_s = run_defect_correction(
        prob, u_hat, DefectConfig(formulation="constrained_qp", linear_solver="sparse", regularization=1e-12)
    )
    res_m = run_defect_correction(
        prob,
        u_hat,
        DefectConfig(
            formulation="constrained_qp",
            linear_solver="matrix_free",
            preconditioner="jacobi",
            regularization=1e-12,
            krylov_maxiter=400,
        ),
    )
    assert res_s.converged and res_m.converged
    assert res_m.final_defect.bc_linf < 1e-10
    np.testing.assert_allclose(res_m.u_corrected, res_s.u_corrected, atol=1e-5)


def test_pass2_out_of_bounds_near_zero_residual_not_converged() -> None:
    """run_defect_correction must not mark an out-of-bounds field with ~0 PDE residual as converged."""
    # 2-D elliptic constant u=0.8 satisfies -div(grad u) + 0 = 0 with Dirichlet u=0.8,
    # residual == 0.0, yet violates bounds=(-0.5, 0.5) by 0.3.
    x = np.linspace(0.0, 1.0, 6)
    y = np.linspace(0.0, 1.0, 6)
    prob = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=np.zeros((6, 6)),
        diffusivity=1.0,
        boundary_kind="dirichlet",
        boundary_values=0.8,
        bounds=(-0.5, 0.5),
    )
    u_out = np.full((6, 6), 0.8, dtype=float)
    init_def = prob.compute_defect(u_out)
    assert init_def.total_residual < 1e-14
    assert init_def.bound_violation > 0.25

    res_zero = run_defect_correction(prob, u_out, DefectConfig(max_iter=0))
    assert not res_zero.converged
    assert res_zero.final_defect.bound_violation > 0.25

    res_corr = run_defect_correction(prob, u_out, DefectConfig(max_iter=6))
    assert not res_corr.converged
    assert res_corr.final_defect.bound_violation == 0.0


def test_pass2_zero_initial_pde_degradation_not_counted_as_win() -> None:
    """Coupled FHN with zero initial PDE residual and IC-only error must not count as win=True."""
    nx = 8
    x = 2.0 * np.arange(nx) / nx
    t = np.array([0.0, 0.1], dtype=float)
    # Fixed point of FitzHugh-Nagumo: u - u^3 - v = 0, u + 0.7 - 0.8 v = 0
    # Compute exact steady state (u*, v*) by Newton on u - u^3 - (u + 0.7)/0.8 = 0
    u_eq = -1.2
    for _ in range(15):
        f = u_eq - u_eq**3 - (u_eq + 0.7) / 0.8
        fp = 1.0 - 3.0 * u_eq**2 - 1.0 / 0.8
        u_eq -= f / fp
    v_eq = (u_eq + 0.7) / 0.8

    # Initial condition slightly perturbed from equilibrium; surrogate predicts exact equilibrium
    u0 = np.stack([np.full(nx, u_eq + 0.15), np.full(nx, v_eq)], axis=0)
    prob = CoupledReactionDiffusion1DProblem(
        x=x,
        t=t,
        u0=u0,
        diffusion=(0.0, 0.0),
        reaction="fitzhugh_nagumo",
        boundary_kind="periodic",
        theta=0.5,
    )
    # Reference by fine coupled integration
    t_fine = np.linspace(0.0, 0.1, 41)
    prob_fine = CoupledReactionDiffusion1DProblem(
        x=x, t=t_fine, u0=u0, diffusion=(0.0, 0.0), reaction="fitzhugh_nagumo", theta=0.5
    )
    ref_fine = run_defect_correction(
        prob_fine, np.repeat(u0[None, :, :], len(t_fine), axis=0), DefectConfig(max_iter=10, abs_tol=1e-12)
    ).u_corrected
    u_ref = ref_fine[[0, -1]]

    # Surrogate predicts exact equilibrium everywhere: pde_rms == 0, ic_rms > 0
    uv_eq = np.stack([np.full(nx, u_eq), np.full(nx, v_eq)], axis=0)
    u_surr = np.repeat(uv_eq[None, :, :], 2, axis=0)

    res = run_defect_correction(prob, u_surr, DefectConfig(max_iter=1))
    comp = evaluate_defect_correction(res, u_ref, case_name="fhn_zero_initial_pde")

    assert comp.pde_residual_before < 1e-13
    assert comp.pde_residual_after > 1e-4
    assert comp.total_residual_improved is True
    assert comp.error_improved is True
    assert comp.pde_residual_improved is False
    assert comp.residual_improved is False
    assert comp.win is False
    assert comp.status == "pde_residual_degraded"


def test_pass2_scipy_110_krylov_tol_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Pass-2 Krylov calls dispatch ``tol`` on SciPy 1.10-1.11 for GMRES and CG."""
    from scipy.sparse import linalg as spla

    import pinneapple_analysis.surrogate.defect_families as df

    real_gmres, real_cg = spla.gmres, spla.cg
    seen: list[tuple[str, float]] = []

    def legacy_gmres(A, b, M=None, tol=1e-5, atol=0.0, maxiter=None, callback=None, callback_type=None):
        seen.append(("gmres", tol))
        return real_gmres(
            A, b, M=M, atol=atol, maxiter=maxiter, callback=callback, callback_type=callback_type,
            **_krylov_tol_kwargs(real_gmres, tol),
        )

    def legacy_cg(A, b, M=None, tol=1e-5, atol=0.0, maxiter=None, callback=None):
        seen.append(("cg", tol))
        return real_cg(
            A, b, M=M, atol=atol, maxiter=maxiter, callback=callback,
            **_krylov_tol_kwargs(real_cg, tol),
        )

    monkeypatch.setattr(df, "gmres", legacy_gmres)
    monkeypatch.setattr(df, "cg", legacy_cg)

    x = np.linspace(0.0, 1.0, 8)
    y = np.linspace(0.0, 1.0, 8)
    X, Y = np.meshgrid(x, y, indexing="xy")
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y)
    prob = Elliptic2DProblem(
        x=x, y=y, forcing=2.0 * (np.pi**2) * u_star, boundary_kind="dirichlet", boundary_values=u_star
    )
    u_hat = np.zeros_like(u_star)

    r_g = run_defect_correction(
        prob, u_hat, DefectConfig(formulation="newton", linear_solver="matrix_free", krylov_tol=1e-9, krylov_maxiter=300)
    )
    r_c = run_defect_correction(
        prob, u_hat, DefectConfig(formulation="constrained_qp", linear_solver="matrix_free", krylov_tol=1e-9, krylov_maxiter=500)
    )
    assert r_g.converged and r_c.converged
    assert ("gmres", 1e-9) in seen
    assert ("cg", 1e-9) in seen


@pytest.mark.parametrize("use_float64", [False, True])
def test_pass2_native_pinneapple_models_unwrapped_and_preserved(use_float64: bool) -> None:
    """FrozenMultiFamilyCorrector unwraps native VanillaPINN/ModifiedMLP outputs cleanly."""
    torch = pytest.importorskip("torch")
    from pinneapple_neural.architectures.modified_mlp import ModifiedMLP
    from pinneapple_neural.architectures.pinns.vanilla import VanillaPINN

    x = np.linspace(0.0, 1.0, 11)
    y = np.linspace(0.0, 1.0, 11)
    X, Y = np.meshgrid(x, y, indexing="xy")
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y)
    prob_ell = Elliptic2DProblem(
        x=x, y=y, forcing=2.0 * (np.pi**2) * u_star, boundary_kind="dirichlet", boundary_values=u_star
    )

    torch.manual_seed(0)
    vpinn: torch.nn.Module = VanillaPINN(2, 1, hidden=[16, 16])
    if use_float64:
        vpinn = vpinn.double()
    vpinn.train(True)
    d_before = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in vpinn.parameters())).hexdigest()

    comp, res = FrozenMultiFamilyCorrector(vpinn, mode="coords", name="vanilla_pinn").evaluate(
        prob_ell, u_star, case_name="elliptic_vpinn"
    )
    d_after = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in vpinn.parameters())).hexdigest()
    assert res.converged and comp.win is True
    assert d_before == d_after
    assert vpinn.training is True

    # Coupled 2-species problem with native ModifiedMLP(2, 2)
    xc = 2.0 * np.arange(16) / 16
    tc = np.linspace(0.0, 0.2, 5)
    u0 = np.stack([0.3 * np.sin(np.pi * xc), 0.2 * np.cos(np.pi * xc)], axis=0)
    prob_cpl = CoupledReactionDiffusion1DProblem(x=xc, t=tc, u0=u0, reaction="fitzhugh_nagumo")
    mmlp: torch.nn.Module = ModifiedMLP(2, 2, hidden_dim=16, n_layers=2)
    if use_float64:
        mmlp = mmlp.double()
    mmlp.eval()
    res_cpl, _ = FrozenMultiFamilyCorrector(mmlp, mode="coords", name="modified_mlp").predict(prob_cpl)
    assert res_cpl.converged
    assert not mmlp.training


@pytest.mark.parametrize("formulation", ["newton", "constrained_qp"])
def test_elliptic_2d_multigrid_vcycle_parity_and_acceleration(formulation: str) -> None:
    """2-D geometric multigrid V-cycle matches sparse solve and cuts Krylov iterations vs Jacobi."""
    nx, ny = 17, 17
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    a = 1.0 + 0.3 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y)
    ax = 0.3 * np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y)
    ay = 0.3 * np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y)
    forcing = -(ax * np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y) + ay * np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y) + a * (-2.0 * (np.pi**2) * u_star)) + u_star**3

    prob = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=forcing,
        diffusivity=a,
        reaction=lambda u: u**3,
        reaction_prime=lambda u: 3.0 * u**2,
        boundary_kind="dirichlet",
        boundary_values=u_star,
    )
    rng = np.random.default_rng(99)
    u_hat = u_star + 0.15 * rng.standard_normal(u_star.shape)
    u_hat[0, :] = -0.5

    res_sparse = run_defect_correction(
        prob, u_hat, DefectConfig(formulation=formulation, linear_solver="sparse", regularization=1e-12)
    )
    res_mg = run_defect_correction(
        prob,
        u_hat,
        DefectConfig(
            formulation=formulation,
            linear_solver="matrix_free",
            preconditioner="multigrid",
            regularization=1e-12,
            krylov_maxiter=200,
        ),
    )
    res_jac = run_defect_correction(
        prob,
        u_hat,
        DefectConfig(
            formulation=formulation,
            linear_solver="matrix_free",
            preconditioner="jacobi",
            regularization=1e-12,
            krylov_maxiter=1200,
        ),
    )

    assert res_sparse.converged and res_mg.converged and res_jac.converged
    assert res_mg.preconditioner_used == "multigrid"
    np.testing.assert_allclose(res_mg.u_corrected, res_sparse.u_corrected, atol=1e-5)
    mg_lin_iters = sum(rec.linear_iters for rec in res_mg.history)
    jac_lin_iters = sum(rec.linear_iters for rec in res_jac.history)
    assert mg_lin_iters < jac_lin_iters


@pytest.mark.parametrize(
    ("formulation", "linear_solver", "preconditioner"),
    [
        ("newton", "sparse", "none"),
        ("newton", "matrix_free", "multigrid"),
        ("constrained_qp", "sparse", "none"),
    ],
)
def test_elliptic_2d_dirichlet_enforce_bc_false_corrects_interior(
    formulation: str, linear_solver: str, preconditioner: str
) -> None:
    """Dirichlet elliptic solve with enforce_bc=False stays non-singular and fixes interior PDE."""
    nx, ny = 17, 17
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y)
    forcing = 2.0 * (np.pi**2) * u_star + u_star**3

    prob = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=forcing,
        diffusivity=1.0,
        reaction=lambda u: u**3,
        reaction_prime=lambda u: 3.0 * u**2,
        boundary_kind="dirichlet",
        boundary_values=0.0,
    )
    rng = np.random.default_rng(123)
    u_hat = u_star + 0.2 * rng.standard_normal(u_star.shape)
    u_hat[0, :] = 0.25  # non-zero boundary that should remain untouched when enforce_bc=False

    cfg = DefectConfig(
        formulation=formulation,
        linear_solver=linear_solver,
        preconditioner=preconditioner,
        enforce_bc=False,
        max_iter=8,
        regularization=1e-12,
    )
    res = run_defect_correction(prob, u_hat, cfg)
    assert res.converged
    assert not res.fallback_triggered
    assert res.final_defect.pde_rms < 1e-6 * res.initial_defect.pde_rms
    # Surrogate's boundary values remain strictly preserved (zero drift)
    np.testing.assert_array_equal(res.u_corrected[prob._boundary_mask], u_hat[prob._boundary_mask])


@pytest.mark.parametrize("regularization", [0.01, 1.0])
@pytest.mark.parametrize(
    ("linear_solver", "preconditioner"),
    [
        ("sparse", "none"),
        ("matrix_free", "multigrid"),
    ],
)
def test_elliptic_2d_enforce_bc_false_zero_boundary_drift_under_qp_regularization(
    regularization: float, linear_solver: str, preconditioner: str
) -> None:
    """Enforce_bc=False eliminates boundary DOFs so constrained_qp has 0.0 boundary drift even at reg=1.0."""
    nx, ny = 17, 17
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y)
    forcing = 2.0 * (np.pi**2) * u_star

    prob = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=forcing,
        diffusivity=1.0,
        boundary_kind="dirichlet",
        boundary_values=0.0,
    )
    u_hat = np.zeros_like(u_star)
    cfg = DefectConfig(
        formulation="constrained_qp",
        linear_solver=linear_solver,
        preconditioner=preconditioner,
        enforce_bc=False,
        regularization=regularization,
        max_iter=8,
        krylov_maxiter=400,
    )
    res = run_defect_correction(prob, u_hat, cfg)
    assert res.converged
    assert not res.fallback_triggered
    assert res.final_defect.pde_rms < 1e-6
    boundary_drift = float(np.max(np.abs(res.u_corrected[prob._boundary_mask] - u_hat[prob._boundary_mask])))
    assert boundary_drift == 0.0


@pytest.mark.parametrize("formulation", ["newton", "constrained_qp"])
def test_burgers_1d_initial_time_dirichlet_enforced_when_ic_disabled(formulation: str) -> None:
    """Burgers Dirichlet BCs at t[0] are repaired even when enforce_ic=False."""
    x = np.linspace(0.0, 1.0, 9)
    t = np.linspace(0.0, 0.2, 5)
    u0 = np.zeros_like(x)
    prob = Burgers1DProblem(
        x=x,
        t=t,
        u0=u0,
        viscosity=0.05,
        boundary=BoundarySpec("dirichlet", left=0.0, right=0.0),
    )
    u_hat = np.zeros((len(t), len(x)))
    u_hat[0, 0] = 0.25
    u_hat[0, -1] = -0.5

    cfg = DefectConfig(
        formulation=formulation,
        linear_solver="sparse",
        enforce_ic=False,
        enforce_bc=True,
        max_iter=8,
        regularization=1e-12,
    )
    res = run_defect_correction(prob, u_hat, cfg)
    assert res.converged
    assert not res.fallback_triggered
    assert res.final_defect.bc_rms < 1e-10
    assert res.final_defect.pde_rms < 1e-8
    assert abs(res.u_corrected[0, 0]) < 1e-10
    assert abs(res.u_corrected[0, -1]) < 1e-10


def test_frozen_corrector_supports_bfloat16_and_cpu_autocast() -> None:
    """FrozenMultiFamilyCorrector casts BF16 outputs before NumPy while preserving model state."""
    import torch
    import torch.nn as nn

    nx, ny = 9, 9
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y)
    prob = Elliptic2DProblem(x=x, y=y, forcing=2.0 * (np.pi**2) * u_star, boundary_values=0.0)

    # 1. Native bfloat16 module in training mode
    torch.manual_seed(0)
    bf16_net = nn.Linear(2, 1).to(dtype=torch.bfloat16)
    bf16_net.train()
    corr_bf16 = FrozenMultiFamilyCorrector(bf16_net, mode="coords", name="bf16_linear")
    u_raw, _ = corr_bf16.predict_raw(prob)
    assert u_raw.shape == prob.shape and u_raw.dtype == np.float64 and np.all(np.isfinite(u_raw))
    assert bf16_net.training is True
    assert bf16_net.weight.dtype == torch.bfloat16
    assert bf16_net.weight.device.type == "cpu"
    comp_bf16, res_bf16 = corr_bf16.evaluate(prob, u_star, case_name="bf16_elliptic")
    assert res_bf16.converged and comp_bf16.win

    # 2. FP32 module executed under CPU bfloat16 autocast
    torch.manual_seed(1)
    fp32_net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
    fp32_net.train()
    corr_auto = FrozenMultiFamilyCorrector(fp32_net, mode="coords", name="fp32_autocast")
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        u_auto, _ = corr_auto.predict_raw(prob)
    assert u_auto.shape == prob.shape and u_auto.dtype == np.float64 and np.all(np.isfinite(u_auto))
    assert fp32_net.training is True
    assert next(fp32_net.parameters()).dtype == torch.float32
    assert next(fp32_net.parameters()).device.type == "cpu"
