"""Tests for Pass-3 defect-correction integrations, unstructured graph/FEM family,
conservation & memory profiling, TrustReport audit bridge, and PhysicalProblem adapters (#3662).
"""

from __future__ import annotations

import hashlib
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn as nn

import pinneapple as pp
from pinneapple_analysis.surrogate import (
    BoundarySpec,
    Burgers1DProblem,
    DefectConfig,
    Elliptic2DProblem,
    FrozenMultiFamilyCorrector,
    GraphEllipticProblem,
    SemilinearParabolicProblem,
    defect_correction_to_trust_report,
    evaluate_defect_correction,
    measure_conservation_drift,
    problem_from_pde_declaration,
    problem_from_physical_problem,
    run_defect_correction,
    run_defect_correction_profiled,
)
from pinneapple_analysis.surrogate.pde import PDEDeclaration
from pinneapple_analysis.trust.trust_report import APPROVED, CONTRADICTS, NOT_RUN, REJECT, SUPPORTS


def _weights_digest(model: nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class _SimpleMessagePassingGNN(nn.Module):
    """Minimal pure-PyTorch undirected message-passing GNN for unstructured mesh tests."""

    def __init__(self, in_dim: int = 3, hidden: int = 24) -> None:
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden)
        self.msg = nn.Linear(hidden, hidden)
        self.upd = nn.Linear(2 * hidden, hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, node_feats: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.enc(node_feats))
        src = torch.cat([edges[:, 0], edges[:, 1]], dim=0)
        dst = torch.cat([edges[:, 1], edges[:, 0]], dim=0)
        for _ in range(2):
            m = torch.tanh(self.msg(h[src]))
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, m)
            deg = torch.zeros((h.shape[0], 1), dtype=h.dtype, device=h.device)
            deg.index_add_(0, dst, torch.ones((dst.shape[0], 1), dtype=h.dtype, device=h.device))
            agg = agg / torch.clamp(deg, min=1.0)
            h = torch.tanh(self.upd(torch.cat([h, agg], dim=1)))
        return self.head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# 1. GraphEllipticProblem: P1 FEM (structured & Delaunay) + Weighted Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("formulation", ["newton", "constrained_qp"])
@pytest.mark.parametrize("linear_solver", ["sparse", "matrix_free"])
def test_graph_elliptic_structured_p1_fem_matches_exact(
    formulation: str, linear_solver: str
) -> None:
    nx, ny = 13, 13
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    a = 1.0 + 0.25 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y)
    ax = 0.25 * np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y)
    ay = 0.25 * np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y)
    forcing = -(
        ax * np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y)
        + ay * np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y)
        + a * (-2.0 * (np.pi**2) * u_star)
    ) + u_star**3

    prob = GraphEllipticProblem.from_structured_triangulation(
        x=x,
        y=y,
        forcing=forcing,
        diffusivity=a,
        reaction=lambda u: u**3,
        reaction_prime=lambda u: 3.0 * u**2,
        boundary_values=u_star,
    )
    rng = np.random.default_rng(7)
    u_hat = u_star.ravel() + 0.2 * rng.standard_normal(prob.shape)
    u_hat[prob.boundary_indices] = -0.75

    cfg = DefectConfig(
        formulation=formulation,
        linear_solver=linear_solver,
        max_iter=8,
        abs_tol=1e-10,
        rel_tol=1e-10,
        regularization=1e-12,
        krylov_maxiter=1200,
    )
    res = run_defect_correction(prob, u_hat, cfg)
    comp = evaluate_defect_correction(res, u_star.ravel(), case_name="p1_fem")

    assert res.converged
    assert res.final_defect.bc_rms < 1e-10
    assert res.final_defect.pde_rms < 1e-8
    assert comp.win
    assert comp.rel_l2_after < 2e-2
    assert comp.rel_l2_after < 0.1 * comp.rel_l2_before


def test_graph_elliptic_unstructured_delaunay_mesh_and_bounds() -> None:
    rng = np.random.default_rng(42)
    # Boundary points on [0, 1]^2 + jittered interior point cloud
    side = np.linspace(0.0, 1.0, 11)
    bnd = np.vstack(
        [
            np.column_stack([side, np.zeros_like(side)]),
            np.column_stack([side, np.ones_like(side)]),
            np.column_stack([np.zeros_like(side[1:-1]), side[1:-1]]),
            np.column_stack([np.ones_like(side[1:-1]), side[1:-1]]),
        ]
    )
    gx, gy = np.meshgrid(side[1:-1], side[1:-1], indexing="xy")
    interior = np.column_stack([gx.ravel(), gy.ravel()]) + 0.015 * rng.standard_normal((81, 2))
    nodes = np.vstack([bnd, interior])

    u_star = np.sin(np.pi * nodes[:, 0]) * np.sin(np.pi * nodes[:, 1])
    forcing = 2.0 * (np.pi**2) * u_star + 0.5 * (u_star**3)

    prob = GraphEllipticProblem.from_delaunay(
        nodes=nodes,
        forcing=forcing,
        diffusivity=1.0,
        reaction=lambda u: 0.5 * (u**3),
        reaction_prime=lambda u: 1.5 * (u**2),
        boundary_values=0.0,
        bounds=(-0.05, 1.05),
    )
    assert len(prob.boundary_indices) == len(bnd)

    u_hat = u_star + 0.25 * rng.standard_normal(len(nodes))
    u_hat[0] = 2.0  # violates both boundary and box bound
    res = run_defect_correction(prob, u_hat, DefectConfig(max_iter=8))
    comp = evaluate_defect_correction(res, u_star, case_name="delaunay_p1")

    assert res.converged
    assert res.final_defect.bound_violation == 0.0
    assert res.final_defect.bc_rms < 1e-12
    assert comp.win
    assert comp.rel_l2_after < 2.5e-2


def test_graph_elliptic_weighted_graph_and_frozen_gnn_wrapper() -> None:
    torch.manual_seed(0)
    n = 16
    x = np.linspace(0.0, 1.0, n)
    nodes = np.column_stack([x, np.sin(np.pi * x)])
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=int)
    weights = np.full(len(edges), float((n - 1) ** 2), dtype=float)
    bmask = np.zeros(n, dtype=bool)
    bmask[0] = True
    bmask[-1] = True

    u_star = np.sin(np.pi * x)
    # Build discrete forcing consistent with graph Laplacian + u^2
    prob_tmp = GraphEllipticProblem(
        nodes=nodes,
        forcing=np.zeros(n),
        edges=edges,
        edge_weights=weights,
        reaction=lambda u: 0.2 * u**2,
        reaction_prime=lambda u: 0.4 * u,
        boundary_mask=bmask,
        boundary_values=u_star,
    )
    forcing = np.asarray(prob_tmp._op_csc @ u_star, dtype=float) + 0.2 * (u_star**2)
    prob = GraphEllipticProblem(
        nodes=nodes,
        forcing=forcing,
        edges=edges,
        edge_weights=weights,
        reaction=lambda u: 0.2 * u**2,
        reaction_prime=lambda u: 0.4 * u,
        boundary_mask=bmask,
        boundary_values=u_star,
    )

    gnn = _SimpleMessagePassingGNN(in_dim=3, hidden=16)
    gnn.train()
    digest_before = _weights_digest(gnn)

    def _predict_gnn(p: GraphEllipticProblem) -> np.ndarray:
        was_train = gnn.training
        gnn.eval()
        try:
            with torch.no_grad():
                feats = np.column_stack([p.nodes, p.forcing])
                out = gnn(torch.as_tensor(feats, dtype=torch.float32), torch.as_tensor(p.edges, dtype=torch.long))
                return out.cpu().numpy().astype(float)
        finally:
            if was_train:
                gnn.train()

    corrector = FrozenMultiFamilyCorrector(_predict_gnn, mode="problem", name="frozen_mpnn")
    comp, res = corrector.evaluate(prob, u_star, case_name="weighted_graph_gnn")

    assert gnn.training is True
    assert _weights_digest(gnn) == digest_before
    assert res.converged
    assert comp.win
    assert comp.rel_l2_after < 1e-10

    # Also verify mode="coords" works directly on GraphEllipticProblem via problem.nodes
    coord_mlp = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1)).double()
    coord_digest = _weights_digest(coord_mlp)
    coord_corr = FrozenMultiFamilyCorrector(coord_mlp, mode="coords", name="coord_mlp_f64")
    comp_c, res_c = coord_corr.evaluate(prob, u_star, case_name="graph_coords")
    assert _weights_digest(coord_mlp) == coord_digest
    assert res_c.converged and comp_c.win


def test_graph_elliptic_exact_jacobian_and_adjoint_identity() -> None:
    x = np.linspace(0.0, 1.0, 6)
    y = np.linspace(0.0, 1.0, 6)
    prob = GraphEllipticProblem.from_structured_triangulation(
        x=x,
        y=y,
        forcing=np.ones((6, 6)),
        diffusivity=1.2,
        reaction=lambda u: np.sin(u),
        reaction_prime=lambda u: np.cos(u),
        boundary_values=0.0,
    )
    rng = np.random.default_rng(11)
    u = rng.standard_normal(prob.shape)
    v = rng.standard_normal(prob.shape)
    w = rng.standard_normal(prob.shape)

    jac = prob.build_jacobian(u, enforce_bc=True)
    # Exact adjoint dot-product identity
    lhs = float(np.dot(jac @ v, w))
    rhs = float(np.dot(v, jac.T @ w))
    assert np.isclose(lhs, rhs, rtol=1e-12, atol=1e-12)

    # Finite-difference Fréchet derivative check on interior & boundary residual
    eps = 1e-7
    r_p = prob.compute_defect(u + eps * v)
    r_m = prob.compute_defect(u - eps * v)
    fd_vec = (r_p.pde_defect - r_m.pde_defect) / (2.0 * eps)
    fd_vec[prob.boundary_indices] = v[prob.boundary_indices]
    assert np.allclose(jac @ v, fd_vec, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Conservation Drift & Memory Profiling
# ---------------------------------------------------------------------------


def test_conservation_drift_periodic_burgers_and_diffusion() -> None:
    nx = 48
    x = np.linspace(0.0, 2.0 * np.pi, nx, endpoint=False)
    t = np.linspace(0.0, 0.25, 11)
    u0 = 0.4 + 0.5 * np.sin(x) + 0.2 * np.cos(2.0 * x)

    burgers = Burgers1DProblem(
        x=x, t=t, u0=u0, viscosity=0.05, boundary=BoundarySpec("periodic"), theta=0.5
    )
    # Corrupt initial prediction with a non-conservative mass-drifting bias
    u_hat = np.broadcast_to(u0, (len(t), nx)).copy()
    u_hat += 0.15 * (t[:, None] / t[-1])

    profiled = run_defect_correction_profiled(burgers, u_hat, DefectConfig(max_iter=8))
    assert profiled.result.converged
    assert profiled.conservation is not None
    assert profiled.conservation.quantity_name == "total_mass"
    assert profiled.conservation.max_abs_drift_before > 0.5
    assert profiled.conservation.max_abs_drift_after < 1e-10
    assert profiled.conservation.conservation_improved

    # Periodic pure diffusion also conserves total mass
    diff_prob = SemilinearParabolicProblem(
        x=x, t=t, u0=u0, diffusion=0.05, reaction="none", boundary=BoundarySpec("periodic")
    )
    prof_d = run_defect_correction_profiled(diff_prob, u_hat, DefectConfig(max_iter=6))
    assert prof_d.conservation is not None
    assert prof_d.conservation.max_abs_drift_after < 1e-10
    assert prof_d.conservation.conservation_improved

    # Non-conservative problem returns None unless custom quantity_fn is provided
    ac_prob = SemilinearParabolicProblem(
        x=x, t=t, u0=u0, diffusion=0.05, reaction="allen_cahn", boundary=BoundarySpec("periodic")
    )
    assert measure_conservation_drift(ac_prob, u_hat, u_hat) is None


def test_run_defect_correction_profiled_preserves_tracemalloc_state() -> None:
    nx = 12
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, nx)
    X, Y = np.meshgrid(x, y, indexing="xy")
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y)
    prob = Elliptic2DProblem(x=x, y=y, forcing=2.0 * (np.pi**2) * u_star, boundary_values=0.0)
    u_hat = np.zeros_like(u_star)

    # Case A: tracemalloc initially stopped -> remains stopped afterward
    if tracemalloc.is_tracing():
        tracemalloc.stop()
    prof_a = run_defect_correction_profiled(prob, u_hat, reference=u_star)
    assert not tracemalloc.is_tracing()
    assert prof_a.peak_memory_bytes > 0
    assert prof_a.comparison is not None and prof_a.comparison.win

    # Case B: tracemalloc already active -> stays active afterward
    tracemalloc.start()
    try:
        old_peak = bytearray(8_000_000)
        del old_peak
        before_peak = tracemalloc.get_traced_memory()[1]
        prof_b = run_defect_correction_profiled(prob, u_hat, reference=u_star)
        assert tracemalloc.is_tracing()
        assert tracemalloc.get_traced_memory()[1] >= before_peak
        assert prof_b.peak_memory_bytes is None
    finally:
        tracemalloc.stop()


# ---------------------------------------------------------------------------
# 3. Native PINNeAPPle TrustReport Bridge
# ---------------------------------------------------------------------------


def test_trust_report_approved_and_reject_honest_failure_modes() -> None:
    nx, ny = 17, 17
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y)
    forcing = 2.0 * (np.pi**2) * u_star + u_star**3

    prob_true = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=forcing,
        diffusivity=1.0,
        reaction=lambda u: u**3,
        reaction_prime=lambda u: 3.0 * u**2,
        boundary_values=0.0,
        bounds=(-0.05, 1.05),
    )
    rng = np.random.default_rng(3)
    u_hat = u_star + 0.15 * rng.standard_normal(u_star.shape)

    # Clean win -> APPROVED
    prof_ok = run_defect_correction_profiled(prob_true, u_hat, reference=u_star)
    rep_ok = defect_correction_to_trust_report(
        prof_ok.result,
        comparison=prof_ok.comparison,
        bounds_enforced=True,
        rel_l2_tol=5e-2,
    )
    assert rep_ok.decisao == APPROVED
    by_name = {c.name: c for c in rep_ok.checks}
    assert by_name["pde_residual"].status == SUPPORTS
    assert by_name["boundary_condition"].status == SUPPORTS
    assert by_name["admissibility_bounds"].status == SUPPORTS
    assert by_name["reference_accuracy"].status == SUPPORTS
    assert by_name["initial_condition"].status == NOT_RUN

    # Misspecified diffusivity (5x wrong) -> residual drops, reference error degrades -> REJECT!
    prob_wrong = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=forcing,
        diffusivity=5.0,
        reaction=lambda u: u**3,
        reaction_prime=lambda u: 3.0 * u**2,
        boundary_values=0.0,
    )
    prof_bad = run_defect_correction_profiled(prob_wrong, u_hat, reference=u_star)
    assert prof_bad.comparison is not None
    assert prof_bad.comparison.status == "residual_only_error_degraded"
    assert not prof_bad.comparison.win
    rep_bad = defect_correction_to_trust_report(prof_bad.result, comparison=prof_bad.comparison)
    assert rep_bad.decisao == REJECT
    bad_checks = {c.name: c for c in rep_bad.checks}
    assert bad_checks["reference_accuracy"].status == CONTRADICTS

    # Without reference -> reference_accuracy must be NOT_RUN (never falsely SUPPORTS)
    rep_noref = defect_correction_to_trust_report(prof_ok.result)
    noref_checks = {c.name: c for c in rep_noref.checks}
    assert noref_checks["reference_accuracy"].status == NOT_RUN


def test_trust_report_rejects_pde_residual_degradation() -> None:
    # Exact Allen-Cahn equilibrium u_hat == 0 has initial pde_rms == 0 while u0 != 0:
    # 1-step correction lowers combined merit by fixing IC, but raises PDE residual > 0 -> REJECT.
    x = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    t = np.linspace(0.0, 0.4, 9)
    u0 = 0.5 * np.sin(x)
    prob = SemilinearParabolicProblem(
        x=x, t=t, u0=u0, diffusion=0.02, reaction="allen_cahn", boundary=BoundarySpec("periodic")
    )
    u_hat = np.zeros((len(t), len(x)))
    prof = run_defect_correction_profiled(prob, u_hat, DefectConfig(max_iter=1))
    assert prof.result.initial_defect.pde_rms == 0.0
    assert prof.result.final_defect.pde_rms > 0.0
    rep = defect_correction_to_trust_report(prof.result)
    assert rep.decisao == REJECT
    assert {c.name: c for c in rep.checks}["pde_residual"].status == CONTRADICTS


# ---------------------------------------------------------------------------
# 4. Native PDEDeclaration & PhysicalProblem Bridges
# ---------------------------------------------------------------------------


def test_problem_from_pde_declaration_bridges() -> None:
    x = np.linspace(0.0, 1.0, 21)
    t = np.linspace(0.0, 0.1, 6)
    u0 = np.sin(np.pi * x)

    heat_decl = PDEDeclaration(type="heat", coord_index={"x": 0, "t": 1}, coefficients={"alpha": 0})
    heat_prob = problem_from_pde_declaration(heat_decl, x=x, t=t, u0=u0, params=np.array([0.05]))
    assert isinstance(heat_prob, SemilinearParabolicProblem)
    res_h = run_defect_correction_profiled(heat_prob, np.broadcast_to(u0, (len(t), len(x))))
    assert res_h.result.converged

    burgers_prob = problem_from_pde_declaration(
        {"type": "burgers", "coefficients": {"nu": 0.05}}, x=x, t=t, u0=u0
    )
    assert isinstance(burgers_prob, Burgers1DProblem)
    res_b = run_defect_correction(burgers_prob, np.broadcast_to(u0, (len(t), len(x))))
    assert res_b.converged

    lap_prob = problem_from_pde_declaration(
        {"type": "laplace_2d"}, x=x, y=x, boundary_values=np.outer(np.ones_like(x), x)
    )
    assert isinstance(lap_prob, Elliptic2DProblem)
    res_l = run_defect_correction(lap_prob, np.zeros((len(x), len(x))))
    assert res_l.converged


def test_problem_from_physical_problem_native_presets() -> None:
    # 1. Native burgers_1d preset
    pp_burgers = pp.PhysicalProblem.from_preset("burgers_1d")
    b_prob = problem_from_physical_problem(pp_burgers, nx=33, nt=11)
    assert isinstance(b_prob, Burgers1DProblem)
    assert np.isclose(b_prob.viscosity, 0.01)
    u_init_b = np.broadcast_to(b_prob.u0, b_prob.shape).copy()
    res_b = run_defect_correction(b_prob, u_init_b, DefectConfig(max_iter=8))
    assert res_b.converged
    assert res_b.final_defect.pde_rms < 1e-8

    # 2. Native poisson_2d preset with source_fn in ctx
    pp_poisson = pp.PhysicalProblem.from_preset("poisson_2d")
    p_prob = problem_from_physical_problem(
        pp_poisson,
        nx=17,
        ny=17,
        ctx={"source_fn": lambda xy: 2.0 * (np.pi**2) * np.sin(np.pi * xy[:, 0]) * np.sin(np.pi * xy[:, 1])},
    )
    assert isinstance(p_prob, Elliptic2DProblem)
    X, Y = np.meshgrid(p_prob.x, p_prob.y, indexing="xy")
    u_exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
    prof_p = run_defect_correction_profiled(p_prob, np.zeros_like(u_exact), reference=u_exact)
    assert prof_p.result.converged
    assert prof_p.comparison is not None and prof_p.comparison.win
    rep_p = defect_correction_to_trust_report(prof_p.result, comparison=prof_p.comparison, rel_l2_tol=1e-2)
    from pinneapple_analysis.trust.trust_report import TrustReport

    native_policy = TrustReport(checks=rep_p.checks)
    assert rep_p.min_coverage == native_policy.min_coverage
    assert rep_p.min_score == native_policy.min_score
    assert rep_p.decisao == native_policy.decisao

    # 3. Native laplace_2d preset
    pp_laplace = pp.PhysicalProblem.from_preset("laplace_2d")
    l_prob = problem_from_physical_problem(pp_laplace, nx=13, ny=13, boundary_values=1.0)
    assert isinstance(l_prob, Elliptic2DProblem)
    res_l = run_defect_correction(l_prob, np.zeros(l_prob.shape))
    assert res_l.converged
    assert np.allclose(res_l.u_corrected, 1.0, atol=1e-8)


@pytest.mark.parametrize(
    ("formulation", "regularization"),
    [
        ("newton", 0.0),
        ("constrained_qp", 0.01),
        ("constrained_qp", 1.0),
    ],
)
def test_graph_elliptic_enforce_bc_false_corrects_interior(
    formulation: str, regularization: float
) -> None:
    """GraphEllipticProblem eliminates boundary DOFs when enforce_bc=False (0.0 drift under QP)."""
    x = np.linspace(0.0, 1.0, 11)
    y = np.linspace(0.0, 1.0, 11)
    X, Y = np.meshgrid(x, y, indexing="xy")
    u_star = np.sin(np.pi * X) * np.sin(np.pi * Y)
    forcing = 2.0 * (np.pi**2) * u_star + u_star**3

    prob = GraphEllipticProblem.from_structured_triangulation(
        x=x,
        y=y,
        forcing=forcing,
        diffusivity=1.0,
        reaction=lambda u: u**3,
        reaction_prime=lambda u: 3.0 * u**2,
        boundary_values=0.0,
    )
    rng = np.random.default_rng(77)
    u_hat = u_star.ravel() + 0.2 * rng.standard_normal(prob.shape)
    u_hat[prob.boundary_indices] = 0.25

    res = run_defect_correction(
        prob,
        u_hat,
        DefectConfig(
            formulation=formulation,
            enforce_bc=False,
            regularization=regularization,
            max_iter=8,
        ),
    )
    assert res.converged
    assert not res.fallback_triggered
    assert res.final_defect.pde_rms < 1e-6 * res.initial_defect.pde_rms
    np.testing.assert_array_equal(
        res.u_corrected[prob.boundary_indices], u_hat[prob.boundary_indices]
    )


def test_frozen_boundary_vs_enforce_bounds_precedence() -> None:
    """Global admissibility bounds take precedence over out-of-bounds frozen boundaries;
    in-bounds frozen boundaries stay bit-for-bit fixed.
    """
    nx, ny = 11, 11
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    u_mode = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # Case 1: in-bounds frozen boundary (0.2) + positive forcing -> interior solution 0.2 + 0.4*u_mode <= 0.6 < 1.2
    prob_in = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=0.4 * 2.0 * (np.pi**2) * u_mode,
        diffusivity=1.0,
        boundary_kind="dirichlet",
        boundary_values=0.0,
        bounds=(0.0, 1.2),
    )
    u_in = np.zeros_like(u_mode)
    u_in[prob_in._boundary_mask] = 0.2
    res_in = run_defect_correction(
        prob_in, u_in, DefectConfig(enforce_bc=False, enforce_bounds=True, max_iter=8)
    )
    assert res_in.converged
    assert res_in.final_defect.bound_violation == 0.0
    np.testing.assert_array_equal(
        res_in.u_corrected[prob_in._boundary_mask], u_in[prob_in._boundary_mask]
    )

    # Case 2: out-of-bounds frozen boundary (1.5 > 1.2) + negative forcing ->
    # initial projection clips boundary 1.5 -> 1.2; interior solution 1.2 - 0.4*u_mode in [0.8, 1.2]
    prob_out = Elliptic2DProblem(
        x=x,
        y=y,
        forcing=-0.4 * 2.0 * (np.pi**2) * u_mode,
        diffusivity=1.0,
        boundary_kind="dirichlet",
        boundary_values=0.0,
        bounds=(0.0, 1.2),
    )
    u_out = np.full_like(u_mode, 0.5)
    u_out[prob_out._boundary_mask] = 1.5
    res_out = run_defect_correction(
        prob_out, u_out, DefectConfig(enforce_bc=False, enforce_bounds=True, max_iter=8)
    )
    assert res_out.converged
    assert res_out.final_defect.bound_violation == 0.0
    np.testing.assert_array_equal(
        res_out.u_corrected[prob_out._boundary_mask],
        np.full(int(np.sum(prob_out._boundary_mask)), 1.2),
    )


def test_custom_conservation_fn_and_problem_aware_trust_report() -> None:
    """Custom conservation quantity_fn uses its own t0 reference, and problem-aware TrustReport
    evaluates exact-zero Dirichlet BCs as SUPPORTS rather than NOT_RUN.
    """
    x = np.linspace(0.0, 1.0, 17)
    t = np.linspace(0.0, 0.1, 6)
    u0 = np.sin(np.pi * x)
    prob = Burgers1DProblem(
        x=x, t=t, u0=u0, viscosity=0.05, boundary=BoundarySpec("dirichlet", left=0.0, right=0.0)
    )
    u_init = np.broadcast_to(u0, prob.shape).copy()  # already satisfies zero Dirichlet BCs!
    prof = run_defect_correction_profiled(
        prob,
        u_init,
        quantity_fn=lambda u: 0.5 * prob.dx * np.sum(u**2, axis=1),
        quantity_name="discrete_l2_energy",
    )
    assert prof.conservation is not None
    expected_e0 = float(0.5 * prob.dx * np.sum(u0**2))
    assert np.isclose(prof.conservation.initial_quantity, expected_e0, rtol=1e-12)

    rep = defect_correction_to_trust_report(prof.result, problem=prob)
    by_name = {c.name: c for c in rep.checks}
    assert by_name["boundary_condition"].status == SUPPORTS
    assert by_name["initial_condition"].status == SUPPORTS


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"nodes": [[0, 0], [1, 0], [0, np.nan]]}, "finite coordinates"),
        ({"forcing": [0.0, np.inf, 0.0]}, "finite values"),
        ({"triangles": [[0.1, 1, 2]]}, "integer indices"),
        ({"triangles": [[0, 0, 2]]}, "repeat an index"),
        ({"triangles": [[0, 1, 3]]}, "out of range"),
        ({"triangles": [[0, 1, 2], [2, 0, 1]]}, "duplicate triangles"),
        ({"diffusivity": np.nan}, "finite"),
        ({"diffusivity": [0.0, 1.0, 2.0]}, "positive"),
        ({"boundary_values": [0.0, np.nan, 0.0]}, "finite values"),
        ({"boundary_mask": [True, True, np.nan]}, "boolean"),
    ],
)
def test_invalid_fem_inputs_refused(overrides, match) -> None:
    kwargs = dict(nodes=np.array([[0, 0], [1, 0], [0, 1]]),
                  triangles=np.array([[0, 1, 2]]), forcing=np.zeros(3))
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=match):
        GraphEllipticProblem(**kwargs)


def test_fem_orphan_and_disconnected_graph_refused() -> None:
    nodes = np.array([[0, 0], [1, 0], [0, 1], [3, 3]])
    with pytest.raises(ValueError, match="orphan"):
        GraphEllipticProblem(nodes, np.zeros(4), triangles=np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="Dirichlet boundary pin"):
        GraphEllipticProblem(
            nodes, np.zeros(4), edges=np.array([[0, 1], [2, 3]]),
            boundary_mask=np.array([True, False, False, False]),
        )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"edges": [[0.7, 1.8], [1.2, 2.9]]}, "integer indices"),
        ({"edge_weights": [1.0, np.nan]}, "finite"),
        ({"edge_weights": [1.0, 0.0]}, "Dirichlet boundary pin"),
        ({"diffusivity": np.inf}, "finite"),
    ],
)
def test_invalid_graph_inputs_refused(kwargs, match) -> None:
    args = dict(nodes=np.arange(3.0)[:, None], forcing=np.zeros(3),
                edges=np.array([[0, 1], [1, 2]]),
                boundary_mask=np.array([True, False, False]))
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        GraphEllipticProblem(**args)


def test_native_burgers_uses_selectors_not_names() -> None:
    native = pp.PhysicalProblem.from_preset("burgers_1d")
    ic, left, right = native.conditions
    native = replace(native, conditions=(
        ic,
        replace(left, name="inlet", value_fn=lambda X, ctx: np.ones(len(X))),
        replace(right, name="outlet", value_fn=lambda X, ctx: np.full(len(X), 2.0)),
    ))
    problem = problem_from_physical_problem(native, nx=9, nt=5)
    np.testing.assert_array_equal(problem.boundary.left, np.ones(5))
    np.testing.assert_array_equal(problem.boundary.right, np.full(5, 2.0))
    with pytest.raises(ValueError, match="incomplete dirichlet"):
        problem_from_physical_problem(replace(native, conditions=native.conditions[:-1]))


def test_native_poisson_composes_multiple_dirichlet_conditions() -> None:
    native = pp.PhysicalProblem.from_preset("poisson_2d")
    bc = native.conditions[0]
    left = replace(bc, name="inlet", selector_type="callable",
                   selector=lambda X, ctx: np.isclose(X[:, 0], 0.0),
                   value_fn=lambda X, ctx: np.ones(len(X)))
    other = replace(bc, name="remaining", selector_type="callable",
                    selector=lambda X, ctx: ~np.isclose(X[:, 0], 0.0),
                    value_fn=lambda X, ctx: 1.0 + X[:, 0])
    native = replace(native, conditions=(left, other))
    problem = problem_from_physical_problem(native, nx=9, ny=9, forcing=np.zeros((9, 9)))
    result = run_defect_correction(problem, np.zeros(problem.shape))
    assert result.converged
    np.testing.assert_allclose(result.u_corrected, 1.0 + np.broadcast_to(problem.x, (9, 9)), atol=1e-9)
    conflict = replace(other, selector_type="all", value_fn=lambda X, ctx: np.full(len(X), 2.0))
    with pytest.raises(ValueError, match="conflicting overlapping"):
        problem_from_physical_problem(replace(native, conditions=(left, conflict)),
                                      nx=9, ny=9, forcing=np.zeros((9, 9)))
    mixed = replace(other, kind="neumann")
    with pytest.raises(ValueError, match="unsupported native condition"):
        problem_from_physical_problem(replace(native, conditions=(left, mixed)),
                                      nx=9, ny=9, forcing=np.zeros((9, 9)))
    with pytest.raises(ValueError, match="requires forcing"):
        problem_from_physical_problem(native, nx=9, ny=9)


def test_native_reaction_terms_are_not_silently_dropped() -> None:
    native = pp.PhysicalProblem.from_preset("burgers_1d")
    reaction = replace(native.pde, kind="reaction_diffusion", params={"D": 0.01, "r": 2.0})
    with pytest.raises(ValueError, match="not supported"):
        problem_from_physical_problem(replace(native, pde=reaction))
    altered = replace(native.pde, params={"nu": 0.01, "r": 2.0})
    with pytest.raises(ValueError, match="unsupported native PDE parameters"):
        problem_from_physical_problem(replace(native, pde=altered))


def test_conservation_requires_physical_reference() -> None:
    x = np.linspace(0.0, 1.0, 9)
    t = np.linspace(0.0, 0.1, 4)
    prob = SemilinearParabolicProblem(
        x=x, t=t, u0=np.ones(9), diffusion=0.1, reaction="none", boundary=BoundarySpec("periodic"))
    u = np.full(prob.shape, 2.0)

    def quantity(arr):
        if arr.shape != prob.shape:
            raise ValueError("requires full time grid")
        return arr.sum(axis=1)

    with pytest.raises(ValueError, match="supply reference_initial"):
        measure_conservation_drift(prob, u, u, quantity_fn=quantity)
    diag = measure_conservation_drift(prob, u, u, quantity_fn=quantity, reference_initial=9.0)
    assert diag.initial_quantity == 9.0
    assert diag.max_rel_drift_after == 1.0
    prof = run_defect_correction_profiled(prob, u, quantity_fn=quantity, reference_initial=9.0)
    assert prof.conservation.initial_quantity == 9.0
    with pytest.raises(ValueError, match="1-D time series"):
        measure_conservation_drift(prob, u, u, quantity_fn=lambda a: a[:, :2])
    with pytest.raises(ValueError, match="finite"):
        measure_conservation_drift(prob, u, u, quantity_fn=lambda a: np.full(len(a), np.nan))
    with pytest.raises(ValueError, match="finite"):
        measure_conservation_drift(prob, u, u, quantity_fn=quantity, reference_initial=np.inf)


def test_defect_report_obeys_native_policy_defaults(monkeypatch) -> None:
    from pinneapple_analysis.trust import trust_report

    # An explicitly configured stricter native policy must reach the bridge.
    monkeypatch.setattr(trust_report, "_policy_value", lambda key, default: 0.95)
    x = np.linspace(0.0, 1.0, 5)
    prob = Elliptic2DProblem(x=x, y=x, forcing=np.zeros((5, 5)), boundary_values=0.0)
    res = run_defect_correction(prob, np.zeros(prob.shape))
    report = defect_correction_to_trust_report(res, problem=prob)
    assert report.min_coverage == 0.95 and report.min_score == 0.95
    assert report.decisao == trust_report.REVIEW
    explicit = defect_correction_to_trust_report(
        res, problem=prob, min_coverage=0.4, min_score=0.8)
    assert explicit.min_coverage == 0.4 and explicit.min_score == 0.8
    assert explicit.decisao == trust_report.APPROVED
