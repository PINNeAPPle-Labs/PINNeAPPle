"""Pass-3 benchmark: unstructured Delaunay GNN surrogate, conservation & memory profiling,
and native PhysicalProblem + TrustReport audit integration (#3662).

Trains and freezes a pure-PyTorch message-passing GNN on held-out variable-forcing
2-D semilinear elliptic problems over an unstructured Delaunay mesh, verifies unchanged
SHA-256 weight digests, profiles runtime and peak memory (``tracemalloc``), measures
mass conservation on periodic viscous Burgers, and emits native ``TrustReport`` verdicts
including an honest ``REJECT`` on misspecified diffusivity.

Run directly::

    python benchmarks/graph_and_audit_defect_correction.py
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import pinneapple as pp
from pinneapple_analysis.surrogate import (
    BoundarySpec,
    Burgers1DProblem,
    DefectConfig,
    FrozenMultiFamilyCorrector,
    GraphEllipticProblem,
    defect_correction_to_trust_report,
    problem_from_physical_problem,
    run_defect_correction,
    run_defect_correction_profiled,
)


def _weights_digest(model: nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class MessagePassingSurrogate(nn.Module):
    """Lightweight message-passing GNN mapping (x, y, forcing) -> nodal u on unstructured meshes."""

    def __init__(self, in_dim: int = 3, hidden: int = 48, n_layers: int = 3) -> None:
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden)
        self.msg_layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])
        self.upd_layers = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(n_layers)])
        self.head = nn.Linear(hidden, 1)

    def forward(self, node_feats: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.enc(node_feats))
        src = torch.cat([edges[:, 0], edges[:, 1]], dim=0)
        dst = torch.cat([edges[:, 1], edges[:, 0]], dim=0)
        deg = torch.zeros((h.shape[0], 1), dtype=h.dtype, device=h.device)
        deg.index_add_(0, dst, torch.ones((dst.shape[0], 1), dtype=h.dtype, device=h.device))
        deg = torch.clamp(deg, min=1.0)
        for msg, upd in zip(self.msg_layers, self.upd_layers, strict=True):
            m = torch.tanh(msg(h[src]))
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, m)
            h = h + torch.tanh(upd(torch.cat([h, agg / deg], dim=1)))
        return self.head(h).squeeze(-1)


def _build_delaunay_nodes(n_side: int = 13, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = np.linspace(0.0, 1.0, n_side)
    bnd = np.vstack(
        [
            np.column_stack([s, np.zeros_like(s)]),
            np.column_stack([s, np.ones_like(s)]),
            np.column_stack([np.zeros_like(s[1:-1]), s[1:-1]]),
            np.column_stack([np.ones_like(s[1:-1]), s[1:-1]]),
        ]
    )
    gx, gy = np.meshgrid(s[1:-1], s[1:-1], indexing="xy")
    interior = np.column_stack([gx.ravel(), gy.ravel()]) + 0.012 * rng.standard_normal(((n_side - 2) ** 2, 2))
    return np.vstack([bnd, interior])


def _make_semilinear_forcing(nodes: np.ndarray, c1: float, c2: float) -> tuple[np.ndarray, np.ndarray]:
    x, y = nodes[:, 0], nodes[:, 1]
    u = c1 * np.sin(np.pi * x) * np.sin(np.pi * y) + c2 * np.sin(2.0 * np.pi * x) * np.sin(np.pi * y)
    neg_lap = (
        c1 * 2.0 * (np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)
        + c2 * 5.0 * (np.pi**2) * np.sin(2.0 * np.pi * x) * np.sin(np.pi * y)
    )
    f = neg_lap + u**3
    return u, f


def _train_frozen_gnn(nodes: np.ndarray, edges: np.ndarray, *, seed: int = 0) -> MessagePassingSurrogate:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MessagePassingSurrogate(in_dim=3, hidden=48, n_layers=3)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    edges_t = torch.as_tensor(edges, dtype=torch.long)

    train_samples: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(16):
        c1 = float(rng.uniform(0.5, 1.3))
        c2 = float(rng.uniform(-0.4, 0.4))
        u_ref, f_val = _make_semilinear_forcing(nodes, c1, c2)
        feats = torch.as_tensor(np.column_stack([nodes, f_val / 25.0]), dtype=torch.float32)
        train_samples.append((feats, torch.as_tensor(u_ref, dtype=torch.float32)))

    model.train()
    for _ in range(90):
        opt.zero_grad()
        loss = torch.zeros((), dtype=torch.float32)
        for feats, target in train_samples:
            pred = model(feats, edges_t)
            loss = loss + torch.mean((pred - target) ** 2)
        (loss / len(train_samples)).backward()
        opt.step()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _time_fn(fn: Any, n_runs: int = 7) -> tuple[Any, float, float]:
    fn()  # warmup
    times_ms: list[float] = []
    out = None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        out = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return out, float(np.median(times_ms)), float(np.percentile(times_ms, 95))


def run_benchmark(n_runs: int = 7) -> dict[str, Any]:
    nodes = _build_delaunay_nodes(n_side=13, seed=123)
    u_test, f_test = _make_semilinear_forcing(nodes, c1=1.05, c2=-0.35)

    prob_gnn = GraphEllipticProblem.from_delaunay(
        nodes=nodes,
        forcing=f_test,
        diffusivity=1.0,
        reaction=lambda u: u**3,
        reaction_prime=lambda u: 3.0 * u**2,
        boundary_values=0.0,
        bounds=(-1.5, 1.5),
        name="delaunay_semilinear_elliptic",
    )
    assert prob_gnn.edges is not None
    gnn = _train_frozen_gnn(nodes, prob_gnn.edges, seed=7)
    digest_before = _weights_digest(gnn)
    edges_t = torch.as_tensor(prob_gnn.edges, dtype=torch.long)

    def _gnn_predict(p: GraphEllipticProblem) -> np.ndarray:
        with torch.no_grad():
            feats = torch.as_tensor(np.column_stack([p.nodes, p.forcing / 25.0]), dtype=torch.float32)
            return gnn(feats, edges_t).cpu().numpy().astype(float)

    rows: list[dict[str, Any]] = []
    cfg_1 = DefectConfig(max_iter=1, abs_tol=1e-9, rel_tol=1e-7)
    cfg_full = DefectConfig(max_iter=8, abs_tol=1e-9, rel_tol=1e-7)

    # 1. Direct P1 FEM Newton from zero
    res_dir, med_d, p95_d = _time_fn(lambda: run_defect_correction(prob_gnn, np.zeros(prob_gnn.shape), cfg_full), n_runs)
    prof_dir = run_defect_correction_profiled(prob_gnn, np.zeros(prob_gnn.shape), cfg_full, reference=u_test)
    rows.append(
        {
            "case": "delaunay_p1_elliptic",
            "method": "direct_p1_newton (from 0)",
            "regime": "direct_solver",
            "rel_l2": float(np.linalg.norm(res_dir.u_corrected - u_test) / np.linalg.norm(u_test)),
            "pde_res": res_dir.final_defect.pde_rms,
            "median_ms": med_d,
            "p95_ms": p95_d,
            "peak_kb": None if prof_dir.peak_memory_bytes is None else prof_dir.peak_memory_bytes / 1024.0,
            "iters": res_dir.iterations,
        }
    )

    # 2. Frozen GNN alone / + 1 iter / + full
    corr = FrozenMultiFamilyCorrector(_gnn_predict, mode="problem", config=cfg_full, name="frozen_mpnn")
    (u_gnn, _), med_g, p95_g = _time_fn(lambda: corr.predict_raw(prob_gnn), n_runs)
    d_gnn = prob_gnn.compute_defect(u_gnn)
    rows.append(
        {
            "case": "delaunay_p1_elliptic",
            "method": "frozen_mpnn (alone)",
            "regime": "held_out",
            "rel_l2": float(np.linalg.norm(u_gnn - u_test) / np.linalg.norm(u_test)),
            "pde_res": d_gnn.pde_rms,
            "median_ms": med_g,
            "p95_ms": p95_g,
            "peak_kb": None,
            "iters": 0,
        }
    )

    (res_g1, _), med_g1, p95_g1 = _time_fn(lambda: corr.predict(prob_gnn, config=cfg_1), n_runs)
    prof_g1 = run_defect_correction_profiled(prob_gnn, u_gnn, cfg_1, reference=u_test, surrogate_name="frozen_mpnn")
    rows.append(
        {
            "case": "delaunay_p1_elliptic",
            "method": "frozen_mpnn + defect (1 iter)",
            "regime": "held_out",
            "rel_l2": float(np.linalg.norm(res_g1.u_corrected - u_test) / np.linalg.norm(u_test)),
            "pde_res": res_g1.final_defect.pde_rms,
            "median_ms": med_g1,
            "p95_ms": p95_g1,
            "peak_kb": None if prof_g1.peak_memory_bytes is None else prof_g1.peak_memory_bytes / 1024.0,
            "iters": res_g1.iterations,
        }
    )

    (res_gf, _), med_gf, p95_gf = _time_fn(lambda: corr.predict(prob_gnn, config=cfg_full), n_runs)
    prof_gf = run_defect_correction_profiled(prob_gnn, u_gnn, cfg_full, reference=u_test, surrogate_name="frozen_mpnn")
    trust_gnn_ok = defect_correction_to_trust_report(
        prof_gf.result, comparison=prof_gf.comparison, bounds_enforced=True, rel_l2_tol=5e-2
    )
    rows.append(
        {
            "case": "delaunay_p1_elliptic",
            "method": "frozen_mpnn + defect (full)",
            "regime": "held_out",
            "rel_l2": float(np.linalg.norm(res_gf.u_corrected - u_test) / np.linalg.norm(u_test)),
            "pde_res": res_gf.final_defect.pde_rms,
            "median_ms": med_gf,
            "p95_ms": p95_gf,
            "peak_kb": None if prof_gf.peak_memory_bytes is None else prof_gf.peak_memory_bytes / 1024.0,
            "iters": res_gf.iterations,
        }
    )

    # 3. Honest failure mode on unstructured mesh: misspecified diffusivity (4x wrong) -> TrustReport REJECT
    prob_gnn_wrong = GraphEllipticProblem.from_delaunay(
        nodes=nodes,
        forcing=f_test,
        diffusivity=4.0,
        reaction=lambda u: u**3,
        reaction_prime=lambda u: 3.0 * u**2,
        boundary_values=0.0,
        name="delaunay_misspecified_diffusivity",
    )
    prof_wrong = run_defect_correction_profiled(
        prob_gnn_wrong, u_gnn, cfg_full, reference=u_test, surrogate_name="frozen_mpnn"
    )
    trust_gnn_reject = defect_correction_to_trust_report(prof_wrong.result, comparison=prof_wrong.comparison)

    # 4. Periodic Burgers conservation & native PhysicalProblem("poisson_2d") TrustReport
    x_b = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    t_b = np.linspace(0.0, 0.3, 16)
    u0_b = 0.5 + 0.4 * np.sin(x_b) + 0.15 * np.cos(2.0 * x_b)
    burgers = Burgers1DProblem(x=x_b, t=t_b, u0=u0_b, viscosity=0.05, boundary=BoundarySpec("periodic"))
    u_hat_b = np.broadcast_to(u0_b, burgers.shape).copy() + 0.12 * (t_b[:, None] / t_b[-1])
    prof_burgers = run_defect_correction_profiled(burgers, u_hat_b, cfg_full)
    trust_burgers = defect_correction_to_trust_report(
        prof_burgers.result, conservation=prof_burgers.conservation
    )

    pp_poisson = pp.PhysicalProblem.from_preset("poisson_2d")
    p2d = problem_from_physical_problem(
        pp_poisson,
        nx=25,
        ny=25,
        ctx={"source_fn": lambda xy: 2.0 * (np.pi**2) * np.sin(np.pi * xy[:, 0]) * np.sin(np.pi * xy[:, 1])},
    )
    X, Y = np.meshgrid(p2d.x, p2d.y, indexing="xy")
    u_exact_p = np.sin(np.pi * X) * np.sin(np.pi * Y)
    rng = np.random.default_rng(5)
    u_hat_p = u_exact_p + 0.15 * rng.standard_normal(u_exact_p.shape)
    prof_p2d = run_defect_correction_profiled(p2d, u_hat_p, cfg_full, reference=u_exact_p, surrogate_name="noisy_pred")
    trust_p2d = defect_correction_to_trust_report(prof_p2d.result, comparison=prof_p2d.comparison, rel_l2_tol=1e-2)

    weights_frozen = _weights_digest(gnn) == digest_before
    return {
        "weights_frozen_verified": weights_frozen,
        "rows": rows,
        "trust_gnn_ok": trust_gnn_ok,
        "trust_gnn_reject": trust_gnn_reject,
        "conservation_burgers": prof_burgers.conservation,
        "trust_burgers": trust_burgers,
        "trust_p2d": trust_p2d,
    }


def main() -> None:
    out = run_benchmark()
    print("# Pass-3 Graph/FEM, Conservation, Memory & TrustReport Benchmark (#3662)\n")
    print(f"- **GNN weights frozen verified**: `{out['weights_frozen_verified']}`")
    print("\n| Case | Method | Regime | Rel L2 | PDE Res | Median ms | p95 ms | Peak KB | Iters |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in out["rows"]:
        print(
            f"| {r['case']} | {r['method']} | `{r['regime']}` | {r['rel_l2']:.3e} | "
            f"{r['pde_res']:.2e} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{'N/A' if r['peak_kb'] is None else format(r['peak_kb'], '.1f')} | {r['iters']} |"
        )

    cb = out["conservation_burgers"]
    print("\n## Conservation & Native TrustReport Verdicts\n")
    print(
        f"- **delaunay_p1_elliptic (frozen_mpnn)**: `TrustReport.decisao = {out['trust_gnn_ok'].decisao}` "
        f"(score={out['trust_gnn_ok'].score:.2f}, coverage={out['trust_gnn_ok'].cobertura:.0%})"
    )
    print(
        f"- **delaunay_misspecified_diffusivity (4x wrong a)**: `TrustReport.decisao = {out['trust_gnn_reject'].decisao}` "
        f"— reasons: {'; '.join(out['trust_gnn_reject'].motivos)}"
    )
    print(
        f"- **periodic_burgers_1d mass conservation**: drift `{cb.max_abs_drift_before:.3e} -> {cb.max_abs_drift_after:.3e}` "
        f"(`improved={cb.conservation_improved}`), `TrustReport.decisao = {out['trust_burgers'].decisao}`"
    )
    print(
        f"- **PhysicalProblem.from_preset('poisson_2d')**: `TrustReport.decisao = {out['trust_p2d'].decisao}` "
        f"(score={out['trust_p2d'].score:.2f})"
    )


if __name__ == "__main__":
    main()
