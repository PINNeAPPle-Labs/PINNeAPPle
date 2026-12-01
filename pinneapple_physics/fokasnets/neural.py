"""FokasNets in PyTorch: the lifted Fokas-PINN whose missing trace is completed from the Global Relation inside
training, and the two baselines the paper compares against (standard PINN and lifted PINN).

Paper: arXiv:2611.33549, Sec. 3 (Definitions 1-5 and Fig. 1), Sec. 5.1 with App. B.2, and the protocol of Sec. 6.1
(same network, same collocation, same optimizer and budget for the three methods), with the errors of eqs.
(97)-(98).

The three models, in the paper's terms:

- :class:`VanillaPINN`  ``u = v_theta``, every condition a penalty (eq. 8);
- :class:`LiftedPINN`   ``u = L(z; d) + beta v_theta``, the missing trace ``z`` trained jointly with ``theta``;
- :class:`FokasPINN`    ``u = L(z*; d) + beta v_theta``, ``z*`` *computed* at every iteration as the zero of the
  finite Global Relation residual for the current ``theta`` (Definition 3; eqs. (40)-(42), rule (LS)), and training
  backpropagates through that solve (Fig. 1).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from .global_relation import CompletionRule, SquareGlobalRelation
from .square import SquareConstruction, gate, gate_normal_derivative, gate_partials

__all__ = ["TrainBudget", "RunResult", "VanillaPINN", "LiftedPINN", "FokasPINN", "train_model", "evaluate"]


def _as(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=torch.float64)


def _mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int, *, seed: int | None = None,
         dtype: torch.dtype = torch.float64) -> nn.Sequential:
    """Fully connected tanh network, Xavier-normal weights and zero biases (Sec. 6.1)."""
    gen = torch.Generator().manual_seed(0 if seed is None else int(seed))
    layers: list[nn.Module] = []
    width = in_dim
    for h in hidden:
        lin = nn.Linear(width, h, dtype=dtype)
        with torch.no_grad():
            bound = (6.0 / (width + h)) ** 0.5
            lin.weight.copy_(torch.empty(h, width, dtype=dtype).uniform_(-bound, bound, generator=gen))
            lin.bias.zero_()
        layers += [lin, nn.Tanh()]
        width = h
    out = nn.Linear(width, out_dim, dtype=dtype)
    with torch.no_grad():
        bound = (6.0 / (width + out_dim)) ** 0.5
        out.weight.copy_(torch.empty(out_dim, width, dtype=dtype).uniform_(-bound, bound, generator=gen))
        out.bias.zero_()
    layers.append(out)
    return nn.Sequential(*layers)


@dataclass
class TrainBudget:
    """The training budget of Table 7 for the elliptic square problems: 1000 Adam + 10 000 quasi-Newton steps."""
    adam_iterations: int = 1000
    quasi_newton_iterations: int = 10_000
    adam_lr: float = 1e-3
    newton_steps: int = 3           # Global Relation completion steps per iteration, warm-started
    lambda_pde: float = 1.0
    lambda_neumann: float = 1.0
    lambda_dirichlet: float = 1.0   # baselines only: the lift imposes the Dirichlet data by construction
    hidden: tuple[int, ...] = (32, 32)
    seed: int = 0
    log_every: int = 250


@dataclass
class RunResult:
    method: str
    loss_history: list = field(default_factory=list)
    seconds: float = 0.0
    iterations: int = 0
    final: dict = field(default_factory=dict)


class _Common(nn.Module):
    """The network, the sampled fields of the loss, the lift matrices and the paper's error metrics."""

    method = ""

    def __init__(self, construction: SquareConstruction, gr: SquareGlobalRelation, *, hidden=(32, 32),
                 seed: int | None = None, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.construction = construction
        self.gr = gr
        self.net = _mlp(2, tuple(hidden), 1, seed=seed, dtype=dtype)
        self.dtype = dtype
        c = construction
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=dtype)  # noqa: E731
        self.register_buffer("x_grid", t(c.x_grid))
        self.register_buffer("y_grid", t(c.y_grid))
        self.register_buffer("w_grid", t(c.w_grid / c.w_grid.mean()))
        self.register_buffer("beta", t(c.beta_grid))
        b, bx, by, lb = (torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=dtype)
                         for a in gate_partials(c.x_grid, c.y_grid))
        self.register_buffer("beta_x", bx)
        self.register_buffer("beta_y", by)
        self.register_buffer("lap_beta", lb)
        self.register_buffer("F", t(gr.source_values()))
        self.register_buffer("K", t(gr.K))
        self.register_buffer("Q", t(gr.Q))
        self.register_buffer("b", t(gr.b))
        self.register_buffer("x_side", t(c.nodes))
        self.register_buffer("w_side", t(np.tile(c.weights / c.weights.mean(), 2)))
        self.register_buffer("beta_side", t(np.tile(gate_normal_derivative(c.nodes), 2)))   # d_n beta, not beta
        self.register_buffer("w_neumann", t(np.concatenate((gr.case.neumann(c.nodes, 0.0),
                                                            gr.case.neumann(c.nodes, 1.0)))))
        gx, _ = np.polynomial.legendre.leggauss(c.n_side)
        yq = 0.5 * (gx + 1.0)
        self.register_buffer("x_dirichlet", t(np.concatenate((np.zeros_like(yq), np.ones_like(yq)))))
        self.register_buffer("y_dirichlet", t(np.concatenate((yq, yq))))
        self.register_buffer("w_dirichlet", t(np.tile(c.weights / c.weights.mean(), 2)))
        self.register_buffer("g_dirichlet", t(np.concatenate((gr.case.exact(np.zeros_like(yq), yq),
                                                              gr.case.exact(np.ones_like(yq), yq)))))
        matrices = c.lift_matrices(gr.traces_exact)
        for name in ("A", "l0", "dA", "dl0", "bA", "bn0"):
            self.register_buffer(name, t(matrices[name]))
        self.register_buffer("z0", t(gr.z_exact))

    # ---- network fields ----------------------------------------------------------------------------------------
    def network_grid(self) -> torch.Tensor:
        return self.net(torch.stack((self.x_grid, self.y_grid), dim=-1)).reshape(-1)

    def _side_tensors(self, t=None):
        """The two horizontal sides as one batch: south half ``y = 0`` then north half ``y = 1``."""
        x = self.x_side if t is None else _as(t)
        return torch.cat([x, x]), torch.cat([torch.zeros_like(x), torch.ones_like(x)])

    def network_side(self, create_graph: bool = True, t=None):
        x, y = self._side_tensors(t)
        return self._net_with_normal(x, y, create_graph)

    def network_laplacian_grid(self) -> torch.Tensor:
        with torch.enable_grad():
            return self._laplacian_grid()

    def _laplacian_grid(self) -> torch.Tensor:
        x = self.x_grid.detach().clone().requires_grad_(True)
        y = self.y_grid.detach().clone().requires_grad_(True)
        v = self.net(torch.stack((x, y), dim=-1)).reshape(-1)
        gx, gy = torch.autograd.grad(v.sum(), (x, y), create_graph=True)
        hxx = torch.autograd.grad(gx.sum(), x, create_graph=True)[0]
        hyy = torch.autograd.grad(gy.sum(), y, create_graph=True)[0]
        return hxx + hyy

    def network_gradients_grid(self):
        """``(v, v_x, v_y, lap v)`` at the collocation grid, by autograd."""
        with torch.enable_grad():
            return self._gradients_grid()

    def _gradients_grid(self):
        x = self.x_grid.detach().clone().requires_grad_(True)
        y = self.y_grid.detach().clone().requires_grad_(True)
        v = self.net(torch.stack((x, y), dim=-1)).reshape(-1)
        gx, gy = torch.autograd.grad(v.sum(), (x, y), create_graph=True)
        hxx = torch.autograd.grad(gx.sum(), x, create_graph=True)[0]
        hyy = torch.autograd.grad(gy.sum(), y, create_graph=True)[0]
        return v, gx, gy, hxx + hyy

    def _net_with_normal(self, x, y, create_graph=True):
        """The network on the two horizontal sides and its outward normal derivative (autograd, no in-place)."""
        with torch.enable_grad():
            return self._net_with_normal_inner(x, y, create_graph)

    def _net_with_normal_inner(self, x, y, create_graph=True):
        x = x.detach().clone().requires_grad_(True)
        y = y.detach().clone().requires_grad_(True)
        v = self.net(torch.stack((x, y), dim=-1)).reshape(-1)
        gy = torch.autograd.grad(v.sum(), y, create_graph=create_graph)[0]
        half = x.shape[0] // 2
        sign = torch.cat([-torch.ones(half, dtype=v.dtype), torch.ones(half, dtype=v.dtype)])
        return v, sign * gy

    # ---- the models --------------------------------------------------------------------------------------------
    def values(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def loss_terms(self) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    # ---- the errors of eqs. (97)-(98) --------------------------------------------------------------------------
    def errors(self, *, seed: int = 2026) -> dict[str, float]:
        """Interior, Dirichlet, Neumann, completed-trace and pooled test errors.

        Test points are disjoint from the collocation nodes: the interior uses a 40 x 40 Gauss grid of the same
        rule the paper uses for the test set (Table 7: 9264 interior + 512 boundary points), the boundary a
        200-point Gauss rule per side.
        """
        case = self.gr.case
        gx, _ = np.polynomial.legendre.leggauss(40)
        xi = 0.5 * (gx + 1.0)
        X, Y = np.meshgrid(xi, xi, indexing="xy")
        u = self.values(X.ravel(), Y.ravel())
        exact = np.asarray(case.exact(X.ravel(), Y.ravel()))
        interior = float(np.linalg.norm(u - exact) / np.linalg.norm(exact))

        gy, _ = np.polynomial.legendre.leggauss(200)
        tv = 0.5 * (gy + 1.0)
        d = np.concatenate([self.values(np.zeros_like(tv), tv), self.values(np.ones_like(tv), tv)])
        d_ex = np.concatenate([case.exact(np.zeros_like(tv), tv), case.exact(np.ones_like(tv), tv)])
        n_val = np.concatenate([self.values(tv, np.zeros_like(tv)), self.values(tv, np.ones_like(tv))])
        n_ex = np.concatenate([case.exact(tv, np.zeros_like(tv)), case.exact(tv, np.ones_like(tv))])
        w_exact = np.concatenate([case.neumann(tv, 0.0), case.neumann(tv, 1.0)])
        dn = self.normal_derivative(tv)
        pooled = _pooled(u, exact, n_val, n_ex)
        return {"E_test": pooled,
                "E_interior": interior,
                "E_dirichlet": float(np.linalg.norm(d - d_ex) / np.linalg.norm(d_ex)),
                "E_neumann": float(np.linalg.norm(dn - w_exact) / np.linalg.norm(w_exact)),
                "E_missed": float(np.linalg.norm(n_val - n_ex) / np.linalg.norm(n_ex))}

    def normal_derivative(self, t: np.ndarray) -> np.ndarray:
        raise NotImplementedError


def _pooled(ui, u_ex, ub, ub_ex) -> float:
    """Relative pooled error over interior and boundary test points, each half with total weight one (eq. 98)."""
    num = (np.sum((ui - u_ex) ** 2) / ui.size + np.sum((ub - ub_ex) ** 2) / ub.size)
    den = (np.sum(u_ex ** 2) / ui.size + np.sum(ub_ex ** 2) / ub.size)
    return float(np.sqrt(num / den))


class VanillaPINN(_Common):
    """Standard PINN: the network is the solution, the boundary and initial data are penalties (eq. 8)."""
    method = "PINN"

    def values(self, x, y) -> np.ndarray:
        with torch.no_grad():
            return self.net(torch.stack((_as(x), _as(y)), dim=-1)).reshape(-1).detach().numpy()

    def normal_derivative(self, t) -> np.ndarray:
        _, dn = self.network_side(create_graph=False, t=t)
        return dn.detach().numpy()

    def loss_terms(self) -> dict[str, torch.Tensor]:
        u = self.network_grid()
        lap = self.network_laplacian_grid()
        res = -lap + self.gr.case.reaction(u) - self.F
        l_pde = torch.sum(self.w_grid * res ** 2) / torch.sum(self.w_grid)
        _, dn = self.network_side()
        l_n = torch.sum(self.w_side * (dn - self.w_neumann) ** 2) / torch.sum(self.w_side)
        u_dir = self.net(torch.stack((self.x_dirichlet, self.y_dirichlet), dim=-1)).reshape(-1)
        l_d = torch.sum(self.w_dirichlet * (u_dir - self.g_dirichlet) ** 2) / torch.sum(self.w_dirichlet)
        return {"pde": l_pde, "neumann": l_n, "dirichlet": l_d}


class _Lifted(_Common):
    """The lifted approximation ``u = L(z; d) + beta v_theta`` of Definition 1, with ``z`` supplied by the caller."""

    def lift_values(self, z: torch.Tensor) -> torch.Tensor:
        return self.A @ z + self.l0 + self.beta * self.network_grid()

    def lift_laplacian(self, z: torch.Tensor) -> torch.Tensor:
        """``Delta u`` of the lifted approximation, with the chain rule of eq. (79) for ``Delta(beta v)``."""
        _, gx, gy, lap_v = self.network_gradients_grid()
        return (self.dA @ z + self.dl0 + self.beta * lap_v
                + 2.0 * (self.beta_x * gx + self.beta_y * gy) + self.lap_beta * self.network_grid())

    def _traces_of(self, z: np.ndarray):
        c = self.construction
        return self.gr.traces_exact.replace(south=z[: c.n_side], north=z[c.n_side:])

    def values(self, x, y) -> np.ndarray:
        c = self.construction
        z = self.trace_values()
        traces = self._traces_of(z)
        with torch.no_grad():
            v = self.net(torch.stack((_as(x), _as(y)), dim=-1)).reshape(-1).detach().numpy()
        return c.lift(x, y, traces) + np.asarray(gate(x, y)) * v

    def normal_derivative(self, t) -> np.ndarray:
        c = self.construction
        traces = self._traces_of(self.trace_values())
        base = np.concatenate([c.lift_normal_derivative(t, "south", traces),
                               c.lift_normal_derivative(t, "north", traces)])
        v_side, _ = self.network_side(create_graph=False, t=t)
        beta = torch.as_tensor(np.tile(gate_normal_derivative(np.asarray(t, dtype=np.float64)), 2), dtype=self.dtype)
        return base + (beta * v_side).detach().numpy()

    def loss_terms(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        u = self.lift_values(z)
        res = -self.lift_laplacian(z) + self.gr.case.reaction(u) - self.F
        l_pde = torch.sum(self.w_grid * res ** 2) / torch.sum(self.w_grid)
        v_side, _ = self.network_side()
        dn = self.bA @ z + self.bn0 + self.beta_side * v_side   # beta = 0 on the sides, so d_n(beta v) = (d_n beta) v
        l_n = torch.sum(self.w_side * (dn - self.w_neumann) ** 2) / torch.sum(self.w_side)
        return {"pde": l_pde, "neumann": l_n, "dirichlet": torch.zeros((), dtype=self.dtype)}

    def trace_values(self) -> np.ndarray:
        raise NotImplementedError


class LiftedPINN(_Lifted):
    """Lifted PINN: the lift imposes the Dirichlet data; the missing trace ``z`` is trained with ``theta``."""
    method = "lifted PINN"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.z = nn.Parameter(torch.zeros(self.A.shape[1], dtype=self.dtype))

    def trace_values(self) -> np.ndarray:
        return self.z.detach().numpy()

    def loss_terms(self, z=None) -> dict[str, torch.Tensor]:
        return super().loss_terms(self.z if z is None else z)


class FokasPINN(_Lifted):
    """Fokas-PINN: the missing trace is not trained, it is completed from the Global Relation at every iteration.

    The completion is the zero of the finite Global Relation residual (Definition 5, eq. (41)) found with rule
    (LS) of eq. (42), Gauss-Newton steps on ``||r(z; theta, d)||^2`` warm-started from the previous iteration. It
    runs in torch inside :meth:`loss_terms`, so the loss depends on ``theta`` through ``z*(theta, d)`` and training
    backpropagates through the solve: eq. (44) evaluated as the paper does in Fig. 1.
    """
    method = "Fokas-PINN"

    def __init__(self, *args, newton_steps: int = 3, rule: str = CompletionRule.LS, **kwargs):
        super().__init__(*args, **kwargs)
        self.newton_steps = int(newton_steps)
        self.rule = rule
        self._z_cache = None
        self.register_buffer("z_last", torch.zeros_like(self.z0))   # warm start: the previous completion

    def trace_values(self) -> np.ndarray:
        with torch.no_grad():
            return self.complete().numpy()

    def complete(self) -> torch.Tensor:
        z = self.z_last if self._z_cache is None else self._z_cache
        scale = float(torch.linalg.norm(self.b))
        for _ in range(self.newton_steps):
            u = self.lift_values(z)
            r = self.K @ z - self.b + self.Q @ (self.gr.case.reaction(u) - self.F)
            if float(torch.linalg.norm(r).detach()) <= 1e-12 * scale:
                break
            dR = self.gr.case.reaction_derivative(u)
            J = self.K + self.Q @ (dR.unsqueeze(-1) * self.A)
            step = torch.linalg.solve(J, r) if self.rule == CompletionRule.R \
                else torch.linalg.lstsq(J, r.unsqueeze(-1)).solution.reshape(-1)
            z = z - step
        with torch.no_grad():
            self.z_last.copy_(z.detach())
        self._z_cache = z.detach()
        return z

    def loss_terms(self, z=None) -> dict[str, torch.Tensor]:
        return super().loss_terms(self.complete() if z is None else z)

    def completion_residual(self) -> float:
        with torch.no_grad():
            z = self.complete()
            r = self.K @ z - self.b + self.Q @ (self.gr.case.reaction(self.lift_values(z)) - self.F)
            return float(torch.linalg.norm(r) / torch.linalg.norm(self.b))


def train_model(model, budget: TrainBudget, *, verbose: bool = False) -> RunResult:
    """Adam at 1e-3 followed by SSBroyden with a strong-Wolfe line search, the protocol of Sec. 6.1."""
    from pinneapple_neural.trainer.self_scaled_qn import SelfScaledQuasiNewton

    t0 = time.perf_counter()
    params = [p for p in model.parameters() if p.requires_grad]
    adam = torch.optim.Adam(params, lr=budget.adam_lr)
    history: list[float] = []

    def loss_of() -> torch.Tensor:
        terms = model.loss_terms()
        return (budget.lambda_pde * terms["pde"] + budget.lambda_neumann * terms["neumann"]
                + budget.lambda_dirichlet * terms["dirichlet"])

    for it in range(budget.adam_iterations):
        adam.zero_grad(set_to_none=True)
        loss = loss_of()
        loss.backward()
        adam.step()
        if budget.log_every and it % budget.log_every == 0:
            history.append(float(loss))
            if verbose:
                print(f"  {model.method:12s} adam {it:5d}  loss {float(loss):.3e}", flush=True)
    iterations = budget.adam_iterations
    if budget.quasi_newton_iterations > 0:
        qn = SelfScaledQuasiNewton(params, variant="ssbroyden", max_iter=budget.quasi_newton_iterations,
                                   tolerance_grad=1e-14, tolerance_change=1e-16)

        def closure():
            qn.zero_grad(set_to_none=True)
            loss = loss_of()
            loss.backward()
            return loss

        qn.step(closure)
        iterations += budget.quasi_newton_iterations
        if verbose:
            print(f"  {model.method:12s} ssbroyden finished", flush=True)
    final = float(loss_of().detach())
    return RunResult(method=model.method, loss_history=history, seconds=time.perf_counter() - t0,
                     iterations=iterations, final={"loss": final})


def evaluate(model, *, seed: int = 2026) -> dict[str, float]:
    """The paper's error table for one trained model, plus the completion residual of a Fokas-PINN."""
    out = model.errors(seed=seed)
    if isinstance(model, FokasPINN):
        out["completion_residual"] = model.completion_residual()
    return out
