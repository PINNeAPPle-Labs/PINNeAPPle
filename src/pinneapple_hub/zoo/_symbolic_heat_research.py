"""Exact archived dimensionless symbolic heat hybrid checkpoint; no refitting."""

from __future__ import annotations

import numpy as np

from ._external_research import ExternalResearch

T_END = 0.05
N = 32
TEXT = "d(u, t) - alpha * lap(u)"


def symbolic():
    from pinneapple_physics.symbolic_pde.text import parse_system

    return parse_system(
        [TEXT],
        [
            {
                "kind": "initial",
                "on": "t_min",
                "equation": "u = sin(pi*x)*sin(pi*y) + a*sin(2*pi*x)*sin(pi*y)",
            },
            {"kind": "dirichlet", "on": "boundary", "equation": "u = 0"},
        ],
        coords=["x", "y", "t"],
        fields=["u"],
        coefficients={"alpha": 0.1, "a": 0.0},
    )


def exact(x, y, t, alpha, a):
    return np.exp(-2 * np.pi**2 * alpha * t) * np.sin(np.pi * x) * np.sin(np.pi * y) + a * np.exp(
        -5 * np.pi**2 * alpha * t
    ) * np.sin(2 * np.pi * x) * np.sin(np.pi * y)


class SymbolicHeatResearch(ExternalResearch):
    adapter = "external_symbolic_heat_grouped"

    def _build(self, config):
        import torch
        from torch import nn

        class Surrogate(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(5, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1)
                )

            def forward(self, q):
                x, y, t, alpha, a = q.T
                initial = torch.sin(torch.pi * x) * torch.sin(torch.pi * y) + a * torch.sin(
                    2 * torch.pi * x
                ) * torch.sin(torch.pi * y)
                z = torch.stack(
                    [
                        2 * x - 1,
                        2 * y - 1,
                        2 * t / T_END - 1,
                        (alpha - 0.125) / 0.075,
                        a / 0.25,
                    ],
                    dim=1,
                )
                correction = self.net(z).squeeze(1) * 16 * x * (1 - x) * y * (1 - y) * t / T_END
                return initial + correction

        return Surrogate()

    def _load_state(self, state):
        import torch

        if (
            set(state) != {"state_dict", "epochs", "seed", "equation"}
            or state["epochs"] != 80
            or state["seed"] != 12517
            or state["equation"] != TEXT
        ):
            raise ValueError("unexpected original symbolic heat checkpoint")
        expected = self.module.state_dict()
        tensors = state["state_dict"]
        if set(tensors) != set(expected) or any(
            v.shape != expected[k].shape
            or v.dtype != expected[k].dtype
            or not torch.isfinite(v).all()
            for k, v in tensors.items()
        ):
            raise ValueError("unexpected original tensor layout")
        self.module.load_state_dict(tensors, strict=True)

    def _forward(self, X):
        import torch

        if not np.isfinite(X).all():
            raise ValueError("finite dimensionless inputs required")
        q = torch.as_tensor(X, dtype=torch.float32)
        with torch.no_grad():
            return {"u": np.concatenate([self.module(c).numpy() for c in q.split(4096)])}

    @staticmethod
    def _grid(data, i):
        t, x = data["t"][i], data["x"][i]
        tt, xx, yy = np.meshgrid(t, x, x, indexing="ij")
        a, b = data["alpha"][i], data["a"][i]
        q = np.stack(
            [xx.ravel(), yy.ravel(), tt.ravel(), np.full(tt.size, a), np.full(tt.size, b)], axis=1
        )
        return q, xx, yy, tt, a, b, t

    def reference(self, split="locked", *, offline=None):
        from . import datasets

        d = datasets.load(self.card.data_lineage["dataset"], split=split, offline=offline)
        q = []
        y = []
        for i in range(d.n_rows):
            z, xx, yy, tt, a, b, _ = self._grid(d, i)
            q.append(z)
            y.append(exact(xx, yy, tt, a, b).ravel())
        return np.concatenate(q), np.concatenate(y)[:, None]

    def evaluate_splits(self, splits=("locked",), *, offline=None):
        import torch

        from pinneapple_physics.symbolic_pde.text import compile_expr
        from pinneapple_veriphysics.surrogate_gates import relative_l2

        from . import datasets

        system = symbolic()
        compiled = compile_expr(system.pdes[0].residual, "torch")
        train = datasets.load(self.card.data_lineage["dataset"], split="train", offline=offline)
        baseline = train["native_u"].mean(0)
        result = {}
        for split in splits:
            d = datasets.load(self.card.data_lineage["dataset"], split=split, offline=offline)
            for i in range(d.n_rows):
                q, xx, yy, tt, alpha, a, t = self._grid(d, i)
                u = self._forward(q)["u"].reshape(tt.shape).astype(float)
                truth = exact(xx, yy, tt, alpha, a)
                pde, deriv, lap = residual(
                    self.module, torch.as_tensor(q[::83], dtype=torch.float32), compiled
                )
                pde_rel = float(
                    torch.linalg.vector_norm(pde)
                    / (torch.linalg.vector_norm(deriv) + torch.linalg.vector_norm(lap) + 1e-12)
                )
                boundary = np.concatenate(
                    [
                        u[:, 0, :].ravel(),
                        u[:, -1, :].ravel(),
                        u[:, :, 0].ravel(),
                        u[:, :, -1].ravel(),
                    ]
                )
                energy = 0.5 * np.sum(u * u, axis=(1, 2)) / N**2
                mid = (u[1:] + u[:-1]) / 2
                gradx = np.diff(mid, axis=1) * N
                grady = np.diff(mid, axis=2) * N
                diss = alpha * (t[1] - t[0]) * (np.sum(gradx**2) + np.sum(grady**2)) / N**2
                midlap = (
                    mid[:, 2:, 1:-1]
                    + mid[:, :-2, 1:-1]
                    + mid[:, 1:-1, 2:]
                    + mid[:, 1:-1, :-2]
                    - 4 * mid[:, 1:-1, 1:-1]
                ) * N**2
                du = np.diff(u[:, 1:-1, 1:-1], axis=0) / (t[1] - t[0])
                m = {
                    "relative_l2": relative_l2(u, truth),
                    "mean_train_field_l2": relative_l2(baseline, truth),
                    "initial_persistence_l2": relative_l2(
                        np.broadcast_to(truth[0], truth.shape), truth
                    ),
                    "symbolic_residual_relative": pde_rel,
                    "independent_discrete_residual_relative": float(
                        np.linalg.norm(du - alpha * midlap)
                        / (np.linalg.norm(du) + np.linalg.norm(alpha * midlap) + 1e-12)
                    ),
                    "boundary_max": float(np.max(np.abs(boundary))),
                    "initial_max": float(np.max(np.abs(u[0] - truth[0]))),
                    "energy_balance_relative": float(
                        abs(energy[0] - energy[-1] - diss) / energy[0]
                    ),
                    "energy_max_increase": float(max(0, np.max(np.diff(energy)))),
                }
                result.update({f"{split}/group{int(d['group'][i])}_{k}": v for k, v in m.items()})
        return result

    def save(self, directory):
        raise NotImplementedError("exact checksummed original checkpoint available")


def residual(net, q, compiled):
    import torch

    q = q.detach().requires_grad_(True)
    u = net(q)
    gradient = torch.autograd.grad(u.sum(), q, create_graph=True)[0]
    xx = torch.autograd.grad(gradient[:, 0].sum(), q, create_graph=True)[0][:, 0]
    yy = torch.autograd.grad(gradient[:, 1].sum(), q, create_graph=True)[0][:, 1]
    env = {"u": u, "alpha": q[:, 3], "u__t": gradient[:, 2], "u__xx": xx, "u__yy": yy}
    return compiled(env), gradient[:, 2], q[:, 3] * (xx + yy)
