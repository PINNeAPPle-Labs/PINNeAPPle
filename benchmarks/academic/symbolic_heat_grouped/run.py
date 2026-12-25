"""Grouped academic symbolic heat audit; separate from the original physics-only pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dstn, idstn
from torch import nn

from pinneapple_physics.symbolic_pde.text import compile_expr, parse_system
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult, relative_l2

SEED = 12517
EPOCHS = 80
T_END = 0.05
N = 32
NT = 40
GROUPS = {
    "train": tuple(range(12)),
    "dev": tuple(range(12, 16)),
    "locked": tuple(range(16, 20)),
}
TEXT = "d(u, t) - alpha * lap(u)"


def symbolic():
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
    return np.exp(-2 * np.pi**2 * alpha * t) * np.sin(np.pi * x) * np.sin(
        np.pi * y
    ) + a * np.exp(-5 * np.pi**2 * alpha * t) * np.sin(2 * np.pi * x) * np.sin(
        np.pi * y
    )


def native(alpha, a, n=N, nt=NT):
    """Crank-Nicolson centered Dirichlet finite differences via sine diagonalization."""
    x = np.linspace(0.0, 1.0, n + 1)
    time = np.linspace(0.0, T_END, nt + 1)
    dx, dt = 1 / n, T_END / nt
    xi, yi = np.meshgrid(x[1:-1], x[1:-1], indexing="ij")
    initial = exact(xi, yi, 0.0, alpha, a)
    eig1 = 4 * np.sin(np.arange(1, n) * np.pi / (2 * n)) ** 2 / dx**2
    eig = eig1[:, None] + eig1[None, :]
    coeff = dstn(initial, type=1, norm="ortho")
    factor = (1 - alpha * dt * eig / 2) / (1 + alpha * dt * eig / 2)
    states = np.zeros((nt + 1, n + 1, n + 1))
    dissipated = 0.0
    energy0 = 0.5 * dx**2 * np.sum(initial**2)
    states[0, 1:-1, 1:-1] = initial
    for j in range(nt):
        new = coeff * factor
        dissipated += alpha * dt * dx**2 * np.sum(eig * ((new + coeff) / 2) ** 2)
        coeff = new
        states[j + 1, 1:-1, 1:-1] = idstn(coeff, type=1, norm="ortho")
    loss = energy0 - 0.5 * dx**2 * np.sum(states[-1] ** 2)
    mid = (states[1:] + states[:-1]) / 2
    lu = (
        mid[:, 2:, 1:-1]
        + mid[:, :-2, 1:-1]
        + mid[:, 1:-1, 2:]
        + mid[:, 1:-1, :-2]
        - 4 * mid[:, 1:-1, 1:-1]
    ) / dx**2
    du = np.diff(states[:, 1:-1, 1:-1], axis=0) / dt
    ledger = {
        "energy_relative": float(abs(loss - dissipated) / energy0),
        "cn_residual_relative": float(
            np.linalg.norm(du - alpha * lu) / np.linalg.norm(du)
        ),
    }
    return x, time, states, ledger


def study():
    space = []
    temporal = []
    for n in (16, 32, 64, 128):
        x, t, u, ledger = native(0.1, 0.15, n, 160)
        ref = exact(x[:, None], x[None, :], t[-1], 0.1, 0.15)
        space.append({"n": n, "relative_l2": relative_l2(u[-1], ref), **ledger})
    # Independent semi-discrete exact mode decay to isolate temporal error.
    n = 64
    dx = 1 / n
    x = np.linspace(0, 1, n + 1)
    a = 0.15
    alpha = 0.1
    lam1 = 4 * np.sin(np.pi / (2 * n)) ** 2 / dx**2
    lam2 = 4 * np.sin(np.pi / n) ** 2 / dx**2
    semi = np.sin(np.pi * x[:, None]) * np.sin(np.pi * x[None, :]) * np.exp(
        -alpha * 2 * lam1 * T_END
    ) + a * np.sin(2 * np.pi * x[:, None]) * np.sin(np.pi * x[None, :]) * np.exp(
        -alpha * (lam1 + lam2) * T_END
    )
    for nt in (2, 4, 8, 16):
        _, _, u, ledger = native(alpha, a, n, nt)
        temporal.append({"nt": nt, "relative_l2": relative_l2(u[-1], semi), **ledger})
    return {"space": space, "time": temporal}


def generate(out):
    rng = np.random.default_rng(SEED)
    parameters = rng.uniform([0.05, -0.25], [0.2, 0.25], size=(20, 2))
    states = []
    ledgers = []
    for alpha, a in parameters:
        x, t, u, ledger = native(alpha, a)
        states.append(u.astype(np.float32))
        ledgers.append(ledger)
    np.savez_compressed(
        out / "data.npz", parameters=parameters, x=x, t=t, fields=np.asarray(states)
    )
    (out / "native.json").write_text(
        json.dumps({"study": study(), "case_ledgers": ledgers}, indent=2) + "\n"
    )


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


def residual(net, q, compiled):
    q = q.detach().requires_grad_(True)
    u = net(q)
    gradient = torch.autograd.grad(u.sum(), q, create_graph=True)[0]
    xx = torch.autograd.grad(gradient[:, 0].sum(), q, create_graph=True)[0][:, 0]
    yy = torch.autograd.grad(gradient[:, 1].sum(), q, create_graph=True)[0][:, 1]
    env = {"u": u, "alpha": q[:, 3], "u__t": gradient[:, 2], "u__xx": xx, "u__yy": yy}
    return compiled(env), gradient[:, 2], q[:, 3] * (xx + yy)


def grouped_data(parameters, x, t, fields, groups):
    tt, xx, yy = np.meshgrid(t, x, x, indexing="ij")
    base = np.stack([xx.ravel(), yy.ravel(), tt.ravel()], axis=1)
    q = np.concatenate(
        [np.c_[base, np.broadcast_to(parameters[i], (len(base), 2))] for i in groups]
    )
    y = np.concatenate([fields[i].ravel() for i in groups])
    return torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(
        y, dtype=torch.float32
    )


def gate(name, value, tolerance):
    return SurrogateGateResult(
        name, bool(value <= tolerance), float(value), float(tolerance)
    ).to_dict()


def fit(out):
    with np.load(out / "data.npz", allow_pickle=False) as d:
        parameters, x, t, fields = [d[k] for k in ("parameters", "x", "t", "fields")]
    source = json.loads((out / "native.json").read_text())
    system = symbolic()
    if system.issues():
        raise ValueError(system.issues())
    compiled = compile_expr(system.pdes[0].residual, "torch")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    net = Surrogate()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    generator = torch.Generator().manual_seed(SEED + 1)
    train, y = grouped_data(parameters, x, t, fields, GROUPS["train"])
    dev, dy = grouped_data(parameters, x, t, fields, GROUPS["dev"])
    curve = []
    for _ in range(EPOCHS):
        net.train()
        for _batch in range(8):
            idx = torch.randint(len(train), (256,), generator=generator)
            q = train[idx]
            pred = net(q)
            pde, _, _ = residual(net, q, compiled)
            loss = (pred - y[idx]).square().mean() + (0.05 * pde).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            idx = torch.arange(0, len(train), 103)
            jdx = torch.arange(0, len(dev), 103)
            curve.append(
                [
                    float((net(train[idx]) - y[idx]).square().mean()),
                    float((net(dev[jdx]) - dy[jdx]).square().mean()),
                ]
            )
    torch.save(
        {
            "state_dict": net.state_dict(),
            "epochs": EPOCHS,
            "seed": SEED,
            "equation": TEXT,
        },
        out / "model.pt",
    )
    np.savez_compressed(out / "curve.npz", loss=np.asarray(curve))
    locked = list(GROUPS["locked"])
    q, _ = grouped_data(parameters, x, t, fields, locked)
    with torch.no_grad():
        pred = np.concatenate([net(part).numpy() for part in q.split(4096)]).reshape(
            len(locked), len(t), len(x), len(x)
        )
    baseline = fields[list(GROUPS["train"])].mean(0)
    initial_eq = compile_expr(system.conditions[0].residual, "numpy")
    bc_eq = compile_expr(system.conditions[1].residual, "numpy")
    tt, xx, yy = np.meshgrid(t, x, x, indexing="ij")
    metrics = {}
    gates = []
    for j, i in enumerate(locked):
        alpha, a = parameters[i]
        u = pred[j].astype(float)
        truth = exact(xx, yy, tt, alpha, a)
        pde, deriv, lap = residual(
            net, q[j * len(tt.ravel()) : (j + 1) * len(tt.ravel())][::83], compiled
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
        boundary_error = float(np.max(np.abs(bc_eq({"u": boundary}))))
        ic = float(
            np.max(np.abs(initial_eq({"u": u[0], "x": xx[0], "y": yy[0], "a": a})))
        )
        energy = 0.5 * np.sum(u * u, axis=(1, 2)) / N**2
        mid = (u[1:] + u[:-1]) / 2
        gradx = np.diff(mid, axis=1) * N
        grady = np.diff(mid, axis=2) * N
        diss = alpha * (t[1] - t[0]) * (np.sum(gradx**2) + np.sum(grady**2)) / N**2
        ledger = float(abs(energy[0] - energy[-1] - diss) / energy[0])
        midlap = (
            mid[:, 2:, 1:-1]
            + mid[:, :-2, 1:-1]
            + mid[:, 1:-1, 2:]
            + mid[:, 1:-1, :-2]
            - 4 * mid[:, 1:-1, 1:-1]
        ) * N**2
        dt = t[1] - t[0]
        du = np.diff(u[:, 1:-1, 1:-1], axis=0) / dt
        discrete = float(
            np.linalg.norm(du - alpha * midlap)
            / (np.linalg.norm(du) + np.linalg.norm(alpha * midlap) + 1e-12)
        )
        rel = relative_l2(u, truth)
        base = relative_l2(baseline, truth)
        persist = relative_l2(np.broadcast_to(truth[0], truth.shape), truth)
        metrics[str(i)] = {
            "alpha": float(alpha),
            "a": float(a),
            "relative_l2": rel,
            "mean_train_field_l2": base,
            "initial_persistence_l2": persist,
            "symbolic_residual_relative": pde_rel,
            "independent_discrete_residual_relative": discrete,
            "boundary_max": boundary_error,
            "initial_max": ic,
            "energy_balance_relative": ledger,
            "energy_max_increase": float(max(0.0, np.max(np.diff(energy)))),
        }
        gates += [
            gate(f"{i}:accuracy", rel, 0.03),
            gate(f"{i}:baseline", rel, min(base, persist)),
            gate(f"{i}:symbolic_residual", pde_rel, 0.05),
            gate(f"{i}:discrete_residual", discrete, 0.05),
            gate(f"{i}:boundary", boundary_error, 1e-6),
            gate(f"{i}:initial", ic, 1e-6),
            gate(f"{i}:energy_balance", ledger, 0.03),
            gate(f"{i}:energy_monotonic", max(0.0, np.max(np.diff(energy))), 1e-6),
        ]
    gates.append(
        gate(
            "native_energy_balance",
            max(v["energy_relative"] for v in source["case_ledgers"]),
            1e-10,
        )
    )
    gates.append(
        gate(
            "native_cn_residual",
            max(v["cn_residual_relative"] for v in source["case_ledgers"]),
            1e-9,
        )
    )
    gates.append(
        SurrogateGateResult(
            "physical_validation",
            None,
            detail="Manufactured mathematical heat equation only.",
        ).to_dict()
    )
    np.savez_compressed(
        out / "locked_predictions.npz",
        prediction=pred,
        group=locked,
        baseline=baseline,
        parameters=parameters[locked],
        x=x,
        t=t,
    )
    r = {
        "case": "symbolic_heat_grouped",
        "groups": GROUPS,
        "seed": SEED,
        "epochs": EPOCHS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "equation": TEXT,
        "metrics": metrics,
        "native": source,
        "gates": gates,
        "status": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
    }
    (out / "report.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["status"], r["parameters"])


def plot(out):
    import matplotlib.pyplot as plt

    with np.load(out / "locked_predictions.npz", allow_pickle=False) as p:
        x, t = p["x"], p["t"]
        alpha, a = p["parameters"][0]
        ref = exact(x[:, None], x[None, :], t[-1], alpha, a)
        pred = p["prediction"][0, -1]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for panel, data, title in zip(
        ax,
        (ref, pred, pred - ref),
        ("Exact mathematical truth", "Symbolic hybrid prediction", "Error"),
        strict=True,
    ):
        im = panel.imshow(data.T, origin="lower", extent=[0, 1, 0, 1])
        panel.set(title=title, xlabel="x", ylabel="y")
        fig.colorbar(im, ax=panel)
    fig.savefig(out / "heat.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--fit-existing", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    raw = a.out / "data.npz"
    if not a.fit_existing:
        if raw.exists():
            raise FileExistsError("refuse overwrite data")
        generate(a.out)
        (a.out / "data.sha256").write_text(hashlib.sha256(raw.read_bytes()).hexdigest())
    if a.generate_only:
        return
    if (
        hashlib.sha256(raw.read_bytes()).hexdigest()
        != (a.out / "data.sha256").read_text()
    ):
        raise ValueError("frozen data mismatch")
    if (a.out / "model.pt").exists():
        raise FileExistsError("refuse overwrite model")
    fit(a.out)
    plot(a.out)
    (a.out / "sha256.json").write_text(
        json.dumps(
            {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(a.out.iterdir())
                if p.is_file() and p.name != "sha256.json"
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
