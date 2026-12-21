"""Small CPU smoke experiment on planar Poiseuille flow, not a performance ranking."""
import os

import torch

from pinneapple_tools.physics_workflows.operators import build_mesh_operator, mesh_forward
from pinneapple_tools.physics_workflows.validation import pareto_search


def evaluate(candidate, trial):
    name, root = candidate
    torch.manual_seed(42)
    lr = 0.002
    model = build_mesh_operator(name, root, space_dim=3, fun_dim=0, n_layers=2,
                                n_hidden=32, n_head=4, out_dim=1, slice_num=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def predict(amplitude):
        x = torch.linspace(0, 1, 5)
        y = torch.linspace(-1, 1, 17)
        pos = torch.cartesian_prod(x, y)
        features = torch.cat([pos, torch.full_like(pos[:, :1], amplitude)], dim=1)
        kw = {"chunk_size": 32} if name == "transolver3" else {"positions": pos}
        u = mesh_forward(model, name, features, **kw).reshape(len(x), len(y))
        target = amplitude * (1 - y.square())
        return u, target.expand_as(u)

    for i in range(300):
        optimizer.zero_grad()
        u, target = predict((0.5, 1.0, 1.5)[i % 3])
        (u - target).square().mean().backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        amp = 1.25
        u, target = predict(amp)
        error = (u - target).norm() / target.norm()
        # Dimensionless transverse momentum balance and no-slip at both walls.
        curvature = torch.diff(u, n=2, dim=1) / (2 / 16)**2
        residual = ((curvature + 2 * amp) / (2 * amp)).square().mean()
        boundary = (u[:, [0, -1]] / amp).square().mean()
        return error.item(), (residual + boundary).sqrt().item()


if __name__ == "__main__":
    torch.set_num_threads(1)
    candidates = {"transolver3": ("transolver3", os.environ["TRANSOLVER3_ROOT"]),
                  "hno_airfrans": ("hno_airfrans", os.environ["HNO_ROOT"])}
    study = pareto_search(candidates, evaluate, trials=2)
    for trial in study.best_trials:
        print(trial.params, trial.values)
