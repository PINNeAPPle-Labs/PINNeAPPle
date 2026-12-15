"""Supervised spatial adapters using native PINNeAPPle architectures."""

import copy
import time

import numpy as np


class SpatialAdapter:
    def __init__(self, method, *, inputs, device="cpu", lr=0.001, max_steps=1000):
        if method not in ("unet", "gnn"):
            raise ValueError("Expected unet or gnn")
        if max_steps < 1 or lr <= 0:
            raise ValueError("Invalid training settings")
        self.method, self.inputs, self.device = method, inputs, device
        self.lr, self.max_steps = lr, max_steps

    def _sample(self, row):
        import torch

        x = torch.as_tensor(self.inputs[row["case_id"]], dtype=torch.float32, device=self.device)
        y = torch.as_tensor(row["fields"], dtype=torch.float32, device=self.device)
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("Nonfinite inputs or targets")
        if self.method == "unet":
            if (
                row["representation"] != "grid"
                or x.ndim != 3
                or y.ndim != 3
                or x.shape[1:] != y.shape[1:]
                or min(x.shape[1:]) < 8
            ):
                raise ValueError("Expected aligned channel-first 2D grids of at least 8x8")
            return x[None], y[None]
        from pinneapple_neural.architectures.graphnn.base import GraphBatch

        if row["representation"] != "graph" or x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
            raise ValueError("Expected aligned node features and targets")
        pos = torch.as_tensor(row["coordinates"], dtype=torch.float32, device=self.device)
        edges = torch.as_tensor(row["edges"], dtype=torch.long, device=self.device)
        return GraphBatch(x=x[None], pos=pos[None], edge_index=edges), y[None]

    def fit(self, *, train, validation, seed, budget_seconds):
        import torch

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        x, y = self._sample(train[0])
        if self.method == "unet":
            from pinneapple_neural.architectures.convolutions.unet import UNet2d

            model = UNet2d(in_channels=x.shape[1], out_channels=y.shape[1])
        else:
            from pinneapple_neural.architectures.graphnn.mesh_graph_net import MeshGraphNet

            model = MeshGraphNet(
                node_in_dim=x.x.shape[-1],
                out_dim=y.shape[-1],
                pos_dim=x.pos.shape[-1],
                use_pos=True,
            )
        model = model.to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        best, best_loss = None, float("inf")
        start = time.monotonic()
        for step in range(self.max_steps):
            model.train()
            x, y = self._sample(train[int(rng.integers(len(train)))])
            opt.zero_grad(set_to_none=True)
            loss = (model(x).y - y).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            opt.step()
            if (
                step % 10 == 0
                or step == self.max_steps - 1
                or time.monotonic() - start >= budget_seconds
            ):
                model.eval()
                with torch.no_grad():
                    losses = []
                    for row in validation:
                        x, y = self._sample(row)
                        losses.append(float((model(x).y - y).square().mean()))
                score = float(np.mean(losses))
                if score < best_loss:
                    best, best_loss = copy.deepcopy(model.state_dict()), score
            if time.monotonic() - start >= budget_seconds:
                break
        if best is None:
            raise RuntimeError("No finite validation checkpoint")
        model.load_state_dict(best)
        return model.eval()

    def evaluate(self, model, *, test, normalizer):
        import torch

        squared, count, reference = 0.0, 0, 0.0
        model.eval()
        with torch.no_grad():
            for row in test:
                x, y = self._sample(row)
                p = model(x).y
                if p.shape != y.shape or not torch.isfinite(p).all():
                    raise ValueError("Invalid prediction")
                p, y = p[0].cpu().numpy(), y[0].cpu().numpy()
                if self.method == "unet":
                    p, y = np.moveaxis(p, 0, -1), np.moveaxis(y, 0, -1)
                p, y = normalizer.inverse(p), normalizer.inverse(y)
                squared += float(np.sum((p - y) ** 2))
                reference += float(np.sum(y**2))
                count += y.size
        return {
            "rmse": float(np.sqrt(squared / count)),
            "relative_l2": float(np.sqrt(squared / reference)) if reference else None,
            "test_cases": len(test),
        }

    def predict_case(self, model, row, normalizer):
        import torch

        model.eval()
        with torch.no_grad():
            x, y = self._sample(row)
            p = model(x).y
            if p.shape != y.shape or not torch.isfinite(p).all():
                raise ValueError("Invalid prediction")
            p, y = p[0].cpu().numpy(), y[0].cpu().numpy()
            if self.method == "unet":
                p, y = np.moveaxis(p, 0, -1), np.moveaxis(y, 0, -1)
            return normalizer.inverse(p), normalizer.inverse(y)
