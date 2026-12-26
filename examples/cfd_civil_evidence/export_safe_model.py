"""Export this self-produced, hash-verified MLP as safe numeric NPZ + JSON.

Only use the original trusted campaign model directory created by this example.
The exported artifact requires no pickle loading for subsequent inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pinneapple_analysis.surrogate.model import SurrogateModel


def safe_predict(weights: Path, X: np.ndarray) -> np.ndarray:
    with np.load(weights, allow_pickle=False) as d:
        layers = []
        for i in range(4):
            w, b = d[f"layer_{i}_weight"], d[f"layer_{i}_bias"]
            layer = nn.Linear(w.shape[1], w.shape[0])
            layer.load_state_dict({"weight": torch.from_numpy(w), "bias": torch.from_numpy(b)})
            layers.append(layer)
            if i != 3:
                layers.append(nn.SiLU())
        model = nn.Sequential(*layers).eval()
        z = torch.as_tensor((np.asarray(X, float) - d["input_mean"]) / d["input_scale"], dtype=torch.float32)
        with torch.no_grad():
            return model(z).numpy().astype(np.float64) * d["output_scale"] + d["output_mean"]


def safe_ood(weights: Path, X: np.ndarray) -> np.ndarray:
    with np.load(weights, allow_pickle=False) as d:
        X = np.atleast_2d(np.asarray(X, float))
        outside = ~np.isfinite(X) | (X < d["ood_lo"]) | (X > d["ood_hi"])
        T = np.where(np.isfinite(X), X, 0.).copy()
        mask = d["ood_log"]
        T[:, mask] = np.log10(np.maximum(T[:, mask], 1e-300))
        Z = (T - d["ood_mean"]) / d["ood_scale"]
        distance = np.sqrt(((Z[:, None, :] - d["ood_train_Z"][None, :, :])**2).sum(-1)).min(1)
        return outside.any(1) | (distance / d["ood_spacing"] > d["ood_knn_limit"])


def predict_screened(weights: Path, X: np.ndarray) -> dict:
    """Research-only use: return null for rejected queries, never silently extrapolate."""
    X = np.atleast_2d(np.asarray(X, float))
    ood = safe_ood(weights, X)
    outputs = [None] * len(X)
    if (~ood).any():
        for index, row in zip(np.flatnonzero(~ood), safe_predict(weights, X[~ood]), strict=True):
            outputs[index] = row.tolist()
    return {"outputs": outputs, "ood": ood.tolist(), "qualification": "not_qualified",
            "deployment_authorized": False}


def export(folder: Path) -> dict:
    # Source is the model produced here; SurrogateModel.load checks its recorded hash.
    original = SurrogateModel.load(folder / "model")
    fitted, gate = original.fitted, original.gate
    layers = list(fitted.module)
    if (original.card["method"] != "mlp" or len(layers) != 7
            or any(not isinstance(layers[i], nn.Linear) for i in (0, 2, 4, 6))
            or any(not isinstance(layers[i], nn.SiLU) for i in (1, 3, 5))):
        raise ValueError("unexpected model architecture, refusing export")
    values = {f"layer_{i}_{k}": t.detach().cpu().numpy()
              for i, layer in enumerate(layers[::2]) for k, t in layer.state_dict().items()}
    values.update(input_mean=fitted.xm, input_scale=fitted.xs, output_mean=fitted.ym, output_scale=fitted.ys,
                  ood_lo=gate.lo, ood_hi=gate.hi, ood_log=gate._log, ood_mean=gate.mu, ood_scale=gate.sd,
                  ood_train_Z=gate.Z, ood_spacing=np.array(gate.spacing), ood_knn_limit=np.array(gate.knn_limit))
    weights = folder / "mlp_safe_weights.npz"
    np.savez_compressed(weights, **values)
    with np.load(folder / "dataset.npz", allow_pickle=False) as data:
        X = data["X"]
        y_original = original.predict_array(X)
        y_replay = safe_predict(weights, X)
        probe = np.concatenate([X, [[100, 600, 1000, 100, 2]]])
        original_ood = np.array([r["ood"] for r in gate.assess(probe)])
        if not np.array_equal(original_ood, safe_ood(weights, probe)):
            raise ValueError("safe OOD replay disagrees with original")
        if predict_screened(weights, probe)["outputs"][-1] is not None:
            raise ValueError("safe inference did not refuse the external query")
        if not np.array_equal(y_original, y_replay):
            raise ValueError("safe numerical replay differs from original")
        replay = {name: float(np.max(np.abs(y_original[data[name]] - y_replay[data[name]])))
                  for name in ("train", "val", "test", "shift")}
    schema = {"format": "numeric NPZ; numpy.load allow_pickle=False",
              "architecture": {"type": "MLP", "dimensions": [5, 64, 64, 64, 2],
                               "hidden_activation": "SiLU", "output_activation": "linear",
                               "parameters": 8834, "dtype": "float32"},
              "normalization": "float64 train-only mean and scale, cast standardized input to float32, "
                               "cast network output to float64 then apply output scale/mean",
              "input_names": original.input_names, "input_units": ["mm", "mm", "mm", "1", "1"],
              "output_names": original.output_names, "output_units": ["Pa", "1"],
              "ood": {"default": "refuse", "rule": "training bounds and nearest standardized (log for positive) "
                      "training point / median training spacing", **gate.to_dict()},
              "safe_weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "replay": {"all_predictions_bitwise_equal": True, "max_absolute_by_partition": replay,
                         "ood_flags_equal_on_dataset_and_outside_probe": True},
              "status": "experimental_rejected", "qualification": "not_qualified", "deployment_authorized": False}
    (folder / "mlp_safe_schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    return schema


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.folder), indent=2))


if __name__ == "__main__":
    main()
