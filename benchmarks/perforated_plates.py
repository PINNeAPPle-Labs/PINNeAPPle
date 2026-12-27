"""Fieldbench rows on the perforated plates: from the simulation to the table, with one command.

    python benchmarks/perforated_plates.py runs/plates --models ptv3 ptv3_light serialized_point_regressor transolver

The first call simulates the 500 plates into the folder (about 30 minutes with four processes). Every model is then
trained once per seed with the benchmark's own trainer and scored on the 51 test plates. A finished run is not repeated,
so the command can be stopped and started again. A result is reused only if the dataset file, the device, the training
settings and the torch version are the same; otherwise the model is trained again and both results are kept.

Displacement and von Mises stress are scored apart, as relative L2 per plate, because they do not share a unit. Peak
stress is the relative error of the highest von Mises stress more than 20 mm from the clamp: the corners of the clamp
are weakly singular, so the stress beside them belongs to the mesh.

The designs, the nodes and the split are the same on every machine. The training is seeded but not forced to be
deterministic, so expect scores near the published ones, not equal to them, and compare the mean over the seeds.
``ptv3`` and ``ptv3_light`` need a CUDA GPU with spconv and addict; most other rows also run on a CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from pinneapple_arena.fieldbench import FieldDataset, subsample_nodes
from pinneapple_arena.fieldbench.library import resolve
from pinneapple_arena.fieldbench.metrics import bootstrap_ci, relative_l2_per_geometry
from pinneapple_arena.fieldbench.trainer import predict_field_model, train_field_model
from pinneapple_simulation.pipelines.perforated_plate import build_perforated_plate_dataset

NODES, SCALE = 2048, "small"
TRAINING = {"batch_size": 1, "lr": 1e-3, "patience": 15}
MODELS = ["ptv3", "ptv3_light", "geo_transolver", "transolver", "serialized_point_regressor", "edgeconv", "pointnet"]


def scores(preds, samples) -> dict[str, list[float]]:
    """One value per plate for the displacement, the von Mises stress and its peak."""
    truths = [np.asarray(s.values) for s in samples]
    peak = []
    for p, t, s in zip(preds, truths, samples, strict=True):
        far = np.asarray(s.points)[:, 0] * s.meta["coord_scale"] + s.meta["coord_shift"][0] > 0.02
        peak.append(float(abs(p[far, 3].max() / t[far, 3].max() - 1)))
    return {"displacement": relative_l2_per_geometry([p[:, :3] for p in preds], [t[:, :3] for t in truths]).tolist(),
            "stress": relative_l2_per_geometry([p[:, 3] for p in preds], [t[:, 3] for t in truths]).tolist(),
            "peak_stress": peak}


def run_config(path: Path, epochs: int, device: str) -> dict:
    """Everything apart from the model and the seed that a score depends on. The dataset is identified by its content,
    which includes the split."""
    return {"dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "nodes": NODES, "scale": SCALE,
            "epochs": epochs, **TRAINING, "device": device, "torch": torch.__version__}


def cached(record: Path, config: dict, model: str, seed: int) -> dict | None:
    """The result in ``record`` if it belongs to this model, seed and configuration, else ``None``."""
    if not record.exists():
        return None
    result = json.loads(record.read_text(encoding="utf-8"))
    same = (result.get("model"), result.get("seed"), result.get("config")) == (model, seed, config)
    return result if same else None


def run(spec: dict, data: FieldDataset, seed: int, config: dict) -> dict:
    """Train one row with one seed and score it on the test plates."""
    device = config["device"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = spec["build"]()
    inputs = {"uses_parts": spec["uses_parts"], "uses_extra": spec["uses_extra"]}
    history = train_field_model(model, data, train_ids=data.splits["train"], val_ids=data.splits["val"],
                                epochs=config["epochs"], device=device, seed=seed, verbose=True, **TRAINING, **inputs)
    preds = predict_field_model(model, data, data.splits["test"], device=device, batch_size=1, **inputs)
    return {"model": spec["name"], "seed": seed, "config": config, "params_m": history["params_m"],
            "train_seconds": history["train_seconds"],
            "scores": scores(preds, [data[i] for i in data.splits["test"]])}


def table(results: list[dict]) -> str:
    """Mean over plates and seeds, with the 95 % bootstrap interval over the plates."""
    lines = ["| Model | Seeds | Parameters | Stress | Peak stress | Displacement | Training |", "|---|---|---|---|---|---|---|"]
    for name in dict.fromkeys(r["model"] for r in results):
        runs = [r for r in results if r["model"] == name]
        cells = []
        for key in ("stress", "peak_stress", "displacement"):
            plates = np.array([r["scores"][key] for r in runs]).mean(0)
            lo, hi = bootstrap_ci(plates, rng=np.random.default_rng(0))
            cells.append(f"{plates.mean():.3f} [{lo:.3f}, {hi:.3f}]")
        seconds = np.mean([r["train_seconds"] for r in runs])
        lines.append(f"| `{name}` | {len(runs)} | {runs[0]['params_m']:.2f} M | {' | '.join(cells)} | {seconds:.0f} s |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="holds the dataset and the result files")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--designs", type=int, default=500, help="fewer only to try the script")
    parser.add_argument("--parallel", type=int, default=4, help="processes of the simulation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    path = args.folder / "perforated_plates.npz"
    if not path.exists():
        build_perforated_plate_dataset(args.designs, str(args.folder), parallel=args.parallel)
    data = subsample_nodes(FieldDataset.load(str(path)), NODES)               # a dataset that kept its full meshes
    if len(data.samples) != args.designs:
        raise SystemExit(f"{path} holds {len(data.samples)} plates, not {args.designs}: use another folder")
    specs = resolve(args.models, in_dim=3, out_dim=4, extra_dim=data.samples[0].extra.shape[-1], scale=SCALE)
    for spec in specs:
        spec["build"]()                                                       # a missing dependency shows up now

    config = run_config(path, args.epochs, args.device)
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    results = []
    for seed in args.seeds:                                                   # every model once before any one twice
        for spec in specs:
            record = args.folder / "results" / f"{spec['name']}__seed{seed}__{key}.json"
            result = cached(record, config, spec["name"], seed)
            if result is None:
                print(f"{spec['name']}, seed {seed}", flush=True)
                result = run(spec, data, seed, config)
                record.parent.mkdir(parents=True, exist_ok=True)
                record.write_text(json.dumps(result), encoding="utf-8")
            results.append(result)
    print(table(results))


if __name__ == "__main__":
    main()
