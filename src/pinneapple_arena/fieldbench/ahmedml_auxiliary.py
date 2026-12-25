"""Auxiliary AhmedML aggregate-force regression on the immutable public split.

This is NOT the FluidsBench native field score. It predicts two published
CSV coefficients directly, using geometry-only aggregate inputs. The source
is CC BY-SA 4.0; original data/weights are retained separately, not embedded
in the Apache-licensed code. Do not substitute this for complete field
inference, force reconstruction or official submission.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .ahmedml_preflight import (
    SOURCE_LICENSE,
    SOURCE_REVISION,
    SPLIT_BLOBS,
    read_bound_json,
    sha256_file,
    validate_source_split,
)

SOURCE_HASHES = {
    "force_mom_all.csv": "4ea2da40e5003e60cb16300155092641dac16c8b4be82ddf44d87db5bd062ee6",
    "geo_parameters_all.csv": "b4ebb961d4d78e797983684657a76c99cc2df25d60e6010db840e9b7a9cbaf9a",
    "splits/manifest.json": "e7ea57437f4197dca9a9de67cad7d383aa3f7b7905771ac91522099a50f53c70",
    "LICENSE.txt": "28a9529c7d0bb4dc51f4bf5c116a3d16ef247a052f7591466768ddf563fd1cf5",
    "run_500/geo_parameters_500.csv": "a38fd86173f673b31a66a0fde3a1c6d9eb1e2f92b819fc67f9a941e66d59734d",
}
INPUTS = (
    "body-length",
    "body-height",
    "body-width",
    "front-arc-diameter",
    "slant-angle-length",
    "slant-angle-height",
    "slant-surface-length",
    "slant-angle-degrees",
)
TARGETS = ("cd", "cl")
INPUT_UNITS = ("mm", "mm", "mm", "mm", "mm", "mm", "mm", "deg")
SEED = 9817
EPOCHS = 80
WIDTH = 64
BATCH = 32
TOLERANCE = 0.2


def _table(path, columns, *, run=True):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        if tuple(reader.fieldnames or ()) != (("run",) + columns if run else columns):
            raise ValueError(f"unexpected source columns: {path.name}")
        rows = {}
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("missing/extra CSV value")
            n = int(row["run"]) if run else 500
            if n in rows or not 1 <= n <= 500:
                raise ValueError("duplicate/invalid case ID")
            vals = np.array([float(row[k]) for k in columns])
            if not np.isfinite(vals).all():
                raise ValueError("nonfinite published value")
            rows[n] = vals
    return rows


def load_auxiliary(source_root, contract_root, split_id="full"):
    root = Path(source_root)
    for rel, expected in SOURCE_HASHES.items():
        path = root / rel
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(root.resolve())
            or sha256_file(path) != expected
        ):
            raise ValueError(f"pinned auxiliary source SHA256 mismatch: {rel}")
    split = read_bound_json(Path(contract_root), f"splits/{split_id}.json", SPLIT_BLOBS[split_id])
    ids = validate_source_split(json.loads((root / "splits/manifest.json").read_text()), split)
    geom = _table(root / "geo_parameters_all.csv", INPUTS)
    forces = _table(root / "force_mom_all.csv", TARGETS)
    if set(geom) != set(range(1, 500)) or set(forces) != set(range(1, 501)):
        raise ValueError("aggregate geometry or force case coverage mismatch")
    # Exact immutable per-case file verified against official identity.
    # No imputation, guessed geometry or synthetic label for run 500.
    geom.update(_table(root / "run_500/geo_parameters_500.csv", INPUTS, run=False))
    data = {}
    for part, cases in ids.items():
        nums = [int(i[4:]) for i in cases]
        data[part] = {
            "ids": cases,
            "x": np.stack([geom[i] for i in nums]),
            "y": np.stack([forces[i] for i in nums]),
        }
    return data


def _metric(y, p):
    err = np.asarray(p) - np.asarray(y)
    den = np.sum(y * y)
    centered = np.sum((y - y.mean()) ** 2)
    if den <= 0 or centered <= 0 or not np.isfinite(p).all():
        raise ValueError("invalid scalar evaluation")
    return {
        "relative_l2": float(np.sqrt(np.sum(err * err) / den)),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "mae": float(np.mean(abs(err))),
        "r2": float(1 - np.sum(err * err) / centered),
    }


def metrics(y, p):
    return {k: _metric(y[:, i], p[:, i]) for i, k in enumerate(TARGETS)}


def train_auxiliary(source_root, contract_root, out, split_id="full"):
    """Fixed 80-epoch MLP and train-only mean/ridge, no locked selection."""
    import torch
    from torch import nn

    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult, relative_l2

    data = load_auxiliary(source_root, contract_root, split_id)
    tr, va, te = (data[k] for k in ("train", "val", "test"))
    mu = tr["x"].mean(0)
    sd = tr["x"].std(0)
    my = tr["y"].mean(0)
    sy = tr["y"].std(0)
    if np.any(sd <= 0) or np.any(sy <= 0):
        raise ValueError("degenerate training scale")
    # All scaling and ridge fit use train only.
    x = (tr["x"] - mu) / sd
    y = (tr["y"] - my) / sy
    ridge = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    model = nn.Sequential(
        nn.Linear(len(INPUTS), WIDTH),
        nn.Tanh(),
        nn.Linear(WIDTH, WIDTH),
        nn.Tanh(),
        nn.Linear(WIDTH, len(TARGETS)),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    x_tensor = torch.tensor(x, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    gen = torch.Generator().manual_seed(SEED)
    start = time.monotonic()
    losses = []
    for _ in range(EPOCHS):
        order = torch.randperm(len(x_tensor), generator=gen)
        sums = 0.0
        for ix in order.split(BATCH):
            opt.zero_grad()
            loss = (model(x_tensor[ix]) - y_tensor[ix]).square().mean()
            loss.backward()
            opt.step()
            sums += float(loss.detach()) * len(ix)
        losses.append(sums / len(x_tensor))
    duration = time.monotonic() - start
    # Final epoch predetermined; no validation/locked-driven checkpoint selection.
    model.eval()

    def predict(table):
        z = (table["x"] - mu) / sd
        with torch.no_grad():
            nn_value = model(torch.tensor(z, dtype=torch.float32)).numpy() * sy + my
        return {
            "mean": np.broadcast_to(my, nn_value.shape).copy(),
            "ridge": (z @ ridge) * sy + my,
            "mlp": nn_value,
        }

    pred_val = predict(va)
    pred_test = predict(te)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    model_file = out / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_mean": torch.tensor(mu),
            "input_std": torch.tensor(sd),
            "target_mean": torch.tensor(my),
            "target_std": torch.tensor(sy),
        },
        model_file,
    )
    np.savez_compressed(
        out / "ridge.npz", coef=ridge, input_mean=mu, input_std=sd, target_mean=my, target_std=sy
    )
    splits = {k: v["ids"] for k, v in data.items()}
    np.savez_compressed(
        out / "predictions.npz",
        validation_ids=np.array(va["ids"]),
        locked_ids=np.array(te["ids"]),
        validation_truth=va["y"],
        locked_truth=te["y"],
        **{f"validation_{k}": v for k, v in pred_val.items()},
        **{f"locked_{k}": v for k, v in pred_test.items()},
    )
    gates = []
    for i, k in enumerate(TARGETS):
        e = relative_l2(pred_test["mlp"][:, i], te["y"][:, i])
        gates.append(
            SurrogateGateResult(
                f"auxiliary.{k}.accuracy",
                e <= TOLERANCE,
                e,
                TOLERANCE,
                "Published scalar CSV coefficient agreement only.",
            ).to_dict()
        )
    for k in (
        "native_surface_force_reconstruction",
        "conservation",
        "boundary",
        "pde_residual",
        "independent_experiment",
    ):
        gates.append(
            SurrogateGateResult(
                "auxiliary." + k,
                None,
                detail="No predicted native fields or independent experiment; cannot verify physics/official field metrics.",
            ).to_dict()
        )
    result = {
        "scope": "auxiliary geometry-to-published aggregate Cd/Cl; NOT FluidsBench field score",
        "official_score": None,
        "production_approved": False,
        "source_revision": SOURCE_REVISION,
        "source_license": SOURCE_LICENSE,
        "source_hashes": SOURCE_HASHES,
        "input_names": list(INPUTS),
        "input_units": list(INPUT_UNITS),
        "target_names": list(TARGETS),
        "target_units": ["1", "1"],
        "split": split_id,
        "case_ids": splits,
        "case_counts": {k: len(v) for k, v in splits.items()},
        "missing_aggregate_geometry_recovered": "run_500 exact official per-case file, no imputation",
        "training": {
            "architecture": "PyTorch MLP 8-64-64-2 Tanh",
            "parameters": sum(p.numel() for p in model.parameters()),
            "epochs": EPOCHS,
            "seed": SEED,
            "batch": BATCH,
            "lr": 0.002,
            "seconds": duration,
            "torch": torch.__version__,
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "locked_used_for_selection": False,
        },
        "validation": {k: metrics(va["y"], v) for k, v in pred_val.items()},
        "locked": {k: metrics(te["y"], v) for k, v in pred_test.items()},
        "scalar_veriphysics_gates": gates,
        "physical_verification": "NOT_RUN",
        "status": "experimental_scalar_research_only",
        "checkpoint_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "predictions_sha256": sha256_file(out / "predictions.npz"),
        "note": "Native complete surface field force integration uses different truth for exceptional run_492; reported metrics compare published aggregate CSV only. No leaderboard submission. User-only evidence; source CC BY-SA not relicensed.",
    }
    (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", required=True)
    p.add_argument("--contract-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=sorted(SPLIT_BLOBS), default="full")
    a = p.parse_args(argv)
    print(json.dumps(train_auxiliary(a.source_root, a.contract_root, a.out, a.split), indent=2))


if __name__ == "__main__":
    main()
