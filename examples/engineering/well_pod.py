"""Reconstruct held-out 3W sensor windows using a SimulAI POD basis."""
import argparse

import numpy as np

from pinneapple_tools.physics_workflows.engineering import fit_pod
from pinneapple_tools.physics_workflows.field_data import windows_3w


def evaluate(path, rank=8):
    windows = windows_3w(path, sensors=["P-TPT", "T-TPT"], length=60, stride=60)
    samples = np.asarray([x for _, x, _ in windows])
    split = int(len(samples) * 0.8)
    if split <= rank or split == len(samples):
        raise ValueError("Too few complete labeled windows")
    train, test = samples[:split], samples[split:]
    mean = train.mean(axis=(0, 1))
    scale = train.std(axis=(0, 1))
    if np.any(scale == 0):
        raise ValueError("Constant training sensor")
    basis = fit_pod((train - mean) / scale, rank)
    predicted = basis.decode(basis.encode((test - mean) / scale)) * scale + mean
    rmse = np.sqrt(np.mean((predicted - test)**2, axis=(0, 1)))
    return {"train_windows": split, "test_windows": len(test), "rank": rank,
            "rmse_P-TPT": float(rmse[0]), "rmse_T-TPT": float(rmse[1])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet")
    print(evaluate(parser.parse_args().parquet))
