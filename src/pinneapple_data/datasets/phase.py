"""Optional PHASE-MHD bridge. Only subprocesses need the upstream environment."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .operator import OperatorDataset


def trajectories(path):
    """Memory-map PHASE N,T,X,Y,C data as a read-only N,C,T,X,Y view."""
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(data, np.ndarray):
        data.close()
        raise ValueError("Expected a PHASE .npy file")
    if (data.ndim != 5 or min(data.shape) < 1 or data.shape[-1] not in (3, 4)
            or data.dtype.kind != "f"):
        raise ValueError("Expected floating N,T,X,Y,3 or N,T,X,Y,4 trajectories")
    return np.moveaxis(data, -1, 1)


def from_phase(path, field, *, samples=None, license=""):
    """Select one field and flatten X,Y in C order for OperatorDataset."""
    data = trajectories(path)
    names = ("ux", "uy", "A") if data.shape[1] == 3 else ("ux", "uy", "Bx", "By")
    channel = names.index(field)
    indices = np.arange(len(data)) if samples is None else np.asarray(list(samples))
    if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
            or indices.min() < 0 or indices.max() >= len(data)
            or len(np.unique(indices)) != len(indices)):
        raise ValueError("Expected unique in-range trajectory indices")
    values = data[:, channel] if samples is None else data[indices, channel]
    if any(not np.isfinite(row).all() for row in values):
        raise ValueError("Non-finite field")
    targets = values.reshape(len(indices), data.shape[2], -1)
    return OperatorDataset(ic=targets[:, 0], targets=targets, field=field,
                           ids=tuple(map(str, indices)), source=str(path), license=license)


class Phase:
    """Run official scripts in a trusted PHASE checkout with a separate Python."""

    def __init__(self, root, *, python=sys.executable, env=None):
        self.root = Path(root).resolve(strict=True)
        self.python = str(python)
        self.env = {key: str(value) for key, value in (env or {}).items()}

    def _run(self, script, config, *args):
        config = (self.root / config).resolve(strict=True)
        subprocess.run([self.python, f"scripts/{script}.py", "--config", str(config), *args],
                       cwd=self.root, env={**os.environ, **self.env}, check=True)

    def train(self, config, *, stage="phase", resume=None):
        """Train scOT or residual diffusion after upstream data preparation."""
        if stage not in ("scot", "phase"):
            raise ValueError("stage must be scot or phase")
        args = []
        if resume is not None:
            if stage != "phase":
                raise ValueError("Resume is supported here only for residual diffusion")
            args = ["--resume-checkpoint", str(Path(resume).resolve(strict=True))]
        self._run("train_scot" if stage == "scot" else "train_dino", config, *args)

    def evaluate(self, config, checkpoint, *, problem, re, output, device="auto"):
        """Run held-out evaluation into a fresh directory and return its JSON report."""
        if problem not in ("kh", "turbulence") or device not in ("cpu", "cuda", "auto"):
            raise ValueError("Invalid problem or device")
        if not math.isfinite(float(re)) or float(re) <= 0:
            raise ValueError("Re must be finite and positive")
        checkpoint = Path(checkpoint).resolve(strict=True)
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=False)
        self._run("evaluate_error", config, "--checkpoint", str(checkpoint),
                  "--problem", problem, "--re", str(re), "--output-dir", str(output),
                  "--device", device)
        return json.loads((output / "evaluate_error.json").read_text(encoding="utf-8"))
