"""Native Julia Lux affine baseline for engineering surrogate comparisons."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .runtime import JuliaNotAvailable

SHIPPED_PROJECT = Path(__file__).with_name("LuxProject.toml")
_SCRIPT = Path(__file__).with_name("lux_linear.jl")


def fit_lux_affine(
    project,
    train_x,
    train_y,
    holdout_x,
    holdout_y,
    *,
    train_ids,
    holdout_ids,
    executable="julia",
    timeout=300.0,
):
    """Fit native Julia QR least squares and evaluate an actual Lux.Dense layer.

    Inputs/outputs [case, feature]. This is a linear baseline, not deep learning
    or a solver. Group IDs denote independent physical cases. No automatic
    package install or fallback. Returns numeric weights for portable inference.
    """
    arrays = [np.asarray(a) for a in (train_x, train_y, holdout_x, holdout_y)]
    if any(not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a) for a in arrays):
        raise ValueError("real numeric arrays required")
    x, y, h, z = (a.astype(float) for a in arrays)
    if any(a.ndim != 2 or not a.size or not np.isfinite(a).all() for a in (x, y, h, z)):
        raise ValueError("finite nonempty 2D [case, feature] arrays required")
    if (
        len(x) != len(y)
        or len(h) != len(z)
        or x.shape[1] != h.shape[1]
        or y.shape[1] != z.shape[1]
    ):
        raise ValueError("case count or feature mismatch")
    ids, hid = tuple(train_ids), tuple(holdout_ids)
    if (
        len(ids) != len(x)
        or len(hid) != len(h)
        or any(not isinstance(i, str) or not i.strip() for i in ids + hid)
    ):
        raise ValueError("one nonempty physical group ID per case required")
    if set(ids) & set(hid) or any(np.array_equal(a, b) for a in x for b in h):
        raise ValueError("train/holdout group or exact-input leakage")
    if np.linalg.matrix_rank(np.column_stack([x, np.ones(len(x))])) < x.shape[1] + 1:
        raise ValueError("rank deficient affine design")
    exe = shutil.which(executable)
    project = Path(project).resolve()
    if exe is None or not (project / "Project.toml").is_file():
        raise JuliaNotAvailable(
            "Native Julia Lux project unavailable.",
            fix="Install Julia and instantiate the optional LuxProject.toml.",
        )
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("positive finite timeout required")
    with tempfile.TemporaryDirectory(prefix="pinneapple-lux-") as tmp:
        path = Path(tmp)
        for name, data in (("train_x", x), ("train_y", y), ("holdout_x", h)):
            np.savetxt(path / (name + ".txt"), data, fmt="%.17g")
        cmd = [
            exe,
            "--startup-file=no",
            "--history-file=no",
            f"--project={project}",
            str(_SCRIPT),
            tmp,
        ]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=dict(os.environ, JULIA_LOAD_PATH=os.pathsep.join(("@", "@stdlib"))),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise JuliaNotAvailable(
                "Native Julia Lux execution unavailable.",
                fix="Verify executable, environment and timeout.",
            ) from exc
        if result.returncode != 0:
            if (
                "not found in current path" in result.stderr
                or "does not seem to be installed" in result.stderr
            ):
                raise JuliaNotAvailable(
                    "Lux not installed in selected Julia project.",
                    fix="Instantiate LuxProject.toml in that project.",
                )
            raise RuntimeError("Native Julia Lux failed: " + result.stderr[-2000:])
        train, pred, coef = (
            np.loadtxt(path / (name + ".txt"), ndmin=2)
            for name in ("train_prediction", "holdout_prediction", "coef")
        )
    if (
        train.shape != y.shape
        or pred.shape != z.shape
        or coef.shape != (x.shape[1] + 1, y.shape[1])
        or not all(np.isfinite(a).all() for a in (train, pred, coef))
    ):
        raise RuntimeError("invalid native Julia Lux output")
    return dict(
        weights=coef[:-1].T,
        bias=coef[-1],
        prediction=pred,
        diagnostics=dict(
            backend="Lux.Dense + native Julia QR",
            julia_version="1.10.10",
            lux_version="1.4.2",
            train_rmse=float(np.sqrt(np.mean((train - y) ** 2))),
            holdout_rmse=float(np.sqrt(np.mean((pred - z) ** 2))),
            mean_baseline_rmse=float(np.sqrt(np.mean((z - y.mean(axis=0)) ** 2))),
            train_groups=len(set(ids)),
            holdout_groups=len(set(hid)),
            scope="affine research baseline, not physical qualification",
        ),
    )
