"""Opt-in native Lux two-layer surrogate with independently evaluated holdout."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .runtime import JuliaNotAvailable

SHIPPED_PROJECT = Path(__file__).with_name("LuxNonlinearProject.toml")
_SCRIPT = Path(__file__).with_name("lux_nonlinear.jl")


def fit_lux_mlp(
    project,
    train_x,
    train_y,
    holdout_x,
    holdout_y,
    *,
    train_ids,
    holdout_ids,
    width=8,
    steps=1000,
    seed=0,
    lr=0.01,
    executable="julia",
    timeout=300.0,
):
    """Fit all weights of an actual Lux tanh MLP using ForwardDiff and Adam.

    Finite [case,feature] arrays, grouped lockbox and train-only scaling.
    Numerical arguments only; no runtime installation, no silent fallback.
    Small CPU research models, no industrial qualification.
    """
    arrays = [np.asarray(a) for a in (train_x, train_y, holdout_x, holdout_y)]
    if any(not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a) for a in arrays):
        raise ValueError("real numeric arrays required")
    x, y, h, z = (a.astype(float) for a in arrays)
    if any(a.ndim != 2 or not a.size or not np.isfinite(a).all() for a in (x, y, h, z)):
        raise ValueError("finite 2D [case,feature] arrays required")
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
        raise ValueError("train/holdout group or input leakage")
    for a, low, high in ((width, 2, 32), (steps, 1, 10000), (seed, 0, 2**31 - 1)):
        if (
            isinstance(a, bool)
            or not isinstance(a, (int, np.integer))
            or not low <= a <= high
        ):
            raise ValueError("invalid training width, steps or seed")
    if not np.isfinite([lr, timeout]).all() or min(lr, timeout) <= 0:
        raise ValueError("positive finite LR and timeout required")
    if (x.shape[1] + y.shape[1] + 1) * width + y.shape[1] > 1024:
        raise ValueError("native CPU adapter limited to 1024 model parameters")
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xs, ys = x.std(axis=0), y.std(axis=0)
    xs = np.where(xs > 0, xs, 1.0)
    ys = np.where(ys > 0, ys, 1.0)
    xn, yn, hn = (x - xm) / xs, (y - ym) / ys, (h - xm) / xs
    if not all(np.isfinite(a).all() for a in (xn, yn, hn)):
        raise ValueError("invalid scaled training values")
    exe = shutil.which(executable)
    project = Path(project).resolve()
    if exe is None or not (project / "Project.toml").is_file():
        raise JuliaNotAvailable(
            "Native Julia Lux MLP project unavailable.",
            fix="Install Julia and instantiate LuxNonlinearProject.toml.",
        )
    with tempfile.TemporaryDirectory(prefix="pinneapple-lux-mlp-") as tmp:
        path = Path(tmp)
        for name, data in (
            ("x", xn),
            ("y", yn),
            ("held", hn),
            ("config", np.array([width, steps, seed, lr])),
        ):
            np.savetxt(path / (name + ".txt"), data, fmt="%.17g")
        command = [
            exe,
            "--startup-file=no",
            "--history-file=no",
            f"--project={project}",
            str(_SCRIPT),
            tmp,
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=dict(os.environ, JULIA_LOAD_PATH=os.pathsep.join(("@", "@stdlib"))),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise JuliaNotAvailable(
                "Native Julia nonlinear execution unavailable.",
                fix="Check Julia executable and timeout.",
            ) from exc
        if completed.returncode:
            if (
                "not found in current path" in completed.stderr
                or "does not seem to be installed" in completed.stderr
            ):
                raise JuliaNotAvailable(
                    "Native Lux dependencies missing.",
                    fix="Instantiate LuxNonlinearProject.toml.",
                )
            raise RuntimeError("Native Lux failed: " + completed.stderr[-2000:])
        train, pred, theta, losses = (
            np.loadtxt(path / (name + ".txt"), ndmin=2)
            for name in ("train", "holdout", "parameters", "losses")
        )
    train, pred = train * ys + ym, pred * ys + ym
    count = (x.shape[1] + y.shape[1] + 1) * width + y.shape[1]
    if (
        train.shape != y.shape
        or pred.shape != z.shape
        or theta.size != count
        or losses.size != 2
        or not all(np.isfinite(a).all() for a in (train, pred, theta, losses))
    ):
        raise RuntimeError("native model returned invalid results")
    # Independent affine baseline fitted on train only, never selects hyperparameters.
    coefficient = np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), y, rcond=None)[
        0
    ]
    affine = np.column_stack([h, np.ones(len(h))]) @ coefficient
    return dict(
        prediction=pred,
        parameters=theta.ravel(),
        width=width,
        input_features=x.shape[1],
        output_features=y.shape[1],
        scaling=dict(x_mean=xm, x_std=xs, y_mean=ym, y_std=ys),
        diagnostics=dict(
            backend="Lux.Dense tanh MLP / ForwardDiff / Optimisers.Adam",
            julia_version="1.10.10",
            lux_version="1.4.2",
            steps=steps,
            seed=seed,
            initial_scaled_loss=float(losses.ravel()[0]),
            final_scaled_loss=float(losses.ravel()[1]),
            train_rmse=float(np.sqrt(np.mean((train - y) ** 2))),
            holdout_rmse=float(np.sqrt(np.mean((pred - z) ** 2))),
            affine_baseline_rmse=float(np.sqrt(np.mean((affine - z) ** 2))),
            train_groups=len(set(ids)),
            holdout_groups=len(set(hid)),
            scope="research surrogate, non-industrial qualification",
        ),
    )
