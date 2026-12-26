"""Native Julia SpectralConv for a periodic homogeneous Darcy reference problem.

No copied Frontier code, no package installation, and no claims about reservoir
scale multiphase flow. All fields are dimensionless on [0,2*pi), uniform grid.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .runtime import JuliaNotAvailable

SHIPPED_PROJECT = Path(__file__).with_name("NeuralOperatorsProject.toml")
_SCRIPT = Path(__file__).with_name("neuraloperators_darcy.jl")


def _darcy_source(pressure, mobility):
    n = pressure.shape[1]
    k = np.fft.rfftfreq(n, d=1 / n)
    return np.fft.irfft(np.fft.rfft(pressure, axis=1) * (mobility * k * k), n=n, axis=1)


def _relative(error, reference):
    return float(np.linalg.norm(error) / max(np.linalg.norm(reference), 1e-14))


def fit_periodic_darcy_operator(
    project,
    train_source,
    train_pressure,
    holdout_source,
    holdout_pressure,
    *,
    train_ids,
    holdout_ids,
    mobility=1.0,
    modes=4,
    steps=500,
    lr=0.03,
    seed=123,
    executable="julia",
    timeout=600.0,
):
    """Train native NeuralOperators.SpectralConv, one learned complex weight/mode.

    The problem is -mobility*p''=f on a periodic uniform grid, with zero-mean
    source and fixed zero-mean pressure gauge. Inputs are [independent case, x].
    Training labels must pass spectral conservation and retained mode checks.
    Held-out labels are audited independently and never used for fitting/scaling.
    """
    data = [
        np.asarray(a)
        for a in (train_source, train_pressure, holdout_source, holdout_pressure)
    ]
    if any(not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a) for a in data):
        raise ValueError("real numeric arrays required")
    x, y, h, z = (a.astype(float) for a in data)
    if any(a.ndim != 2 or not a.size or not np.isfinite(a).all() for a in (x, y, h, z)):
        raise ValueError("finite 2D case/grid arrays required")
    if (
        x.shape != y.shape
        or h.shape != z.shape
        or x.shape[1] != h.shape[1]
        or not 16 <= x.shape[1] <= 256
    ):
        raise ValueError("paired arrays must share a grid of 16–256 points")
    ids, hid = tuple(train_ids), tuple(holdout_ids)
    if (
        len(ids) != len(x)
        or len(hid) != len(h)
        or any(not isinstance(i, str) or not i.strip() for i in ids + hid)
    ):
        raise ValueError("one nonempty group ID per case required")
    if set(ids) & set(hid) or any(np.array_equal(a, b) for a in x for b in h):
        raise ValueError("train/holdout group or exact-input leakage")
    for a, low, high in (
        (modes, 2, x.shape[1] // 2),
        (steps, 1, 10000),
        (seed, 0, 2**31 - 1),
    ):
        if (
            isinstance(a, bool)
            or not isinstance(a, (int, np.integer))
            or not low <= a <= high
        ):
            raise ValueError("invalid modes, steps or seed")
    if (
        not np.isfinite([mobility, lr, timeout]).all()
        or min(mobility, lr, timeout) <= 0
    ):
        raise ValueError("mobility, LR and timeout must be finite and positive")
    for source, pressure in ((x, y), (h, z)):
        if (
            np.max(np.abs(source.mean(axis=1))) > 1e-8
            or np.max(np.abs(pressure.mean(axis=1))) > 1e-8
        ):
            raise ValueError("periodic Darcy source and gauge must have zero means")
        if _relative(_darcy_source(pressure, mobility) - source, source) > 1e-7:
            raise ValueError(
                "Darcy source/pressure labels fail analytical spectral balance"
            )
        spectrum = np.fft.rfft(source, axis=1)
        if _relative(spectrum[:, modes:], spectrum) > 1e-8:
            raise ValueError("input energy exists outside the retained Fourier modes")
    exe = shutil.which(executable)
    project = Path(project).resolve()
    if exe is None or not (project / "Project.toml").is_file():
        raise JuliaNotAvailable(
            "Native NeuralOperators Julia environment unavailable.",
            fix="Install Julia and instantiate NeuralOperatorsProject.toml.",
        )
    with tempfile.TemporaryDirectory(prefix="pinneapple-julia-neuraloperator-") as tmp:
        path = Path(tmp)
        for name, value in (
            ("source", x),
            ("pressure", y),
            ("held_source", h),
            ("config", np.array([modes, steps, seed, lr])),
        ):
            np.savetxt(path / (name + ".txt"), value, fmt="%.17g")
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
                "Native NeuralOperators execution unavailable.",
                fix="Check Julia executable, environment and timeout.",
            ) from exc
        if result.returncode:
            if (
                "not found in current path" in result.stderr
                or "does not seem to be installed" in result.stderr
            ):
                raise JuliaNotAvailable(
                    "Native NeuralOperators dependencies missing.",
                    fix="Instantiate NeuralOperatorsProject.toml.",
                )
            raise RuntimeError(
                "Native NeuralOperators failure: " + result.stderr[-3000:]
            )
        train, pred, wr, wi, losses = (
            np.loadtxt(path / (name + ".txt"), ndmin=2)
            for name in ("train", "holdout", "weight_real", "weight_imag", "losses")
        )
    if (
        train.shape != y.shape
        or pred.shape != z.shape
        or wr.size != modes
        or wi.size != modes
        or losses.size != 2
        or not all(np.isfinite(a).all() for a in (train, pred, wr, wi, losses))
    ):
        raise RuntimeError("invalid native NeuralOperators outputs")
    baseline = float(np.sum(x * y) / max(np.sum(x * x), 1e-14)) * h
    residual = _darcy_source(pred, mobility) - h
    return dict(
        prediction=pred,
        reference=z,
        weight_real=wr.ravel(),
        weight_imag=wi.ravel(),
        diagnostics=dict(
            backend="NeuralOperators.SpectralConv / Lux / Zygote",
            julia_version="1.10.10",
            native_version="0.7.6",
            modes=modes,
            steps=steps,
            seed=seed,
            initial_loss=float(losses.ravel()[0]),
            final_loss=float(losses.ravel()[1]),
            holdout_relative_l2=_relative(pred - z, z),
            pointwise_linear_baseline_relative_l2=_relative(baseline - z, z),
            holdout_darcy_balance_relative_l2=_relative(residual, h),
            pressure_gauge_max_abs=float(np.max(np.abs(pred.mean(axis=1)))),
            train_groups=len(set(ids)),
            holdout_groups=len(set(hid)),
            scope="periodic homogeneous dimensionless manufactured Darcy problem, not reservoir qualification",
        ),
    )


def manufactured_periodic_darcy(*, n=32, cases=32, seed=123, mobility=1.0):
    """Independent analytical source/pressure cases with retained modes 1–3."""
    if isinstance(n, bool) or not isinstance(n, int) or not 16 <= n <= 256:
        raise ValueError("grid must be 16–256 points")
    if isinstance(cases, bool) or not isinstance(cases, int) or not 2 <= cases <= 1024:
        raise ValueError("cases must be 2–1024")
    if not np.isfinite(mobility) or mobility <= 0:
        raise ValueError("mobility must be positive and finite")
    rng = np.random.default_rng(seed)
    axis = 2 * np.pi * np.arange(n) / n
    source = np.zeros((cases, n))
    pressure = np.zeros_like(source)
    for k in (1, 2, 3):
        a, b = rng.normal(size=(2, cases, 1))
        term = a * np.sin(k * axis) + b * np.cos(k * axis)
        source += term
        pressure += term / (mobility * k * k)
    return source, pressure
