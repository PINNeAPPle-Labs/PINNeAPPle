"""Civil electronic board thickness-averaged anisotropic transient thermal reference."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class BoardConfig:
    length: float = 0.20
    width: float = 0.15
    thickness: float = 0.0016
    kx: float = 3.0
    ky: float = 1.5
    capacity: float = 1.7e6
    htop: float = 8.0
    hbottom: float = 5.0
    power_a: float = 1.8
    power_b: float = 1.4
    ambient: float = 300.0
    duration: float = 180.0
    nx: int = 32
    ny: int = 24
    steps: int = 90
    mode: str = "workload"

    def __post_init__(self):
        if (
            not np.isfinite(
                [
                    self.length,
                    self.width,
                    self.thickness,
                    self.kx,
                    self.ky,
                    self.capacity,
                    self.htop,
                    self.hbottom,
                    self.power_a,
                    self.power_b,
                    self.ambient,
                    self.duration,
                ]
            ).all()
            or not (
                0.12 <= self.length <= 0.30
                and 0.10 <= self.width <= 0.25
                and 0.001 <= self.thickness <= 0.004
                and 0.3 <= self.kx <= 12
                and 0.3 <= self.ky <= 12
                and 1e6 <= self.capacity <= 3e6
                and 0 <= self.htop <= 30
                and 0 <= self.hbottom <= 30
                and 0 <= self.power_a <= 5
                and 0 <= self.power_b <= 5
                and 280 <= self.ambient <= 320
                and 30 <= self.duration <= 300
            )
            or self.mode not in ("workload", "uniform", "cosine")
            or not all(isinstance(v, int) and 4 <= v <= 600 for v in (self.nx, self.ny, self.steps))
            or self.steps % 3 != 0
        ):
            raise ValueError("Invalid civilian thermal sheet")


def coordinates(c):
    xe = np.linspace(0, c.length, c.nx + 1)
    ye = np.linspace(0, c.width, c.ny + 1)
    return xe, ye, np.meshgrid((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, indexing="xy")


def fractions(c, xe, ye):
    # Prescribed rectangular footprints; exact positive intersection areas.
    areas = []
    for x0, x1, y0, y1 in ((0.15, 0.37, 0.22, 0.48), (0.61, 0.84, 0.55, 0.8)):
        ox = np.maximum(0.0, np.minimum(xe[1:], x1 * c.length) - np.maximum(xe[:-1], x0 * c.length))
        oy = np.maximum(0.0, np.minimum(ye[1:], y1 * c.width) - np.maximum(ye[:-1], y0 * c.width))
        areas.append(oy[:, None] * ox[None, :] / ((x1 - x0) * c.length * (y1 - y0) * c.width))
    return np.asarray(areas)


def assemble(c):
    xe, ye, (x, y) = coordinates(c)
    dx = c.length / c.nx
    dy = c.width / c.ny
    area = dx * dy
    cap = c.capacity * c.thickness * area
    ids = np.arange(c.nx * c.ny).reshape(c.ny, c.nx)
    u = np.r_[ids[:, :-1].ravel(), ids[:-1, :].ravel()]
    v = np.r_[ids[:, 1:].ravel(), ids[1:, :].ravel()]
    g = np.r_[
        np.full(c.ny * (c.nx - 1), c.kx * c.thickness * dy / dx),
        np.full((c.ny - 1) * c.nx, c.ky * c.thickness * dx / dy),
    ]
    K = coo_matrix(
        (np.r_[g, g, -g, -g], (np.r_[u, v, u, v], np.r_[u, v, v, u])), shape=(ids.size, ids.size)
    ).tocsr()
    film = (c.htop + c.hbottom) * area
    fs = fractions(c, xe, ye)
    init = np.zeros_like(x)
    if c.mode == "cosine":
        init = 2.0 + np.cos(np.pi * x / c.length) * np.cos(np.pi * y / c.width)
    return xe, ye, x, y, cap, film, K, fs, init


def input_at(c, i, fs):
    if c.mode == "cosine":
        return np.zeros_like(fs[0])
    if c.mode == "uniform":
        return np.full_like(fs[0], c.power_a / (c.nx * c.ny))
    if i <= c.steps // 3:
        return c.power_a * fs[0] + 0.25 * c.power_b * fs[1]
    if i <= 2 * c.steps // 3:
        return 0.25 * c.power_a * fs[0] + c.power_b * fs[1]
    return np.zeros_like(fs[0])


def solve(c):
    xe, ye, x, y, cap, film, K, fs, init = assemble(c)
    dt = c.duration / c.steps
    A = K + diags(np.full(x.size, cap / dt + film))
    factor = splu(A.tocsc())
    hist = [init.copy()]
    powers = [np.zeros_like(init)]
    old = init.ravel()
    for i in range(1, c.steps + 1):
        power = input_at(c, i, fs)
        new = factor.solve(cap / dt * old + power.ravel())
        hist.append(new.reshape(init.shape))
        powers.append(power)
        old = new
    return {
        "x_edges": xe,
        "y_edges": ye,
        "x": x,
        "y": y,
        "times": np.linspace(0, c.duration, c.steps + 1),
        "source_fractions": fs,
        "input_w": np.array(powers),
        "temperature_rise_k": np.array(hist),
    }


def targets(r):
    T = r["temperature_rise_k"]
    n = len(T) - 1
    return np.stack((T.max(axis=0), T[2 * n // 3], T[-1]), axis=-1)


def audit(c, r):
    xe, ye, x, y, cap, film, K, fs, init = assemble(c)
    dt = c.duration / c.steps
    T = r["temperature_rise_k"]
    P = r["input_w"]
    for k, v in (
        ("x_edges", xe),
        ("y_edges", ye),
        ("x", x),
        ("y", y),
        ("times", np.linspace(0, c.duration, c.steps + 1)),
        ("source_fractions", fs),
    ):
        if not np.array_equal(r[k], v):
            raise ValueError(f"Archived thermal sheet {k} mismatch")
    if (
        T.shape != (c.steps + 1, c.ny, c.nx)
        or P.shape != T.shape
        or not np.isfinite(T).all()
        or not np.array_equal(T[0], init)
    ):
        raise ValueError("Invalid native transient history")
    # Independent local conservative flux ledger reconstructed from differences.
    dx = c.length / c.nx
    dy = c.width / c.ny
    gx = c.kx * c.thickness * dy / dx
    gy = c.ky * c.thickness * dx / dy
    worst = 0.0
    energy = 0.0
    input_total = 0.0
    film_total = 0.0
    for i in range(1, c.steps + 1):
        src = input_at(c, i, fs)
        if not np.array_equal(P[i], src):
            raise ValueError("Archived source history mismatch")
        v = T[i]
        flux = np.zeros_like(v)
        fx = gx * np.diff(v, axis=1)
        fy = gy * np.diff(v, axis=0)
        flux[:, :-1] -= fx
        flux[:, 1:] += fx
        flux[:-1] -= fy
        flux[1:] += fy
        storage = cap * (v - T[i - 1]) / dt
        lhs = storage + flux + film * v
        worst = max(
            worst,
            float(
                np.linalg.norm(lhs - src)
                / max(np.linalg.norm(src), np.linalg.norm(storage), np.linalg.norm(film * v), 1e-12)
            ),
        )
        energy += float(np.sum(storage + film * v - src)) * dt
        input_total += float(src.sum()) * dt
        film_total += float((film * v).sum()) * dt
    d = {
        "local_energy_relative": worst,
        "global_energy_relative": abs(energy)
        / max(abs(input_total), abs(film_total), abs(cap * T[0].sum()), 1.0),
        "source_fraction_relative": float(np.max(abs(fs.sum(axis=(1, 2)) - 1))),
        "temperature_lower_violation": max(0.0, float(-T.min())),
        "peak_rise_k": float(T.max()),
        "final_mean_rise_k": float(T[-1].mean()),
        "switch_peak_rise_k": float(T[2 * c.steps // 3].max()),
        "final_peak_rise_k": float(T[-1].max()),
        "input_j": input_total,
        "film_j": film_total,
        "storage_change_j": float(cap * (T[-1].sum() - T[0].sum())),
    }
    t = r["times"]
    cv = c.capacity * c.thickness
    h = c.htop + c.hbottom
    if c.mode == "uniform":
        q = c.power_a / (c.length * c.width)
        exact = q / h * (1 - np.exp(-h * t / cv)) if h else q * t / cv
        d["analytic_relative_l2"] = float(
            np.linalg.norm(T - exact[:, None, None])
            / max(np.sqrt(x.size) * np.linalg.norm(exact), 1e-12)
        )
    if c.mode == "cosine":
        k_cont = (
            c.kx * c.thickness * (np.pi / c.length) ** 2
            + c.ky * c.thickness * (np.pi / c.width) ** 2
            + h
        ) / cv
        k_disc = (
            c.kx * c.thickness * 4 * np.sin(np.pi / (2 * c.nx)) ** 2 / dx**2
            + c.ky * c.thickness * 4 * np.sin(np.pi / (2 * c.ny)) ** 2 / dy**2
            + h
        ) / cv
        mode = np.cos(np.pi * x / c.length) * np.cos(np.pi * y / c.width)
        exact = 2 * np.exp(-h * t[:, None, None] / cv) + np.exp(-k_cont * t[:, None, None]) * mode
        discrete = (
            2 * (1 + h * dt / cv) ** (-np.arange(len(t))[:, None, None])
            + (1 + k_disc * dt) ** (-np.arange(len(t))[:, None, None]) * mode
        )
        d["analytic_relative_l2"] = float(np.linalg.norm(T - exact) / np.linalg.norm(exact))
        d["discrete_mode_relative_l2"] = float(
            np.linalg.norm(T - discrete) / np.linalg.norm(discrete)
        )
        # Compare final mode amplitudes to independent exact semidiscrete and continuum decay.
        a = float(np.sum(T[-1] * mode) / np.sum(mode**2))
        d["time_mode_abs_error"] = abs(a - np.exp(-k_disc * c.duration))
        d["space_mode_abs_error"] = abs(np.exp(-k_disc * c.duration) - np.exp(-k_cont * c.duration))
    return d
