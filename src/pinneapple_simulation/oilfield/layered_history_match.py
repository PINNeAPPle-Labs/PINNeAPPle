"""Synthetic 3-D layered incompressible oil/water reservoir research.

Heterogeneous anisotropic Darcy TPFA, known smooth facies/porosity, fixed
physical volume-support rate injectors/producers and monitor regions across
meshes. No gravity, capillarity, compressibility, gas, geologic calibration,
wellbore model or field qualification. Different truth/fitter meshes and a
declared truth-only structural perturbation reduce exact inverse crime.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .history_match import HistoryMatchConfig, HistoryObservations, weighted_rmse

CHANNELS = (
    "injector_overpressure_bar",
    "upper_monitor_overpressure_bar",
    "lower_monitor_overpressure_bar",
    "producer_watercut",
    "upper_monitor_sw",
    "lower_monitor_sw",
)
BOUNDS = np.log(np.array([[0.3, 0.6, 0.003], [3.0, 12.0, 0.12]]))
NOMINAL = np.log(np.array([1.0, 1.5, 0.06]))
TRUTH = np.log(np.array([1.4, 5.0, 0.025]))
NOISE = np.array([0.2, 0.2, 0.2, 0.015, 0.015, 0.015])


@dataclass(frozen=True)
class LayeredHistoryConfig(HistoryMatchConfig):
    nx: int = 8
    ny: int = 5
    nz: int = 3
    report_days: float = 3.0
    rate_m3_s: float = 0.020
    max_step_days: float = 0.25
    truth_perturbation: float = 0.0
    channel_width_fraction: float = 0.13

    def __post_init__(self):
        super().__post_init__()
        if type(self.nz) is not int or self.nz < 2 or self.nx * self.ny * self.nz > 4000:
            raise ValueError("invalid 3D cell count")
        if (
            not 0 < self.max_step_days <= self.report_days
            or not 0 <= self.truth_perturbation <= 0.2
            or not 0.06 <= self.channel_width_fraction <= 0.25
        ):
            raise ValueError("invalid time cap or heterogeneity domain")

    @property
    def dimensions_m(self):
        return self.length_m, self.width_m, self.thickness_m


def grid(c):
    return tuple(
        np.linspace(0, L, n + 1) for L, n in zip(c.dimensions_m, (c.nx, c.ny, c.nz), strict=True)
    )


def material(c, params):
    params = np.asarray(params, dtype=float)
    if (
        params.shape != (3,)
        or not np.isfinite(params).all()
        or np.any(params < BOUNDS[0] - 1e-12)
        or np.any(params > BOUNDS[1] + 1e-12)
    ):
        raise ValueError("three bounded log parameters required")
    base, contrast, vertical = np.exp(params)
    x, y, z = np.meshgrid(
        (np.arange(c.nx) + 0.5) / c.nx,
        (np.arange(c.ny) + 0.5) / c.ny,
        (np.arange(c.nz) + 0.5) / c.nz,
        indexing="ij",
    )
    channel = np.exp(
        -0.5 * ((y - 0.5 - 0.10 * np.sin(2 * np.pi * x)) / c.channel_width_fraction) ** 2
    )
    facies = channel * (0.35 + 0.65 * (0.5 + 0.5 * np.sin(2 * np.pi * z + 0.2)))
    known = 1 + 0.15 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y) + 0.10 * np.cos(2 * np.pi * z)
    perturb = 1 + c.truth_perturbation * np.sin(4 * np.pi * x + 3 * np.pi * y) * np.cos(
        3 * np.pi * z
    )
    kh = base * 1e-12 * known * perturb * (1 + (contrast - 1) * facies)
    kz = kh * vertical * (1 - 0.75 * np.exp(-0.5 * ((z - 0.5) / 0.10) ** 2))
    por = c.porosity * (
        1 + 0.12 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y) * np.cos(np.pi * z)
    )
    if por.min() <= 0 or por.max() >= 1:
        raise ValueError("porosity outside domain")
    return np.stack((kh, kh, kz), -1), por, facies


# Fixed dimensionless volume support boxes (not grid-dependent point wells).
SUPPORTS = {
    "injector": ((0.0, 0.15), (0.35, 0.65), (0.65, 1.0)),
    "producer": ((0.85, 1.0), (0.35, 0.65), (0.0, 0.40)),
    "upper_monitor": ((0.40, 0.60), (0.35, 0.65), (0.65, 0.95)),
    "lower_monitor": ((0.40, 0.60), (0.20, 0.50), (0.05, 0.35)),
}


def support_weights(c, name):
    box = SUPPORTS[name]
    norm = [np.linspace(0, 1, n + 1) for n in (c.nx, c.ny, c.nz)]
    parts = [
        np.maximum(0.0, np.minimum(edge[1:], hi) - np.maximum(edge[:-1], lo))
        for edge, (lo, hi) in zip(norm, box, strict=True)
    ]
    v = parts[0][:, None, None] * parts[1][None, :, None] * parts[2][None, None, :]
    if v.sum() <= 0:
        raise RuntimeError("empty support")
    return (v / v.sum()).ravel()


def faces_3d(c):
    shape = (c.nx, c.ny, c.nz)
    ids = np.arange(np.prod(shape)).reshape(shape)
    d = np.array(c.dimensions_m) / shape
    left = []
    right = []
    geo = []
    direction = []
    for axis in range(3):
        left_index = [slice(None)] * 3
        right_index = left_index.copy()
        left_index[axis] = slice(None, -1)
        right_index[axis] = slice(1, None)
        i, j = ids[tuple(left_index)].ravel(), ids[tuple(right_index)].ravel()
        left.append(i)
        right.append(j)
        geo.append(np.full(len(i), np.prod(d) / d[axis] ** 2))
        direction.append(np.full(len(i), axis, dtype=int))
    return tuple(np.concatenate(k) for k in (left, right, geo, direction))


def mobility(c, s):
    w = s * s / c.water_viscosity_pa_s
    o = (1 - s) ** 2 / c.oil_viscosity_pa_s
    return w + o, w / (w + o)


def pressure_3d(c, K, s, rate, faces, wi, wp):
    i, j, geo, d = faces
    lam, _ = mobility(c, s)
    ki = K[i, d] * lam[i]
    kj = K[j, d] * lam[j]
    trans = geo * 2 * ki * kj / (ki + kj)
    n = len(s)
    A = coo_matrix(
        (np.r_[trans, trans, -trans, -trans], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(n, n)
    ).tocsr()
    rhs = rate * (wi - wp)
    gauge = int(np.argmax(wp))
    mask = np.arange(n) != gauge
    p = np.zeros(n)
    p[mask] = spsolve(A[mask][:, mask], rhs[mask])
    p -= wp @ p  # physical producer-support mean gauge, independent of discretization.
    q = trans * (p[i] - p[j])
    residual = (
        np.max(
            abs(
                np.bincount(i, weights=q, minlength=n)
                - np.bincount(j, weights=q, minlength=n)
                - rhs
            )
        )
        / rate
    )
    if not np.isfinite(p).all() or np.min(p + c.reference_pressure_pa) <= 0 or residual > 1e-8:
        raise RuntimeError("3D pressure/flux closure or pressure domain failed")
    return p, q, float(residual)


@dataclass(frozen=True)
class LayeredHistoryResult:
    config: LayeredHistoryConfig
    log_params: np.ndarray
    axes_m: tuple
    permeability_m2: np.ndarray
    porosity: np.ndarray
    facies: np.ndarray
    time_s: np.ndarray
    saturation: np.ndarray
    pressure_pa: np.ndarray
    report_rate_m3_s: np.ndarray
    report_face_flux_m3_s: np.ndarray
    step_time_s: np.ndarray
    step_rate_m3_s: np.ndarray
    step_water_out_m3_s: np.ndarray
    step_saturation: np.ndarray
    step_pressure_pa: np.ndarray
    step_face_flux_m3_s: np.ndarray
    water_in_m3: np.ndarray
    water_out_m3: np.ndarray
    oil_out_m3: np.ndarray
    relative_water_residual: np.ndarray
    relative_oil_residual: np.ndarray
    max_relative_pressure_residual: float

    def diagnostics(self):
        c = self.config
        return {
            "native_cells": c.nx * c.ny * c.nz,
            "native_steps": len(self.step_rate_m3_s),
            "water_closure": float(abs(self.relative_water_residual).max()),
            "oil_closure": float(abs(self.relative_oil_residual).max()),
            "pressure_flux_closure": self.max_relative_pressure_residual,
            "injected_water_m3": float(self.water_in_m3[-1]),
            "produced_water_m3": float(self.water_out_m3[-1]),
            "produced_oil_m3": float(self.oil_out_m3[-1]),
            "final_watercut": float(observation_values(self)[-1, 3]),
            "pressure_range_pa": [float(self.pressure_pa.min()), float(self.pressure_pa.max())],
            "saturation_range": [float(self.saturation.min()), float(self.saturation.max())],
            "limitations": __doc__,
            "validated": False,
        }


def simulate_layered(config=None, log_params=NOMINAL, *, n_reports=None, record_steps=False):
    c = LayeredHistoryConfig() if config is None else config
    if not isinstance(c, LayeredHistoryConfig):
        raise TypeError("config must be LayeredHistoryConfig")
    K, por, facies = material(c, log_params)
    shape = por.shape
    k = K.reshape(-1, 3)
    n = len(k)
    pv = por.ravel() * np.prod(c.dimensions_m) / n
    nr = c.reports if n_reports is None else n_reports
    if type(nr) is not int or not 1 <= nr <= c.reports:
        raise ValueError("invalid report horizon")
    wi, wp = support_weights(c, "injector"), support_weights(c, "producer")
    faces = faces_3d(c)
    i, j, _, _ = faces
    s = np.full(n, c.initial_water)
    p, q, pres = pressure_3d(c, k, s, c.rate_schedule[0], faces, wi, wp)
    times = [0.0]
    ss = [s.copy()]
    pp = [p + c.reference_pressure_pa]
    rr = [c.rate_schedule[0]]
    qq = [q.copy()]
    st = [0.0]
    rates = []
    outs = []
    stepS = []
    stepP = []
    stepQ = []
    ci, cw, co = 0.0, 0.0, 0.0
    inj = [0.0]
    water = [0.0]
    oil = [0.0]
    duration = c.report_days * 86400
    r = c.oil_viscosity_pa_s / c.water_viscosity_pa_s
    bound = max(1.0, 0.5 * r / ((r / (1 + r)) ** 2))
    for m in range(nr):
        rate = float(c.rate_schedule[m])
        end = (m + 1) * duration
        t = m * duration
        while t < end - 1e-7:
            if len(rates) * n > 20_000_000:
                raise RuntimeError("native work budget exceeded")
            p, q, pr = pressure_3d(c, k, s, rate, faces, wi, wp)
            pres = max(pres, pr)
            _, f = mobility(c, s)
            flowout = (
                np.bincount(i, weights=np.maximum(q, 0), minlength=n)
                + np.bincount(j, weights=np.maximum(-q, 0), minlength=n)
                + rate * wp
            )
            dt = min(end - t, c.max_step_days * 86400, c.cfl / (bound * np.max(flowout / pv)))
            if record_steps:
                stepS.append(s.copy())
                stepP.append(p + c.reference_pressure_pa)
                stepQ.append(q.copy())
            qw = q * f[np.where(q >= 0, i, j)]
            net = (
                np.bincount(j, weights=qw, minlength=n)
                - np.bincount(i, weights=qw, minlength=n)
                + rate * wi
                - rate * wp * f
            )
            out = rate * (wp @ f)
            s = s + dt * net / pv
            if not np.isfinite(s).all() or s.min() < -1e-10 or s.max() > 1 + 1e-10:
                raise RuntimeError("phase bounds failed; no clipping")
            t += dt
            st.append(t)
            rates.append(rate)
            outs.append(out)
            ci += dt * rate
            cw += dt * out
            co += dt * (rate - out)
        p, q, pr = pressure_3d(c, k, s, rate, faces, wi, wp)
        pres = max(pres, pr)
        times.append(end)
        ss.append(s.copy())
        pp.append(p + c.reference_pressure_pa)
        rr.append(rate)
        qq.append(q.copy())
        inj.append(ci)
        water.append(cw)
        oil.append(co)
    ss, inj, water, oil = map(np.asarray, (ss, inj, water, oil))
    delta = (ss - ss[0]) @ pv
    scale = np.maximum(pv.sum(), inj)
    rw = (delta - inj + water) / scale
    ro = (-delta + oil) / scale
    if max(abs(rw).max(), abs(ro).max()) > 1e-9:
        raise RuntimeError("native phase balance failed")
    return LayeredHistoryResult(
        c,
        np.asarray(log_params),
        grid(c),
        K,
        por,
        facies,
        np.asarray(times),
        ss.reshape(-1, *shape),
        np.asarray(pp).reshape(-1, *shape),
        np.asarray(rr),
        np.asarray(qq),
        np.asarray(st),
        np.asarray(rates),
        np.asarray(outs),
        np.asarray(stepS).reshape(-1, n),
        np.asarray(stepP).reshape(-1, n),
        np.asarray(stepQ).reshape(-1, len(i)),
        inj,
        water,
        oil,
        rw,
        ro,
        pres,
    )


def observation_values(result):
    c = result.config
    s = result.saturation.reshape(len(result.time_s), -1)
    p = (result.pressure_pa.reshape(len(result.time_s), -1) - c.reference_pressure_pa) / 1e5
    _, f = mobility(c, s)
    wi, wp, wu, wl = (
        support_weights(c, k) for k in ("injector", "producer", "upper_monitor", "lower_monitor")
    )
    return np.column_stack((p @ wi, p @ wu, p @ wl, f @ wp, s @ wu, s @ wl))


def synthetic_observations(result, seed=17):
    d = observation_values(result)[1:]
    rng = np.random.default_rng(seed)
    return HistoryObservations(
        np.arange(1, len(d) + 1), d + rng.normal(size=d.shape) * NOISE, NOISE.copy()
    )


def fit_layered(c, calibration, *, starts=2, max_nfev=18):
    """Fit early only, explicitly truncated horizon; no future observation accepted."""
    expected = np.arange(1, c.calibration_reports + 1)
    if (
        not np.array_equal(calibration.report_indices, expected)
        or calibration.values.shape != (len(expected), len(CHANNELS))
        or calibration.sigma.shape != (len(CHANNELS),)
        or np.any(calibration.sigma <= 0)
        or not np.isfinite(calibration.values).all()
        or not np.isfinite(calibration.sigma).all()
    ):
        raise ValueError("fit accepts only calibration window")
    if (
        type(starts) is not int
        or type(max_nfev) is not int
        or not 1 <= starts <= 8
        or not 1 <= max_nfev <= 100
    ):
        raise ValueError("invalid fit budget")

    def residual(x):
        r = simulate_layered(c, x, n_reports=c.calibration_reports)
        return ((observation_values(r)[1:] - calibration.values) / calibration.sigma).ravel()

    initial = [NOMINAL.copy()]
    rng = np.random.default_rng(174)
    initial.extend(rng.uniform(BOUNDS[0] + 0.05, BOUNDS[1] - 0.05) for _ in range(starts - 1))
    fits = [
        least_squares(
            residual,
            x,
            bounds=(BOUNDS[0], BOUNDS[1]),
            max_nfev=max_nfev,
            diff_step=1e-3,
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
        )
        for x in initial
    ]
    best = min(fits, key=lambda f: float(f.fun @ f.fun))
    J = best.jac
    singular = np.linalg.svd(J, compute_uv=False)
    rank = int(np.linalg.matrix_rank(J))
    cov = np.linalg.pinv(J.T @ J) if rank == 3 else None
    return {
        "log_estimate": best.x.tolist(),
        "physical_estimate": np.exp(best.x).tolist(),
        "calibration_rmse": float(np.sqrt(np.mean(best.fun**2))),
        "starts": [
            {
                "start": x.tolist(),
                "estimate": f.x.tolist(),
                "nfev": f.nfev,
                "converged": bool(f.success),
                "weighted_rmse": float(np.sqrt(np.mean(f.fun**2))),
            }
            for x, f in zip(initial, fits, strict=True)
        ],
        "calibration_report_indices": expected.tolist(),
        "holdout_used_for_selection": False,
        "jacobian_singular_values": singular.tolist(),
        "jacobian_rank": rank,
        "active_parameter_bounds": (
            np.minimum(best.x - BOUNDS[0], BOUNDS[1] - best.x) <= 1e-4
        ).tolist(),
        "jacobian_condition": float(singular[0] / singular[-1]) if rank == 3 else None,
        "local_log_covariance": cov.tolist() if cov is not None else None,
        "local_log_std": np.sqrt(np.diag(cov)).tolist() if cov is not None else None,
        "uncertainty_note": "Conditional local Gaussian linearization with assumed noise, ignores discretization/model discrepancy and active bounds; not posterior or coverage.",
    }


def evaluate_layered(c, estimate, calibration, holdout):
    if not np.array_equal(
        holdout.report_indices, np.arange(c.calibration_reports + 1, c.reports + 1)
    ):
        raise ValueError("wrong locked future indices")
    fitted = simulate_layered(c, estimate, record_steps=True)
    baseline = simulate_layered(c, NOMINAL, record_steps=True)
    f, b = observation_values(fitted), observation_values(baseline)
    report = {
        "calibration_rmse": weighted_rmse(f[calibration.report_indices], calibration),
        "baseline_calibration_rmse": weighted_rmse(b[calibration.report_indices], calibration),
        "heldout_rmse": weighted_rmse(f[holdout.report_indices], holdout),
        "baseline_heldout_rmse": weighted_rmse(b[holdout.report_indices], holdout),
        "heldout_channel_rmse": dict(
            zip(
                CHANNELS,
                np.sqrt(
                    np.mean((f[holdout.report_indices] - holdout.values) ** 2, axis=0)
                ).tolist(),
                strict=True,
            )
        ),
        "heldout_report_indices": holdout.report_indices.tolist(),
        "heldout_used_for_selection": False,
        "field_validation": False,
    }
    return fitted, baseline, report
