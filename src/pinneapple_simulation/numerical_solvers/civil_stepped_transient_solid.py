"""Civil stationary stepped solid block under a transient volumetric heat pulse.

Native three-dimensional conforming active-cell FV; backward Euler,
linear thermal exchange, illustrative constant properties. No equipment
rating, radiation, contact, flow, or field calibration.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized


@dataclass(frozen=True)
class TransientSolidConfig:
    width_m: float = 0.16
    length_m: float = 0.13
    height_m: float = 0.065
    shoulder_fraction: float = 0.6
    step_fraction: float = 0.5
    conductivity: float = 4.0
    heat_capacity_j_m3_k: float = 2.2e6
    source_w_m3: float = 600000.0
    h_w_m2_k: float = 35.0
    duration_s: float = 120.0
    pulse_fraction: float = 0.5
    n: int = 4
    steps_half: int = 40
    mode: str = "step"

    def __post_init__(self):
        vals = [v for k, v in asdict(self).items() if k != "mode"]
        if (
            not np.isfinite(vals).all()
            or min(
                self.width_m,
                self.length_m,
                self.height_m,
                self.conductivity,
                self.heat_capacity_j_m3_k,
                self.source_w_m3,
                self.duration_s,
            )
            <= 0
            or not 0.4 <= self.shoulder_fraction <= 0.75
            or not 0.35 <= self.step_fraction <= 0.65
            or not 0.25 <= self.pulse_fraction <= 0.75
            or self.h_w_m2_k < 0
            or not isinstance(self.n, int)
            or self.n < 2
            or not isinstance(self.steps_half, int)
            or self.steps_half < 2
            or self.mode not in ("step", "uniform", "slab")
        ):
            raise ValueError("Invalid illustrative civil solid thermal data")
        if self.mode == "slab" and self.step_fraction != 0.5:
            raise ValueError("Analytic slab control requires uniform axial spacing")


def mesh(c):
    edges = []
    for parts, d in (
        ([0, c.shoulder_fraction, 1], c.width_m),
        ([0, 0.25, 0.75, 1], c.length_m),
        ([0, c.step_fraction, 1], c.height_m),
    ):
        edges.append(
            np.concatenate(
                [
                    np.linspace(a, b, c.n, endpoint=False)
                    for a, b in zip(parts[:-1], parts[1:], strict=True)
                ]
                + [np.array(parts[-1:])]
            )
            * d
        )
    x, y, z = edges
    mask = np.ones((2 * c.n, 3 * c.n, 2 * c.n), bool)
    if c.mode == "step":
        mask[c.n :, :, c.n :] = False
    ids = np.full(mask.shape, -1, int)
    ids[mask] = np.arange(mask.sum())
    vol = np.diff(x)[:, None, None] * np.diff(y)[None, :, None] * np.diff(z)[None, None, :]
    heat = np.zeros(mask.shape, bool)
    if c.mode == "step":
        heat[: c.n, c.n : 2 * c.n, : c.n] = True
    elif c.mode == "uniform":
        heat[:] = True
    return x, y, z, mask, ids, vol[mask], heat[mask]


def network(c):
    x, y, z, mask, ids, vol, heat = mesh(c)
    widths = [np.diff(e) for e in (x, y, z)]
    i = []
    j = []
    g = []
    bi = []
    bg = []
    for coord in np.argwhere(mask):
        a = ids[tuple(coord)]
        for axis in range(3):
            area = np.prod([widths[k][coord[k]] for k in range(3) if k != axis])
            for sign in (-1, 1):
                nb = coord.copy()
                nb[axis] += sign
                inside = 0 <= nb[axis] < mask.shape[axis]
                if inside and mask[tuple(nb)]:
                    if sign == 1:
                        i.append(a)
                        j.append(ids[tuple(nb)])
                        g.append(
                            area
                            * c.conductivity
                            / (0.5 * (widths[axis][coord[axis]] + widths[axis][nb[axis]]))
                        )
                elif c.mode == "step" and c.h_w_m2_k > 0:
                    bi.append(a)
                    bg.append(
                        area / (0.5 * widths[axis][coord[axis]] / c.conductivity + 1 / c.h_w_m2_k)
                    )
                elif c.mode == "slab" and axis == 2 and not inside:
                    bi.append(a)
                    bg.append(2 * c.conductivity * area / widths[axis][coord[axis]])
    return (
        x,
        y,
        z,
        mask,
        vol,
        heat,
        np.asarray(i, int),
        np.asarray(j, int),
        np.asarray(g),
        np.asarray(bi, int),
        np.asarray(bg),
    )


def initial(c, net):
    x, y, z, mask, vol, *_ = net
    if c.mode != "slab":
        return np.zeros(len(vol))
    zc = (z[:-1] + z[1:]) / 2
    return np.broadcast_to(20 * np.sin(np.pi * zc / c.height_m)[None, None, :], mask.shape)[
        mask
    ].copy()


def schedule(c):
    if c.mode == "slab":
        return np.linspace(0, c.duration_s, 2 * c.steps_half + 1), np.zeros(2 * c.steps_half)
    on = c.duration_s * c.pulse_fraction
    t = np.r_[
        np.linspace(0, on, c.steps_half + 1), np.linspace(on, c.duration_s, c.steps_half + 1)[1:]
    ]
    return t, np.r_[np.ones(c.steps_half), np.zeros(c.steps_half)]


def matrix(net):
    _, _, _, _, vol, _, i, j, g, bi, bg = net
    d = np.zeros(len(vol))
    np.add.at(d, bi, bg)
    ids = np.arange(len(vol))
    return coo_matrix(
        (np.r_[g, g, -g, -g, d], (np.r_[i, j, i, j, ids], np.r_[i, j, j, i, ids])),
        shape=(len(vol), len(vol)),
    ).tocsc()


def heat_out(net, t):
    _, _, _, _, vol, _, i, j, g, bi, bg = net
    f = g * (t[i] - t[j])
    bf = bg * t[bi]
    out = np.zeros(len(vol))
    np.add.at(out, i, f)
    np.add.at(out, j, -f)
    np.add.at(out, bi, bf)
    return out, bf


def solve(c):
    net = network(c)
    x, y, z, mask, vol, heat, *_ = net
    t0 = initial(c, net)
    times, active = schedule(c)
    M = c.heat_capacity_j_m3_k * vol
    K = matrix(net)
    q = c.source_w_m3 * vol * heat
    T = t0.copy()
    history = [T.copy()]
    boundary = []
    solvers = {}
    for dt, on in zip(np.diff(times), active, strict=True):
        # Rounded cache key groups floating representations of equal intervals.
        key = round(float(dt), 12)
        if key not in solvers:
            solvers[key] = factorized((diags(M) + dt * K).tocsc())
        T = solvers[key](M * T + dt * q * on)
        if np.min(T) < -1e-10:
            raise ValueError("Native thermal positivity violated")
        history.append(T.copy())
        boundary.append(heat_out(net, T)[1])
    H = np.asarray(history)
    integral = np.sum(H[1:] * np.diff(times)[:, None], axis=0)
    return dict(
        x_edges=x,
        y_edges=y,
        z_edges=z,
        active=mask,
        volume_m3=vol,
        heated=heat,
        times_s=times,
        source_on=active,
        history_k=H,
        boundary_flux_w=np.asarray(boundary),
        integral_k_s=integral,
        peak_k=np.max(H, axis=0),
    )


def diagnostics(c, final, integral, peak, *, net=None):
    net = network(c) if net is None else net
    _, _, _, _, vol, heat, *_ = net
    if any(a.shape != vol.shape or not np.isfinite(a).all() for a in (final, integral, peak)):
        raise ValueError("Complete finite solid thermal fields required")
    t0 = initial(c, net)
    M = c.heat_capacity_j_m3_k * vol
    times, on = schedule(c)
    q = c.source_w_m3 * vol * heat
    energy_source = q * np.dot(np.diff(times), on)
    out, bf = heat_out(net, integral)
    stored = M * (final - t0)
    res = stored + out - energy_source
    scale = max(float(energy_source.sum()), float(np.dot(M, t0)), 1e-12)
    exact_vol = (
        c.width_m
        * c.length_m
        * c.height_m
        * (1 - (1 - c.shoulder_fraction) * (1 - c.step_fraction) if c.mode == "step" else 1)
    )
    source_vol = (
        c.width_m * c.length_m * c.height_m * c.shoulder_fraction * 0.5 * c.step_fraction
        if c.mode == "step"
        else exact_vol
        if c.mode == "uniform"
        else 0.0
    )
    tscale = max(float(np.max(abs(peak))), float(np.max(abs(t0))), 1e-12)
    return dict(
        volume_relative=abs(float(vol.sum()) - exact_vol) / exact_vol,
        source_volume_relative=abs(float(vol[heat].sum()) - source_vol) / exact_vol,
        local_energy_relative=float(np.sum(abs(res))) / scale,
        global_energy_relative=abs(float(res.sum())) / scale,
        negativity_relative=max(
            0.0, float(-final.min()), float(-peak.min()), float(-integral.min()) / c.duration_s
        )
        / tscale,
        peak_order_relative=max(0.0, float(np.max(final - peak)), float(np.max(t0 - peak)))
        / tscale,
        integral_bound_relative=max(0.0, float(np.max(integral / c.duration_s - peak))) / tscale,
        supplied_j=float(energy_source.sum()),
        stored_change_j=float(stored.sum()),
        boundary_out_j=float(bf.sum()),
        peak_rise_k=float(peak.max()),
        mean_final_rise_k=float(np.dot(vol, final) / vol.sum()),
        mean_integral_k_s=float(np.dot(vol, integral) / vol.sum()),
    )


def audit(c, r):
    net = network(c)
    x, y, z, mask, vol, heat, *_ = net
    times, on = schedule(c)
    H = r["history_k"]
    dt = np.diff(times)
    for key, v in (
        ("x_edges", x),
        ("y_edges", y),
        ("z_edges", z),
        ("active", mask),
        ("volume_m3", vol),
        ("heated", heat),
        ("times_s", times),
        ("source_on", on),
    ):
        if not np.array_equal(r[key], v):
            raise ValueError(f"Native thermal geometry/schedule mismatch: {key}")
    if (
        H.shape != (len(times), len(vol))
        or not np.array_equal(H[0], initial(c, net))
        or not np.isfinite(H).all()
    ):
        raise ValueError("Native thermal history mismatch")
    integral = np.sum(H[1:] * dt[:, None], axis=0)
    peak = np.max(H, axis=0)
    if not np.array_equal(integral, r["integral_k_s"]) or not np.array_equal(peak, r["peak_k"]):
        raise ValueError("Native thermal history aggregates mismatch")
    q = c.source_w_m3 * vol * heat
    M = c.heat_capacity_j_m3_k * vol
    scale = max(float(q.sum() * c.duration_s), float(np.dot(M, H[0])), 1e-12)
    mr = 0.0
    for s in range(len(dt)):
        out, bf = heat_out(net, H[s + 1])
        if not np.array_equal(bf, r["boundary_flux_w"][s]):
            raise ValueError("Native thermal boundary history mismatch")
        mr = max(mr, float(np.sum(abs(M * (H[s + 1] - H[s]) + dt[s] * (out - q * on[s])))) / scale)
    d = diagnostics(c, H[-1], integral, peak, net=net)
    d["step_energy_relative"] = mr
    if c.mode == "uniform":
        exact = c.source_w_m3 / c.heat_capacity_j_m3_k * c.duration_s * c.pulse_fraction
        d["uniform_error"] = float(np.max(abs(H[-1] - exact)) / exact)
    if c.mode == "slab":
        alpha = c.conductivity / c.heat_capacity_j_m3_k
        dz = c.height_m / (2 * c.n)
        cont = H[0] * np.exp(-alpha * (np.pi / c.height_m) ** 2 * c.duration_s)
        semi = H[0] * np.exp(-alpha * 4 * np.sin(np.pi / (4 * c.n)) ** 2 / dz**2 * c.duration_s)
        d["continuum_relative_l2"] = float(np.linalg.norm(H[-1] - cont) / np.linalg.norm(cont))
        d["semidiscrete_relative_l2"] = float(np.linalg.norm(H[-1] - semi) / np.linalg.norm(semi))
        d["space_only_relative_l2"] = float(np.linalg.norm(semi - cont) / np.linalg.norm(cont))
    return d
