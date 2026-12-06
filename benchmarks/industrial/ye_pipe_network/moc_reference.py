"""Independent hydraulic reference for the seven-pipe case; not author data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


def solve(c, cells, *, no_event=False):
    """One-dimensional method of characteristics on a Courant-one grid."""
    pipes = np.asarray(c["pipes"], dtype=int) - 1
    assert pipes.shape == (7, 2)
    u, v = pipes.T
    h6, h7 = c["reservoir_heads_m"]
    g, a = c["gravity_m_s2"], c["celerity_m_s"]
    length, d = c["length_m"], c["diameter_m"]
    area = np.pi * d**2 / 4
    f = c["darcy_factor"]
    dx = length / cells
    dt = dx / a
    time = dt * np.arange(round(c["duration_s"] / dt) + 1)
    b = a / (g * area)
    r = f * dx / (2 * g * d * area**2)
    full_r = r * cells
    # Four equal series pipes and a section with one branch in parallel with
    # two identical pipes. At equal branch drop Q_direct = sqrt(2)*Q_loop.
    qmain = np.sqrt((h6 - h7) / (full_r * (4 + (1 + 2**-0.5)**-2)))
    qdirect = qmain / (1 + 2**-0.5)
    qloop = qmain - qdirect
    flow = np.array([qmain, qdirect, qmain, qmain, qmain, qloop, qloop])
    initial_heads = np.zeros(7)
    initial_heads[5:] = h6, h7
    initial_heads[0] = h6 - full_r * qmain**2
    initial_heads[1] = initial_heads[0] - full_r * qdirect**2
    initial_heads[2] = initial_heads[1] - full_r * qmain**2
    initial_heads[3] = initial_heads[2] - full_r * qmain**2
    initial_heads[4] = initial_heads[0] - full_r * qloop**2
    h = initial_heads[u, None] + (initial_heads[v] - initial_heads[u])[:, None] * np.linspace(0, 1, cells + 1)
    q = np.broadcast_to(flow[:, None], h.shape).copy()
    heads = np.empty((len(time), 7))
    head_demand = np.zeros(len(time))
    heads[0] = initial_heads
    nominal = PchipInterpolator(c["orifice_knots_s"], c["orifice_nominal_demand_m3_s"])(time)
    if no_event:
        nominal[:] = 0.0
    alpha = nominal / np.sqrt(c["orifice_reference_head_m"])
    degree = np.bincount(pipes.ravel(), minlength=7)
    dn = c["demand_node"] - 1
    mass_error = 0.0
    for k in range(1, len(time)):
        loss = r * q * np.abs(q)
        cp = h[:, :-1] + b * q[:, :-1] - loss[:, :-1]
        cm = h[:, 1:] - b * q[:, 1:] + loss[:, 1:]
        s = np.bincount(v, weights=cp[:, -1], minlength=7) + np.bincount(u, weights=cm[:, 0], minlength=7)
        hn = s / degree
        # sum(Q_in) = alpha(t)*sqrt(H) at the sole offtake. Solve for sqrt(H).
        if s[dn] <= 0:
            raise ValueError("Demand-node head no longer within pressurized model domain")
        z = b * alpha[k]
        root = 2 * s[dn] / (z + np.sqrt(z**2 + 4 * degree[dn] * s[dn]))
        hn[dn] = root**2
        head_demand[k] = alpha[k] * root
        hn[5:] = h6, h7
        h[:, 1:-1] = (cp[:, :-1] + cm[:, 1:]) / 2
        q[:, 1:-1] = (cp[:, :-1] - cm[:, 1:]) / (2 * b)
        h[:, 0], h[:, -1] = hn[u], hn[v]
        q[:, 0], q[:, -1] = (hn[u] - cm[:, 0]) / b, (cp[:, -1] - hn[v]) / b
        supply = np.bincount(v, weights=q[:, -1], minlength=7) - np.bincount(u, weights=q[:, 0], minlength=7)
        supply[dn] -= head_demand[k]
        mass_error = max(mass_error, float(np.max(np.abs(supply[:5]))))
        heads[k] = hn
    return time, heads, head_demand, mass_error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("out"))
    args = p.parse_args()
    c = json.loads(Path(__file__).with_name("scenario.json").read_text())
    n = c["cells_per_pipe"]
    fine_n = c["refinement_cells_per_pipe"]
    t, h, demand, err = solve(c, n)
    tf, hf, _, ef = solve(c, fine_n)
    _, h0, _, e0 = solve(c, n, no_event=True)
    stride = fine_n // n
    np.testing.assert_allclose(tf[::stride], t, atol=1e-12, rtol=0)
    drift = float(np.max(np.abs(h0 - h0[0])))
    rmse = np.sqrt(np.mean((h - hf[::stride])**2, axis=0))
    assert max(err, ef, e0) < 1e-12
    assert drift < 1e-9
    np.testing.assert_array_equal(h[:, 5:], np.broadcast_to(c["reservoir_heads_m"], h[:, 5:].shape))
    assert np.isfinite(h).all() and np.all(h > 0)
    assert max(rmse[:5]) < 0.25
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "reference.npz"
    np.savez_compressed(path, time_s=t, heads_m=h, demand_m3_s=demand)
    with np.load(path, allow_pickle=False) as ref:
        for key, expected in (("time_s", t), ("heads_m", h), ("demand_m3_s", demand)):
            np.testing.assert_array_equal(ref[key], expected)
    metrics = dict(samples_including_initial=len(t), step_s=float(t[1]-t[0]),
                   head_rmse_vs_refinement_m=rmse.tolist(), max_junction_balance_m3_s=max(err, ef),
                   no_event_head_drift_m=drift, min_head_m=float(h.min()), max_head_m=float(h.max()),
                   max_demand_m3_s=float(demand.max()), reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
