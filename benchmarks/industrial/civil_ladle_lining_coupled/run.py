"""Civil indicative tapered ladle surface-coupled lining thermal reference.

No process chemistry, molten-bath model, operating prescriptions or lifetime qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pinneapple_twin3d.wear.bof_lining_reference import columns, thomas
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

SEED = 14917
GROUPS = {
    "train": tuple(range(12)),
    "dev": tuple(range(12, 16)),
    "locked": tuple(range(16, 20)),
}
EPOCHS = 80
TARGETS = (
    "inner_K",
    "outer_K",
    "stored_J_m2",
    "heat_in_J_m2",
    "heat_out_J_m2",
    "lateral_J_m2",
)


def mesh(radial=1.0, axial=1.0, ntheta=24, nwall=20, nfloor=8):
    """Analytic tapered profile and flat disk with triangle fan at the axis."""
    r0, r1 = 1.93 * radial, 2.23 * radial
    z0, height = 0.5 * axial, 4.65 * axial
    theta = np.linspace(0, 2 * np.pi, ntheta + 1)
    z = np.linspace(z0, z0 + height, nwall + 1)
    r = np.linspace(r0, r1, nwall + 1)
    rr = np.linspace(0, r0, nfloor + 1)
    vertices, faces, owner, centers, areas, zones, edges, distances, lengths = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    slant = np.hypot(height, r1 - r0) / nwall
    dr = r0 / nfloor
    dphi = 2 * np.pi / ntheta

    def point(rad, ang, zz):
        return [rad * np.cos(ang), rad * np.sin(ang), zz]

    def cell(poly, center, area, zone):
        offset = len(vertices)
        owner.extend([len(areas)] * (len(poly) - 2))
        vertices.extend(poly)
        faces.extend(
            [[offset, offset + i, offset + i + 1] for i in range(1, len(poly) - 1)]
        )
        centers.append(center)
        areas.append(area)
        zones.append(zone)

    def edge(i, j, d, length):
        edges.append([i, j])
        distances.append(d)
        lengths.append(length)

    for j in range(nwall):
        for k in range(ntheta):
            mid = (theta[k] + theta[k + 1]) / 2
            rm = (r[j] + r[j + 1]) / 2
            zone = (
                0
                if (j + 0.5) / nwall < 0.65
                else (1 if (j + 0.5) / nwall < 0.85 else 2)
            )
            cell(
                [
                    point(r[j], theta[k], z[j]),
                    point(r[j], theta[k + 1], z[j]),
                    point(r[j + 1], theta[k + 1], z[j + 1]),
                    point(r[j + 1], theta[k], z[j + 1]),
                ],
                point(rm, mid, (z[j] + z[j + 1]) / 2),
                rm * dphi * slant,
                zone,
            )
            i = j * ntheta + k
            edge(i, j * ntheta + (k + 1) % ntheta, rm * dphi, slant)
            if j < nwall - 1:
                edge(i, i + ntheta, slant, r[j + 1] * dphi)
    offset = nwall * ntheta
    for j in range(nfloor):
        for k in range(ntheta):
            mid = (theta[k] + theta[k + 1]) / 2
            rm = (rr[j] + rr[j + 1]) / 2
            if j == 0:
                poly = [
                    point(0, 0, z0),
                    point(rr[j + 1], theta[k], z0),
                    point(rr[j + 1], theta[k + 1], z0),
                ]
            else:
                poly = [
                    point(rr[j], theta[k], z0),
                    point(rr[j + 1], theta[k], z0),
                    point(rr[j + 1], theta[k + 1], z0),
                    point(rr[j], theta[k + 1], z0),
                ]
            cell(
                poly, point(rm, mid, z0), 0.5 * (rr[j + 1] ** 2 - rr[j] ** 2) * dphi, 3
            )
            i = offset + j * ntheta + k
            edge(i, offset + j * ntheta + (k + 1) % ntheta, rm * dphi, dr)
            if j < nfloor - 1:
                edge(i, i + ntheta, dr, rr[j + 1] * dphi)
            else:
                # Conservative joint between adjacent floor and sidewall bands; approximate path via corner.
                edge(i, k, (dr + slant) / 2, r0 * dphi)
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)
    tri = vertices[faces]
    tri_area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    if np.any(tri_area <= 0):
        raise ValueError("degenerate surface triangle")
    areas = np.asarray(areas)
    return {
        "vertices": vertices,
        "faces": faces,
        "triangle_owner": np.asarray(owner),
        "centers": np.asarray(centers),
        "area": areas,
        "zone": np.asarray(zones),
        "edges": np.asarray(edges),
        "edge_distance": np.asarray(distances),
        "edge_length": np.asarray(lengths),
        "triangulated_area": float(tri_area.sum()),
        "analytic_area": float(
            np.pi * (r0 + r1) * np.hypot(height, r1 - r0) + np.pi * r0**2
        ),
    }


def thermal(
    s,
    working,
    exposure,
    *,
    nwork=6,
    nback=3,
    steps=96,
    duration=86400.0,
    lateral=True,
    constant=False,
    backing=0.15,
):
    """Conservative split lateral graph plus implicit depth finite volumes.

    Geometry uses local tangent slab areas, fixed thickness; lateral faces use shared
    edge length times overlapping same-index cell depth, no full solid remap.
    """
    area = s["area"]
    w = np.asarray(working)
    hot = np.asarray(exposure)
    n = len(area)
    back = np.broadcast_to(np.asarray(backing, dtype=float), (n,))
    if not np.isfinite(back).all() or np.any(back <= 0):
        raise ValueError("invalid prescribed backing thickness")
    if w.shape != (n,) or hot.shape != (n,) or np.any(w <= 0) or np.any(hot < 300):
        raise ValueError("invalid generic layer/exposure")
    dx = np.column_stack(
        [
            np.repeat(w[:, None] / nwork, nwork, axis=1),
            np.repeat(back[:, None] / nback, nback, axis=1),
        ]
    )
    k = np.r_[np.full(nwork, 1.7), np.full(nback, 0.8)]
    cap = area[:, None] * dx * np.r_[np.full(nwork, 2.1e6), np.full(nback, 1.4e6)]
    gd = area[:, None] / (dx[:, :-1] / (2 * k[:-1]) + dx[:, 1:] / (2 * k[1:]))
    gh = area / (1 / 16 + dx[:, 0] / (2 * k[0]))
    gc = area / (1 / 8 + dx[:, -1] / (2 * k[-1]))
    i, j = s["edges"].T
    gl = (s["edge_length"] / s["edge_distance"])[:, None] * np.minimum(dx[i], dx[j]) * k
    if not lateral:
        gl *= 0
    netg = np.zeros_like(dx)
    np.add.at(netg, i, gl)
    np.add.at(netg, j, gl)
    dt = duration / steps
    stability = float(np.max(dt * netg / cap))
    substeps = max(1, int(np.ceil(stability / 0.8)))
    subdt = dt / substeps
    diag = cap / dt
    diag[:, :-1] += gd
    diag[:, 1:] += gd
    diag[:, 0] += gh
    diag[:, -1] += gc
    temp = np.zeros_like(dx)
    ein = np.zeros(n)
    eout = np.zeros(n)
    elat = np.zeros(n)
    max_step = 0.0
    max_global = 0.0
    for step in range(steps):
        contrast = (
            (hot - 300)
            if constant
            else (hot - 300) * (0.6 + 0.4 * np.sin(np.pi * (step + 0.5) / steps))
        )
        lateral_energy = np.zeros_like(temp)
        intermediate = temp.copy()
        for _ in range(substeps):
            transfer = gl * (intermediate[j] - intermediate[i]) * subdt
            exchange = np.zeros_like(temp)
            np.add.at(exchange, i, transfer)
            np.add.at(exchange, j, -transfer)
            intermediate += exchange / cap
            lateral_energy += exchange
        rhs = cap * intermediate / dt
        rhs[:, 0] += gh * contrast
        new = thomas(-gd, diag, -gd, rhs)
        inward = dt * gh * (contrast - new[:, 0])
        outward = dt * gc * new[:, -1]
        change = np.sum(cap * (new - temp), axis=1)
        lat = lateral_energy.sum(1)
        max_step = max(
            max_step,
            float(
                np.max(
                    np.abs(change - inward + outward - lat)
                    / np.maximum(np.abs(inward) + np.abs(outward) + np.abs(lat), 1.0)
                )
            ),
        )
        max_global = max(
            max_global, float(abs(lat.sum()) / max(np.abs(lat).sum(), 1.0))
        )
        ein += inward
        eout += outward
        elat += lat
        temp = new
    stored = (cap * temp).sum(1)
    err = stored - ein + eout - elat
    return {
        "temperature": temp + 300,
        "stored": stored / area,
        "heat_in": ein / area,
        "heat_out": eout / area,
        "lateral": elat / area,
        "depth": np.cumsum(dx, axis=1) - dx / 2,
        "local_residual": float(
            np.max(
                np.abs(err) / np.maximum(np.abs(ein) + np.abs(eout) + np.abs(elat), 1.0)
            )
        ),
        "global_residual": float(
            abs(np.sum(stored - ein + eout))
            / max(np.abs(ein).sum() + np.abs(eout).sum(), 1.0)
        ),
        "max_step": max_step,
        "lateral_cancellation": max_global,
        "stability": stability / substeps,
        "lateral_substeps": substeps,
    }


def configuration(params, *, ntheta=24, nwall=20, nfloor=8, nwork=6, nback=3, steps=96):
    radial, axial, scale, peak, amplitude, phase = params
    s = mesh(radial, axial, ntheta, nwall, nfloor)
    c = s["centers"]
    angle = np.arctan2(c[:, 1], c[:, 0])
    height = (c[:, 2] - 0.5 * axial) / (4.65 * axial)
    base = np.array([0.23, 0.25, 0.23, 0.35])[s["zone"]] * scale
    wear = amplitude * (0.5 + 0.25 * np.cos(angle - phase) + 0.25 * height)
    remaining = base - wear
    exposure = 300 + (peak - 300) * (
        0.68 + 0.14 * np.cos(angle - phase) + 0.12 * height + 0.06 * (s["zone"] == 1)
    )
    th = thermal(s, remaining, exposure, nwork=nwork, nback=nback, steps=steps)
    return {
        **s,
        **th,
        "parameters": np.asarray(params),
        "remaining": remaining,
        "wear_prescribed": wear,
        "exposure": exposure,
    }


def study():
    p = np.array([1.0, 1.0, 1.0, 550.0, 0.015, 0.5])
    geometry = []
    for n in (12, 24, 48):
        s = mesh(ntheta=n, nwall=20, nfloor=8)
        geometry.append(
            {
                "ntheta": n,
                "area_relative": abs(s["triangulated_area"] - s["analytic_area"])
                / s["analytic_area"],
            }
        )
    # Fixed lateral coarse resolution while varying depth/time; compare actual integrated energy.
    depth = []
    time = []
    surface_thermal = []

    def metric(c):
        return {
            "stored_J": float(np.sum(c["stored"] * c["area"])),
            "outer_area_mean_K": float(
                np.average(c["temperature"][:, -1], weights=c["area"])
            ),
            "lateral_absolute_J": float(np.sum(np.abs(c["lateral"]) * c["area"])),
            "global_residual": c["global_residual"],
        }

    for n in (1, 2, 4):
        surface_thermal.append(
            {
                "resolution": n,
                **metric(
                    configuration(
                        p, ntheta=12 * n, nwall=10 * n, nfloor=4 * n, steps=96
                    )
                ),
            }
        )
    for n in (3, 6, 12, 24):
        depth.append(
            {
                "nwork": n,
                **metric(
                    configuration(
                        p,
                        ntheta=12,
                        nwall=10,
                        nfloor=4,
                        nwork=n,
                        nback=max(2, n // 2),
                        steps=192,
                    )
                ),
            }
        )
    for n in (48, 96, 192, 384):
        time.append(
            {
                "steps": n,
                **metric(
                    configuration(
                        p, ntheta=12, nwall=10, nfloor=4, nwork=12, nback=6, steps=n
                    )
                ),
            }
        )
    # Uniform columns eliminate lateral transfers and match the prior independent slab implementation.
    s = mesh(ntheta=12, nwall=10, nfloor=4)
    uniform = thermal(
        s, np.full(len(s["area"]), 0.24), np.full(len(s["area"]), 550.0), steps=96
    )
    uncoupled = thermal(
        s,
        np.full(len(s["area"]), 0.24),
        np.full(len(s["area"]), 550.0),
        steps=96,
        lateral=False,
    )
    equilibrium = thermal(
        s, np.full(len(s["area"]), 0.24), np.full(len(s["area"]), 300.0), steps=8
    )
    slab = columns(np.array([0.24]), np.array([550.0]), nwork=6, nback=3, steps=96)
    long = thermal(
        s,
        np.full(len(s["area"]), 0.24),
        np.full(len(s["area"]), 550.0),
        nwork=6,
        nback=3,
        steps=400,
        duration=5e7,
        lateral=False,
        constant=True,
    )
    q = 250 / (1 / 16 + 0.24 / 1.7 + 0.15 / 0.8 + 1 / 8)
    exact_outer = 300 + q * (1 / 8 + 0.15 / (2 * 3) / 0.8)
    return {
        "geometry": geometry,
        "surface_thermal": surface_thermal,
        "depth": depth,
        "time": time,
        "uniform_lateral_limit_error": float(
            np.max(abs(uniform["temperature"] - uncoupled["temperature"]))
        ),
        "equilibrium_error": float(np.max(abs(equilibrium["temperature"] - 300))),
        "prior_slab_uniform_error": float(
            np.max(abs(uniform["temperature"] - slab["temperature"]))
        ),
        "steady_series_outer_error": float(
            np.max(abs(long["temperature"][:, -1] - exact_outer))
        ),
    }


def generate(out):
    rng = np.random.default_rng(SEED)
    params = rng.uniform(
        [0.95, 0.95, 0.95, 460.0, 0.005, 0.0],
        [1.05, 1.05, 1.05, 620.0, 0.025, 2 * np.pi],
        size=(20, 6),
    )
    cases = []
    for i, p in enumerate(params):
        c = configuration(p)
        np.savez_compressed(out / f"case_{i:02}.npz", **c)
        if (
            max(
                c["local_residual"],
                c["global_residual"],
                c["max_step"],
                c["lateral_cancellation"],
            )
            > 1e-8
        ):
            raise RuntimeError(
                "native conservation gate failed; original case preserved"
            )
        cases.append(
            {
                "index": i,
                "cells": len(c["area"]),
                "local": c["local_residual"],
                "global": c["global_residual"],
                "max_step": c["max_step"],
                "lateral_cancel": c["lateral_cancellation"],
                "stability": c["stability"],
                "lateral_substeps": c["lateral_substeps"],
            }
        )
    (out / "native.json").write_text(
        json.dumps({"cases": cases, "study": study()}, indent=2) + "\n"
    )
    (out / "native_hashes.json").write_text(
        json.dumps(
            {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(out.glob("case_*.npz"))
            },
            indent=2,
        )
        + "\n"
    )


def arrays(out, group):
    xx, yy, areas, ids = [], [], [], []
    for i in group:
        with np.load(out / f"case_{i:02}.npz", allow_pickle=False) as c:
            center = c["centers"]
            p = c["parameters"]
            zone = np.eye(4)[c["zone"]]
            # Known static geometry/recession prescription and exposure as inputs, not lifetime prediction.
            x = np.c_[
                center,
                zone,
                c["remaining"],
                c["exposure"],
                np.broadcast_to(p, (len(center), 6)),
            ]
            y = np.c_[
                c["temperature"][:, 0],
                c["temperature"][:, -1],
                c["stored"],
                c["heat_in"],
                c["heat_out"],
                c["lateral"],
            ]
            xx.append(x)
            yy.append(y)
            areas.append(c["area"])
            ids.append(np.full(len(center), i))
    return tuple(np.concatenate(v) for v in (xx, yy, areas, ids))


def gate(name, value, tolerance):
    return SurrogateGateResult(
        name, bool(value <= tolerance), float(value), float(tolerance)
    ).to_dict()


def fit(out):
    expected = json.loads((out / "native_hashes.json").read_text())
    for name, h in expected.items():
        if hashlib.sha256((out / name).read_bytes()).hexdigest() != h:
            raise ValueError("frozen native hash mismatch")
    train, dev, locked = [arrays(out, g) for g in GROUPS.values()]
    x, y = train[:2]
    xm, xs, ym, ys = x.mean(0), x.std(0), y.mean(0), y.std(0)
    xs = np.where(xs > 1e-12, xs, 1.0)
    z = (x - xm) / xs
    yz = (y - ym) / ys
    ridge = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ yz)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 48),
        nn.GELU(),
        nn.Linear(48, 48),
        nn.GELU(),
        nn.Linear(48, len(TARGETS)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    tx, ty = [torch.as_tensor(v, dtype=torch.float32) for v in (z, yz)]
    dx, dy = [
        torch.as_tensor(v, dtype=torch.float32)
        for v in ((dev[0] - xm) / xs, (dev[1] - ym) / ys)
    ]
    rng = torch.Generator().manual_seed(SEED + 1)
    curve = []
    for _ in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(tx), generator=rng).split(256):
            loss = (net(tx[idx]) - ty[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            curve.append(
                [
                    float((net(tx) - ty).square().mean()),
                    float((net(dx) - dy).square().mean()),
                ]
            )

    def predict(d):
        q = (d[0] - xm) / xs
        with torch.no_grad():
            pred = net(torch.as_tensor(q, dtype=torch.float32)).numpy() * ys + ym
        return pred, q @ ridge * ys + ym

    dv, _ = predict(dev)
    width = np.quantile(np.abs(dv - dev[1]), 0.9, axis=0, method="higher")
    torch.save(
        {
            "state_dict": net.state_dict(),
            "seed": SEED,
            "epochs": EPOCHS,
            "targets": TARGETS,
        },
        out / "model.pt",
    )
    np.savez_compressed(
        out / "normalizers.npz", xm=xm, xs=xs, ym=ym, ys=ys, ridge=ridge, width=width
    )
    np.savez_compressed(out / "curve.npz", loss=np.asarray(curve))
    pred, lin = predict(locked)
    truth = locked[1]
    rmse = np.sqrt(np.mean(((pred - truth) / ys) ** 2, axis=0))
    base = np.sqrt(np.mean(((lin - truth) / ys) ** 2, axis=0))
    coverage = np.mean(np.abs(pred - truth) <= width, axis=0)
    numerator = pred[:, 2] - pred[:, 3] + pred[:, 4] - pred[:, 5]
    residual = float(
        np.linalg.norm(numerator)
        / max(
            np.linalg.norm(pred[:, 3])
            + np.linalg.norm(pred[:, 4])
            + np.linalg.norm(pred[:, 5]),
            1.0,
        )
    )
    overall = []
    for i in GROUPS["locked"]:
        sel = locked[3] == i
        area = locked[2][sel]
        overall.append(
            float(
                abs(np.sum((pred[sel, 2] - pred[sel, 3] + pred[sel, 4]) * area))
                / max(np.sum((abs(pred[sel, 3]) + abs(pred[sel, 4])) * area), 1.0)
            )
        )
    native = json.loads((out / "native.json").read_text())
    surface = native["study"]["surface_thermal"]
    a, b = surface[-2]["lateral_absolute_J"], surface[-1]["lateral_absolute_J"]
    # Additional documented post-native-study numerical sensitivity screen, set before model training.
    surface_change = abs(b - a) / abs(b)
    gates = [
        gate("native_local_balance", max(v["local"] for v in native["cases"]), 1e-8),
        gate("native_global_balance", max(v["global"] for v in native["cases"]), 1e-8),
        gate(
            "native_lateral_cancellation",
            max(v["lateral_cancel"] for v in native["cases"]),
            1e-8,
        ),
        gate(
            "native_steady_series", native["study"]["steady_series_outer_error"], 1e-8
        ),
        gate("native_surface_lateral_sensitivity", surface_change, 0.05),
    ]
    gates += [
        gate(f"{name}:beats_ridge", v, b)
        for name, v, b in zip(TARGETS, rmse, base, strict=True)
    ]
    gates += [
        gate("predicted_local_energy", residual, 0.02),
        gate("predicted_global_energy", max(overall), 0.02),
        gate("predicted_nonnegative_heat", max(0.0, float(-pred[:, :5].min())), 0.0),
        gate("coverage_shortfall", max(0.0, 0.9 - float(coverage.min())), 0.1),
    ]
    gates.append(
        SurrogateGateResult(
            "physical_validation",
            None,
            detail="Indicative lining and synthetic prescribed thermal exposure only.",
        ).to_dict()
    )
    np.savez_compressed(
        out / "locked_predictions.npz",
        prediction=pred,
        truth=truth,
        ridge=lin,
        group=locked[3],
        area=locked[2],
    )
    r = {
        "case": "civil_ladle_lining_coupled",
        "groups": GROUPS,
        "seed": SEED,
        "epochs": EPOCHS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "targets": TARGETS,
        "native": native,
        "surface_lateral_sensitivity": surface_change,
        "scaled_rmse": rmse.tolist(),
        "ridge_scaled_rmse": base.tolist(),
        "coverage": coverage.tolist(),
        "local_energy": residual,
        "global_energy": overall,
        "gates": gates,
        "status": "REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
    }
    (out / "report.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["status"], r["parameters"])


def plot(out):
    import matplotlib.pyplot as plt

    with np.load(out / "case_16.npz", allow_pickle=False) as d:
        vertices, faces = d["vertices"], d["faces"]
        # Meridional view and actual 3D triangulation; no geometry reconstruction.
        centers = d["centers"]
        fig = plt.figure(figsize=(12, 4), layout="constrained")
        ax = fig.add_subplot(131, projection="3d")
        ax.plot_trisurf(
            vertices[:, 0],
            vertices[:, 1],
            vertices[:, 2],
            triangles=faces,
            color="#768dba",
            linewidth=0.05,
            alpha=0.8,
        )
        ax.set(title="Indicative tapered vessel surface", zlabel="Height (m)")
        ax = fig.add_subplot(132)
        im = ax.scatter(
            np.hypot(centers[:, 0], centers[:, 1]),
            centers[:, 2],
            c=d["temperature"][:, -1],
            s=9,
        )
        ax.set(title="Outer lining cell temperature", xlabel="r (m)", ylabel="z (m)")
        fig.colorbar(im, ax=ax)
        ax = fig.add_subplot(133)
        im = ax.scatter(
            np.hypot(centers[:, 0], centers[:, 1]),
            centers[:, 2],
            c=d["lateral"],
            s=9,
            cmap="coolwarm",
        )
        ax.set(
            title="Integrated lateral exchange (J/m²)", xlabel="r (m)", ylabel="z (m)"
        )
        fig.colorbar(im, ax=ax)
        fig.savefig(out / "ladle.png", dpi=140)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--fit-existing", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.fit_existing:
        if list(a.out.glob("case_*.npz")):
            raise FileExistsError("refuse overwrite case files")
        generate(a.out)
    if a.generate_only:
        return
    if (a.out / "model.pt").exists():
        raise FileExistsError("refuse overwrite model")
    fit(a.out)
    plot(a.out)
    (a.out / "sha256.json").write_text(
        json.dumps(
            {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(a.out.iterdir())
                if p.is_file() and p.name != "sha256.json"
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
