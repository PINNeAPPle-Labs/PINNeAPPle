"""Civil indicative stepped shaft lining with variable zonal backing.

No process chemistry, molten-bath model, operating prescriptions or lifetime qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from benchmarks.industrial.civil_ladle_lining_coupled.run import thermal
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

SEED = 15117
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


def mesh(radial=1.0, axial=1.0, ntheta=24, resolution=1, nfloor=6):
    """Stepped indicative axisymmetric shell with separately resolved roof shoulder.
    No hardware openings or plant-specific geometry.
    """
    profile = np.array(
        [[1.8, 0.9], [1.8, 2.6], [1.8, 4.0], [1.71, 7.5], [1.62, 11.0], [0.72, 11.85]]
    )
    profile *= np.array([radial, axial])
    row_counts = np.array([5, 4, 8, 8, 3]) * resolution
    zone_by_segment = (0, 1, 2, 3, 3)
    rows = []
    zone_rows = []
    for k, count in enumerate(row_counts):
        p = np.linspace(profile[k], profile[k + 1], count + 1)
        rows.extend(itertools.pairwise(p))
        zone_rows.extend([zone_by_segment[k]] * count)
    rows = np.asarray(rows)
    nwall = len(rows)
    r0, z0 = profile[0]
    rr = np.linspace(0, r0, nfloor * resolution + 1)
    dr = rr[1] - rr[0]
    theta = np.linspace(0, 2 * np.pi, ntheta + 1)
    dphi = 2 * np.pi / ntheta
    slant = np.linalg.norm(rows[:, 1] - rows[:, 0], axis=1)
    vertices, faces, owner, centers, area, zone, edges, distance, length = (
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

    def point(r, ang, z):
        return [r * np.cos(ang), r * np.sin(ang), z]

    def cell(poly, center, a, z):
        off = len(vertices)
        owner.extend([len(area)] * (len(poly) - 2))
        vertices.extend(poly)
        faces.extend([[off, off + k, off + k + 1] for k in range(1, len(poly) - 1)])
        centers.append(center)
        area.append(a)
        zone.append(z)

    def edge(i, j, d, edge_length):
        edges.append([i, j])
        distance.append(d)
        length.append(edge_length)

    for j, ((ra, za), (rb, zb)) in enumerate(rows):
        rm = (ra + rb) / 2
        zm = (za + zb) / 2
        for k in range(ntheta):
            mid = (theta[k] + theta[k + 1]) / 2
            cell(
                [
                    point(ra, theta[k], za),
                    point(ra, theta[k + 1], za),
                    point(rb, theta[k + 1], zb),
                    point(rb, theta[k], zb),
                ],
                point(rm, mid, zm),
                rm * dphi * slant[j],
                zone_rows[j],
            )
            i = j * ntheta + k
            edge(i, j * ntheta + (k + 1) % ntheta, rm * dphi, slant[j])
            if j < nwall - 1:
                edge(i, i + ntheta, (slant[j] + slant[j + 1]) / 2, rb * dphi)
    offset = nwall * ntheta
    for j in range(len(rr) - 1):
        rm = (rr[j] + rr[j + 1]) / 2
        for k in range(ntheta):
            mid = (theta[k] + theta[k + 1]) / 2
            poly = (
                [
                    point(0, 0, z0),
                    point(rr[j + 1], theta[k], z0),
                    point(rr[j + 1], theta[k + 1], z0),
                ]
                if j == 0
                else [
                    point(rr[j], theta[k], z0),
                    point(rr[j + 1], theta[k], z0),
                    point(rr[j + 1], theta[k + 1], z0),
                    point(rr[j], theta[k + 1], z0),
                ]
            )
            cell(
                poly, point(rm, mid, z0), 0.5 * (rr[j + 1] ** 2 - rr[j] ** 2) * dphi, 4
            )
            i = offset + j * ntheta + k
            edge(i, offset + j * ntheta + (k + 1) % ntheta, rm * dphi, dr)
            if j < len(rr) - 2:
                edge(i, i + ntheta, dr, rr[j + 1] * dphi)
            else:
                edge(i, k, (dr + slant[0]) / 2, r0 * dphi)
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)
    tri = vertices[faces]
    tri_area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    if np.any(tri_area <= 0):
        raise ValueError("degenerate triangle")
    analytic = np.pi * r0 * r0 + np.sum(
        np.pi
        * (profile[:-1, 0] + profile[1:, 0])
        * np.linalg.norm(np.diff(profile, axis=0), axis=1)
    )
    return {
        "vertices": vertices,
        "faces": faces,
        "triangle_owner": np.asarray(owner),
        "centers": np.asarray(centers),
        "area": np.asarray(area),
        "zone": np.asarray(zone),
        "edges": np.asarray(edges),
        "edge_distance": np.asarray(distance),
        "edge_length": np.asarray(length),
        "analytic_area": float(analytic),
        "triangulated_area": float(tri_area.sum()),
        "profile": profile,
    }


def configuration(
    params, *, ntheta=24, resolution=1, nfloor=6, nwork=8, nback=4, steps=96
):
    radial, axial, work_scale, back_scale, peak, amp, phase = params
    s = mesh(radial, axial, ntheta, resolution, nfloor)
    c = s["centers"]
    angle = np.arctan2(c[:, 1], c[:, 0])
    height = (c[:, 2] - 0.9 * axial) / (10.95 * axial)
    base = np.array([0.47, 0.45, 0.42, 0.38, 0.52])[s["zone"]] * work_scale
    backing = np.array([0.18, 0.16, 0.14, 0.12, 0.22])[s["zone"]] * back_scale
    # Prescribed generic recession independent of heat solution (not actual reaction wear).
    wear = amp * (
        0.5 + 0.2 * np.cos(angle - phase) + 0.2 * (1 - height) + 0.1 * (s["zone"] == 4)
    )
    remaining = base - wear
    exposure = 300 + (peak - 300) * (
        0.7
        + 0.14 * np.cos(angle - phase)
        + 0.08 * (1 - height)
        + 0.05 * (s["zone"] == 1)
    )
    th = thermal(
        s, remaining, exposure, nwork=nwork, nback=nback, steps=steps, backing=backing
    )
    return {
        **s,
        **th,
        "parameters": np.asarray(params),
        "remaining": remaining,
        "backing": backing,
        "wear_prescribed": wear,
        "exposure": exposure,
    }


def study():
    p = np.array([1.0, 1.0, 1.0, 1.0, 550.0, 0.02, 0.5])
    geom = []
    surface_thermal = []
    depth = []
    time = []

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
        s = mesh(ntheta=12 * n, resolution=n, nfloor=3)
        geom.append(
            {
                "resolution": n,
                "area_relative": abs(s["triangulated_area"] - s["analytic_area"])
                / s["analytic_area"],
            }
        )
        surface_thermal.append(
            {
                "resolution": n,
                **metric(
                    configuration(p, ntheta=12 * n, resolution=n, nfloor=3, steps=96)
                ),
            }
        )
    for n in (4, 8, 16, 32):
        depth.append(
            {
                "nwork": n,
                **metric(
                    configuration(
                        p, ntheta=12, nfloor=3, nwork=n, nback=n // 2, steps=192
                    )
                ),
            }
        )
    for n in (48, 96, 192, 384):
        time.append(
            {
                "steps": n,
                **metric(
                    configuration(p, ntheta=12, nfloor=3, nwork=16, nback=8, steps=n)
                ),
            }
        )
    # Independent analytic steady series resistance with distinct backing thickness per zone.
    s = mesh(ntheta=12, nfloor=3)
    work = np.array([0.47, 0.45, 0.42, 0.38, 0.52])[s["zone"]]
    back = np.array([0.18, 0.16, 0.14, 0.12, 0.22])[s["zone"]]
    long = thermal(
        s,
        work,
        np.full(len(work), 550.0),
        nwork=8,
        nback=4,
        steps=400,
        duration=5e7,
        lateral=False,
        constant=True,
        backing=back,
    )
    q = 250 / (1 / 16 + work / 1.7 + back / 0.8 + 1 / 8)
    exact = 300 + q * (1 / 8 + back / (2 * 4) / 0.8)
    equilibrium = thermal(s, work, np.full(len(work), 300.0), backing=back, steps=8)
    return {
        "geometry": geom,
        "surface_thermal": surface_thermal,
        "depth": depth,
        "time": time,
        "steady_series_outer_error": float(
            np.max(abs(long["temperature"][:, -1] - exact))
        ),
        "equilibrium_error": float(np.max(abs(equilibrium["temperature"] - 300))),
    }


def generate(out):
    rng = np.random.default_rng(SEED)
    params = rng.uniform(
        [0.95, 0.95, 0.95, 0.95, 460.0, 0.008, 0.0],
        [1.05, 1.05, 1.05, 1.05, 620.0, 0.035, 2 * np.pi],
        size=(20, 7),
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
            zone = np.eye(5)[c["zone"]]
            # Known static geometry/recession prescription and exposure as inputs, not lifetime prediction.
            x = np.c_[
                center,
                zone,
                c["remaining"],
                c["backing"],
                c["exposure"],
                np.broadcast_to(p, (len(center), len(p))),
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
        "case": "civil_stepped_shaft_lining",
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
        ax.set(title="Indicative stepped shaft surface", zlabel="Height (m)")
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
        fig.savefig(out / "shaft.png", dpi=140)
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
