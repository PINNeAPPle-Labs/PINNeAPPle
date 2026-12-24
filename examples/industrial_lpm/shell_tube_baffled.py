"""Native row-mixed baffled TEMA-E-like shell-and-tube research LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_systems.process_components.shell_tube_baffled import (
    LIMITATIONS,
    BaffledShellTubeConfig,
    audit,
    solve,
    tube_layout,
)

CASE_NAME = "shell_tube_cooler_baffled"
FIELDS = {"temperature_k": "K", "startup_temperature_k": "K", "path_pressure_loss_pa": "Pa"}


def config_for(g, o):
    return BaffledShellTubeConfig(
        **g,
        **o,
        n_tubes=160,
        n_baffles=12,
        axial_subcells=2,
        shell_subcells=2,
        time_s=30.0,
        time_steps=60,
    )


def surface_samples(c):
    """Actual layout rings and hole-masked alternating baffle-plane samples.

    Geometry-only context, not a fluid mesh or solid-shell stress model.
    """
    centers, _, _, _ = tube_layout(c)
    points = []
    normals = []
    group = []
    theta = np.arange(8) * 2 * np.pi / 8
    for y, z in centers:
        for x in (0.0, c.length_m):
            for a in theta:
                points.append((x, y + c.tube_od_m / 2 * np.cos(a), z + c.tube_od_m / 2 * np.sin(a)))
                normals.append((0.0, np.cos(a), np.sin(a)))
                group.append("tube_outer")
    for x in np.linspace(0.0, c.length_m, 5):
        for a in np.arange(48) * 2 * np.pi / 48:
            points.append((x, c.shell_id_m / 2 * np.cos(a), c.shell_id_m / 2 * np.sin(a)))
            normals.append((0.0, -np.cos(a), -np.sin(a)))
            group.append("shell_inner")
    yy, zz = np.meshgrid(
        np.linspace(-c.shell_id_m / 2, c.shell_id_m / 2, 27),
        np.linspace(-c.shell_id_m / 2, c.shell_id_m / 2, 27),
    )
    yz = np.column_stack((yy.ravel(), zz.ravel()))
    rad = np.linalg.norm(yz, axis=1)
    distance = np.min(np.linalg.norm(yz[:, None, :] - centers[None, :, :], axis=-1), axis=1)
    keep = (rad < c.shell_id_m / 2) & (distance > c.tube_od_m / 2 + 0.0008)
    for b in range(c.n_baffles):
        sign = 1 if b % 2 == 0 else -1
        p = yz[keep & (sign * yz[:, 0] < c.shell_id_m * (0.5 - c.baffle_cut))]
        for y, z in p:
            points.append(((b + 1) * c.baffle_spacing_m, y, z))
            normals.append((1.0, 0.0, 0.0))
            group.append("segmental_baffle")
    return np.asarray(points), np.asarray(normals), np.asarray(group)


def training_surface_indices(points, groups, c):
    """Deterministic, geometry-only stratification before any fit or metrics.

    Every physical tube has one outer-wall point at each end, each shell
    ring has eight points, and each actual baffle plane has twelve points.
    Full surface geometry is archived separately; all native query targets
    remain untouched. This limits the attention cost of surface context.
    """
    tube = np.flatnonzero(groups == "tube_outer").reshape(c.n_tubes, 16)
    chosen = [tube[:, [0, 12]].ravel()]
    for group, count in (("shell_inner", 8), ("segmental_baffle", 12)):
        ids = np.flatnonzero(groups == group)
        for x in np.unique(points[ids, 0]):
            ring = ids[points[ids, 0] == x]
            if len(ring) < count:
                raise ValueError(f"Insufficient surface coverage for {group} at {x}")
            chosen.append(ring[np.linspace(0, len(ring) - 1, count, dtype=int)])
    out = np.concatenate(chosen)
    if len(np.unique(out)) != len(out):
        raise ValueError("Duplicate stratified surface indices")
    return out


def get_targets(r):
    return np.column_stack(
        (r["steady_temperature_k"], r["temperature_k"][-1], r["pressure_loss_pa"])
    )


def simulate_native(g, o, folder, *, config=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o) if config is None else config
    r = solve(c)
    diag = audit(c, r)
    q = r["query_m"]
    target = get_targets(r)
    p, n, groups = surface_samples(c)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=groups,
        training_surface_indices=training_surface_indices(p, groups, c),
        tube_centers_yz_m=r["centers"],
        baffle_x_m=np.arange(1, c.n_baffles + 1) * c.baffle_spacing_m,
    )
    np.savez_compressed(folder / "native_fields.npz", **r, target=target)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle conservative sparse row-mixed upwind thermal network, two-pass header mixing",
                "configuration": asdict(c),
                "diagnostics": diag,
                "scope": LIMITATIONS,
                "geometry_semantics": "physical shell/tube lattice and hole-masked baffle surfaces; bulk row CV representative coordinates, not fluid or solid CFD mesh",
                "pressure_semantics": "Bell-Delaware aggregate shell pressure and Darcy tube loss + illustrative minor term; cumulative allocated path loss, not local 3D pressure",
                "geometry_encoding": "Two outer-wall points per physical tube (both axial ends), eight per shell ring, twelve per physical baffle plane; full raw geometry and every native query retained.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return p, n, q, target


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {name: a[name] for name in a.files if name != "target"}
        expected = get_targets(r)
        if (
            not np.allclose(q, r["query_m"], rtol=1e-6, atol=1e-8)
            or not np.allclose(target, expected, rtol=1e-6, atol=1e-6)
            or not np.array_equal(a["target"], expected)
        ):
            raise ValueError("Native target/geometry mismatch")
        return audit(c, r)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil baffled two-pass shell-and-tube cooler",
        domain="thermal process engineering",
        fields=FIELDS,
        field_scale=(50.0, 50.0, 20000.0),
        characteristic_length_m=4.9,
        tolerance=0.15,
        geometry_params={
            "shell_id_m": (0.49, 0.55),
            "tube_od_m": (0.018, 0.0195),
            "tube_wall_m": (0.0014, 0.0018),
            "pitch_ratio": (1.22, 1.29),
            "length_m": (4.2, 5.0),
            "baffle_cut": (0.22, 0.28),
        },
        operating_params={
            "hot_mass_kg_s": (16.0, 24.0),
            "cold_mass_kg_s": (20.0, 28.0),
            "hot_inlet_k": (316.0, 330.0),
            "cold_inlet_k": (296.0, 307.0),
            "wall_k_w_mk": (40.0, 60.0),
            "hot_fouling_m2k_w": (4e-5, 1.5e-4),
            "cold_fouling_m2k_w": (8e-5, 2.4e-4),
        },
        reference={
            "name": "Conservative row/baffle thermal network with explicit two-pass header",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        x, n, q, t = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        with np.load(Path(native_dir) / spec.label / "geometry.npz", allow_pickle=False) as a:
            idx = a["training_surface_indices"]
        return pp.lpm.case(spec, points=x[idx], normals=n[idx], query=q, target=t)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = replace(BaffledShellTubeConfig(), time_s=30.0, time_steps=120)
    configs = {
        "coarse": replace(c, axial_subcells=1, shell_subcells=1),
        "medium": replace(c, axial_subcells=2, shell_subcells=2),
        "fine": replace(c, axial_subcells=4, shell_subcells=4),
        "medium_dt_1": replace(c, axial_subcells=2, shell_subcells=2, time_steps=30),
        "medium_dt_2": replace(c, axial_subcells=2, shell_subcells=2, time_steps=60),
    }
    out = {}
    for label, conf in configs.items():
        _, _, q, t = simulate_native({}, {}, folder / label, config=conf)
        result = audit_native(folder / label / "native_fields.npz", {}, {}, q, t, config=conf)
        with np.load(folder / label / "native_fields.npz", allow_pickle=False) as z:
            out_ids = z["outlet_ids"]
            mt = z["temperature_k"][-1]
            flow = z["capacity_rate_w_k"]
            result["startup_hot_outlet_k"] = float(mt[out_ids[0]])
            result["startup_cold_outlet_k"] = float(
                mt[out_ids[1:]] @ flow[out_ids[1:]] / flow[out_ids[1:]].sum()
            )
        out[label] = {
            "axial_subcells": conf.axial_subcells,
            "shell_subcells": conf.shell_subcells,
            "dt_s": conf.time_s / conf.time_steps,
            **result,
        }
        (folder / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out
