"""Bring your own simulations: a folder, a dataset.json, three architectures and one filed experiment.

The point of the example is the shape of the work, not the numbers: a person outside the project writes a data
description (units, design parameters, fields, split), picks architectures by name — including the ones bridged from
the reference operator framework, which are used, not reimplemented — and gets a leaderboard, a config, the raw trials and a report on
disk. Here the corpus is generated, so the example runs anywhere and in seconds; the same code reads a real one.

    python examples/open_surrogate_lab/01_bring_your_own_dataset.py

What it prints: the dataset's manifest, the architecture table with the source of every row, and the leaderboard.
What it writes: ``experiments/open_surrogate_lab/pump/`` — the generated corpus, and under ``runs/`` the experiment
(config.json, metrics.json, leaderboard.md, report.md).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pinneapple_arena.fieldbench import (  # noqa: E402
    ExperimentSettings,
    OpenDatasetSpec,
    catalog_architectures,
    run_experiment,
)

ROOT = REPO_ROOT / "examples" / "open_surrogate_lab" / "_out" / "pump"


def write_outline(path: Path, *, width: float, height: float, bulge: float) -> None:
    """A closed 2-D outline as an LWPOLYLINE — the shape a CAD package exports for a volute."""
    points = []
    for i in range(48):
        angle = 2 * np.pi * i / 48
        points.append((width * (0.5 + 0.5 * np.cos(angle)), height * (0.5 + 0.5 * np.sin(angle) + bulge * np.sin(angle) ** 2)))
    path.parent.mkdir(parents=True, exist_ok=True)
    body = f"0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n8\n0\n90\n{len(points)}\n70\n1\n"
    body += "".join(f"10\n{x:.6f}\n20\n{y:.6f}\n" for x, y in points)
    path.write_text(body + "0\nENDSEC\n0\nEOF\n", encoding="utf-8")


def write_corpus(root: Path = ROOT, *, cases: int = 9, geometries: int = 3, points: int = 160) -> Path:
    """A two-speed, three-volute sweep: 2-D points, pressure and velocity, and the design vector on every node.

    The three volutes also exist as DXF outlines, so the geometry block gives every case its shape channels without
    anyone having to tabulate a shape parameter by hand."""
    (root / "cases").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    shapes = [(1.0, 0.6, 0.0), (1.2, 0.5, 0.08), (0.9, 0.75, -0.05)]
    entries = []
    for i in range(cases):
        name = f"volute_{chr(ord('a') + i % geometries)}"
        if i < geometries:
            write_outline(root / "geom" / f"{name}.dxf", width=shapes[i % geometries][0],
                          height=shapes[i % geometries][1], bulge=shapes[i % geometries][2])
        xy = rng.uniform(0.0, 1.0, (points, 2))
        flow = 0.005 + 0.004 * (i % 3)                       # m^3/s
        rpm = 1450.0 + 800.0 * (i // 3)
        radius = np.hypot(xy[:, 0] - 0.5, xy[:, 1] - 0.5)
        # a field with an operating point in it: a pressure that rises with rpm and falls with flow, a swirl
        pressure = 1.0e4 * flow * np.exp(-4.0 * radius ** 2) + rpm / 100.0 + 200.0 * np.sin(3 * xy[:, 0])
        u = 100.0 * flow * np.cos(2 * np.pi * xy[:, 1]) * rpm / 1450.0
        v = 100.0 * flow * np.sin(2 * np.pi * xy[:, 0]) * rpm / 1450.0
        np.savez(root / "cases" / f"c{i}.npz", xy=xy, p=pressure, u=u, v=v)
        entries.append({"id": f"c{i}", "geometry_id": name,
                        "path": f"cases/c{i}.npz", "design": {"flow_rate_m3s": flow, "rpm": rpm}})
    manifest = {
        "schema": "pinneapple-open-dataset-v1",
        "name": "pump-toy",
        "description": "three volutes at two shaft speeds, flow rate swept — steady, 2-D, generated for the example",
        "format": "npz",
        "coordinates": "xy",
        "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
        "design": ["flow_rate_m3s", "rpm"],
        "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
        "geometry": {"dxf": "geom/{geometry_id}.dxf"},
        "cases": entries,
        "splits": {"fractions": [0.67, 0.17, 0.16], "by": "geometry", "seed": 0},
    }
    path = root / "dataset.json"
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


def main() -> None:
    path = write_corpus()
    spec = OpenDatasetSpec.load(path)
    manifest = spec.manifest()
    print(f"{manifest['name']}: {manifest['n_cases']} cases, splits {manifest['splits']}, "
          f"{len(manifest['design_channels'])} design channels ({', '.join(manifest['design_channels'][:3])}…)")
    print(f"fingerprint {manifest['fingerprint'][:16]}…\n")

    print("architectures (name, source, available):")
    for row in catalog_architectures():
        print(f"  {row['name']:<16} {row['source']:<11} {'yes' if row['available'] else 'no — ' + row['reason'][:60]}")

    available = {row["name"] for row in catalog_architectures() if row["available"]}
    wanted = [name for name in ("geotransolver", "transolver", "pointnet") if name in available]
    print(f"\nrunning: {', '.join(wanted)}\n")
    result = run_experiment(spec, architectures=wanted,
                            settings=ExperimentSettings(epochs=12, seeds=(0,), budget_seconds=20.0, n_boot=200),
                            out_dir=path.parent / "runs")
    print(result["table"])
    print("\nwritten:")
    for key, where in sorted(result["paths"].items()):
        print(f"  {key}: {where}")
    print("\nThe numbers of a 12-epoch run on 160 points are not a claim about these architectures — they are what "
          "the file says. Raise --epochs and the seed list before reading the order as a ranking.")


if __name__ == "__main__":
    main()
