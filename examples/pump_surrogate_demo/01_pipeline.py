#!/usr/bin/env python3
"""From DXF and the simulations to a surrogate that is trained, measured and verified — end to end, no code to write.

What this script shows:

  [1/6] the data        a folder of simulations described by a dataset.json (units, fields, design, split)
  [2/6] architectures   the table of available models, with the source of each one (PINNeAPPle / the reference operator framework)
  [3/6] the training    several architectures, the same wall-clock budget, repeated seeds, the leaderboard
  [4/6] the geometry the model never saw
  [5/6] the verification  the VeriPhysics gates on the prediction (and what cannot be asked)
  [6/6] the artifacts   what stays on disk for the next person to read

Usage:

    python examples/pump_surrogate_demo/01_pipeline.py                 # the demonstration corpus
    python examples/pump_surrogate_demo/01_pipeline.py --quick         # a rehearsal, ~30 s
    python examples/pump_surrogate_demo/01_pipeline.py --data my-folder/

For real data the folder needs a ``dataset.json`` in the ``pinneapple-open-dataset-v1`` format (there is a template
in ``dataset.example.json`` next to this script):

    my-folder/
      dataset.json
      cases/*.npz            (or .csv, or .vtk)  — one file per simulation
      geom/*.dxf             (optional)          — one outline per geometry

The script never touches the data: it reads, trains in memory, and writes only under ``_out/``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = Path(__file__).resolve().parent / "_out"


# =============================================================================================
# [1/6] the data
# =============================================================================================


def write_outline(path: Path, width: float, height: float, bulge: float) -> None:
    """A closed DXF outline (LWPOLYLINE) — the shape a CAD export gives for a volute."""
    points = []
    for i in range(64):
        angle = 2 * np.pi * i / 64
        points.append((width * (0.5 + 0.5 * np.cos(angle)),
                       height * (0.5 + 0.5 * np.sin(angle) + bulge * np.sin(angle) ** 2)))
    path.parent.mkdir(parents=True, exist_ok=True)
    body = f"0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n8\n0\n90\n{len(points)}\n70\n1\n"
    body += "".join(f"10\n{x:.6f}\n20\n{y:.6f}\n" for x, y in points)
    path.write_text(body + "0\nENDSEC\n0\nEOF\n", encoding="utf-8")


def generate_corpus(destination: Path, *, flow_rates: int = 4, side: int = 16) -> Path:
    """A 2-D centrifugal pump study: six volutes as DXF outlines, ``flow_rates`` operating points each.

    The fields are synthetic (a pressure that grows with rpm and falls with flow rate, modulated by the volute shape),
    but the *shape* of the data is a CFD export: a 2-D point mesh, the fields on it, a design vector (flow rate, rpm)
    per case and a DXF outline per geometry. Swapping this generator for the COMSOL export changes nothing after here.

    Two choices make the test the one of real use — a new volute at known operating points — instead of extrapolation:
    the same (flow rate, rpm) pairs appear on every geometry, and the split is explicit, with the extreme shapes in the
    training set and the test shape in the middle of the range the model saw."""
    folder = destination / "pump-demo"
    (folder / "cases").mkdir(parents=True, exist_ok=True)
    shapes = [(0.92, 0.74, -0.05), (0.96, 0.70, -0.02), (1.00, 0.66, 0.01),
              (1.05, 0.60, 0.05), (1.11, 0.55, 0.09), (1.18, 0.50, 0.13)]
    axis = np.linspace(0.0, 1.0, side)
    xx, yy = np.meshgrid(axis, axis)
    points = np.stack([xx.ravel(), yy.ravel()], axis=1)
    radius = np.hypot(points[:, 0] - 0.5, points[:, 1] - 0.5)
    cases = []
    for g, (width, height, bulge) in enumerate(shapes):
        name = f"volute_{chr(ord('a') + g)}"
        write_outline(folder / "geom" / f"{name}.dxf", width, height, bulge)
        for j in range(flow_rates):
            flow = 0.004 + 0.003 * j                         # m^3/s
            rpm = 1450.0 if j % 2 == 0 else 2250.0           # two regimes, the same on every geometry
            # the shape enters here: a wider, more bulged volute carries more pressure and more swirl
            scale = 0.85 + 0.6 * (width - 1.0) + 2.0 * bulge
            pressure = ((1.0e4 * flow * np.exp(-4.0 * radius ** 2)) * (rpm / 1450.0) * scale
                        + 240.0 * np.sin(2 * np.pi * points[:, 0]) * (flow / 0.01))
            u = 70.0 * flow * (rpm / 1450.0) * scale * np.sin(2 * np.pi * points[:, 1])
            v = 70.0 * flow * (rpm / 1450.0) * (0.5 + scale) * np.sin(2 * np.pi * points[:, 0])
            identifier = f"g{g}_q{j}"
            np.savez(folder / "cases" / f"{identifier}.npz", xy=points, p=pressure, u=u, v=v)
            cases.append({"id": identifier, "geometry_id": name, "path": f"cases/{identifier}.npz",
                          "design": {"flow_rate_m3s": flow, "rpm": rpm}})

    # extreme shapes (a, b, e, f) in training; the two inside ones in validation and test — interpolation in shape
    def ids(*letters: str) -> list[str]:
        return [c["id"] for c in cases if c["geometry_id"] in {f"volute_{letter}" for letter in letters}]

    manifest = {
        "schema": "pinneapple-open-dataset-v1",
        "name": "centrifugal-pump-demo",
        "description": f"six volutes × {flow_rates} flow rates — steady 2-D RANS (synthetic corpus of the demonstration)",
        "format": "npz",
        "coordinates": "xy",
        "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
        "design": ["flow_rate_m3s", "rpm"],
        "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
        "geometry": {"dxf": "geom/{geometry_id}.dxf"},
        "cases": cases,
        "splits": {"train": ids("a", "b", "e", "f"), "val": ids("c"), "test": ids("d")},
    }
    path = folder / "dataset.json"
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


# =============================================================================================
# [5/6] the verification — VeriPhysics on the prediction
# =============================================================================================


def verify(predicted: np.ndarray, reference: np.ndarray, fields: list[str], unit: str, *,
           tolerance: float, gates: tuple[str, ...] = ("accuracy",)) -> dict:
    """The VeriPhysics gates on the trained model, one per component of the field.

    What this block demonstrates is the package's rule: only a gate that can be asked is declared, and a declared gate
    that cannot be answered comes back as *not run*, with the reason — never as passed."""
    from pinneapple_data.schema.bundle import PhysicsDataBundle
    from pinneapple_data.schema.models import Field
    from pinneapple_veriphysics.surrogate_gates import run_surrogate_gates

    reports = {}
    for k, name in enumerate(fields):
        field = Field.from_array(name, predicted[:, k].astype(np.float64), unit=unit)
        bundle = PhysicsDataBundle.from_arrays({field.data.key: predicted[:, k].astype(np.float64)},
                                               fields=[field], source="trained model")
        reports[name] = run_surrogate_gates(bundle, reference=reference[:, k].astype(np.float64),
                                            field=name, model="surrogate", tolerance=tolerance,
                                            gates=tuple(gates))
    return reports


def verification_summary(reports: dict) -> tuple[str, list[str]]:
    """The verdict in the package's vocabulary: approved only when every requested gate passed."""
    lines, failed, not_asked = [], False, False
    for field, report in reports.items():
        for gate in report.results:
            if gate.passed is None:
                state, value = "not run", "—"
                not_asked = True
            elif gate.passed:
                state, value = "passed", f"{gate.value:.3g} ≤ {gate.tolerance:.3g}"
            else:
                state, value = "FAILED", f"{gate.value:.3g} > {gate.tolerance:.3g}"
                failed = True
            lines.append(f"    {field:<14} {gate.check_id:<13} {state:<14} {value:<22} {gate.detail}")
    verdict = "FAILED" if failed else "NOT ASSESSED" if not_asked else "APPROVED"
    return verdict, lines


# =============================================================================================
# the script
# =============================================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=None,
                        help="folder with the dataset.json of the study; without it the demonstration corpus is generated")
    parser.add_argument("--quick", action="store_true", help="fewer epochs and one seed (a rehearsal)")
    parser.add_argument("--architectures", default="transolver,geotransolver")
    parser.add_argument("--epochs", type=int, default=0, help="overrides the epoch cap")
    parser.add_argument("--seeds", default="", help="e.g. 0,1 — overrides the seeds")
    parser.add_argument("--budget", type=float, default=0.0, help="wall-clock seconds per model and seed")
    parser.add_argument("--tolerance", type=float, default=5e-2, help="tolerance of the accuracy gate")
    parser.add_argument("--gates", default="accuracy",
                        help="declared gates: accuracy, boundary, residual, conservation (comma separated)")
    args = parser.parse_args(argv)

    from pinneapple_arena.fieldbench import (
        ExperimentSettings,
        OpenDatasetSpec,
        catalog_architectures,
        run_experiment,
    )

    started = time.time()
    print("=" * 100)
    print("From DXF and the simulations to a surrogate that is trained, measured and verified")
    print("=" * 100)

    # -- [1/6] -----------------------------------------------------------------------------------
    print("\n[1/6] THE DATA")
    if args.data:
        path = Path(args.data)
        if path.is_dir():
            path = path / "dataset.json"
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        print("      no --data given: generating the demonstration corpus (same shape as a CFD export)")
        path = generate_corpus(OUT)
    spec = OpenDatasetSpec.load(path)
    manifest = spec.manifest()
    print(f"      {manifest['name']}: {manifest['n_cases']} simulations, "
          f"{len(manifest['geometry_ids'])} geometries")
    print(f"      split: train {manifest['splits']['train']}, validation {manifest['splits']['val']}, "
          f"test {manifest['splits']['test']}  (by geometry: the model never sees the same volute on both sides)")
    print(f"      outputs: {', '.join(manifest['fields'])}   units: "
          f"{', '.join(f'{k}={v}' for k, v in manifest['units'].items())}")
    design_channels = manifest["design_channels"]
    print(f"      design channels: {', '.join(design_channels[:4])}"
          + (f" (+{len(design_channels) - 4} from the DXF)" if len(design_channels) > 4 else ""))
    print(f"      data fingerprint: {manifest['fingerprint'][:32]}…")
    data = spec.build()
    print(f"      read: {len(data)} cases, {data[data.splits['train'][0]].n_points} points per case")

    # -- [2/6] -----------------------------------------------------------------------------------
    print("\n[2/6] THE ARCHITECTURES")
    catalog = {row["name"]: row for row in catalog_architectures()}
    requested = [name.strip() for name in args.architectures.split(",") if name.strip()]
    for name in requested:
        row = catalog.get(name)
        if row is None:
            print(f"      {name}: not in this installation")
            continue
        state = "ready" if row["available"] else f"unavailable ({row['reason'][:60]})"
        print(f"      {name:<15} source: {row['source']:<11} {state}")
        if row["best_for"]:
            print(f"      {'':<15} {row['best_for']}")
    requested = [name for name in requested if catalog.get(name, {}).get("available")]
    if not requested:
        print("      no architecture available — install 'nvidia-physicsnemo' for the PhysicsNeMo rows")
        return 1

    # -- [3/6] -----------------------------------------------------------------------------------
    epochs = args.epochs or (12 if args.quick else 60)
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip()) or (0,)
    budget = args.budget or (20.0 if args.quick else 120.0)
    print(f"\n[3/6] THE TRAINING — {len(requested)} architectures × {len(seeds)} seed(s), "
          f"up to {epochs} epochs and {budget:g} s per model")
    if args.quick:
        print(f"      (quick mode: {epochs} epochs and {budget:g} s per model — everything below holds for THIS budget; "
              "the number of a model trained for real comes without --quick)")
    result = run_experiment(spec, architectures=requested,
                            settings=ExperimentSettings(epochs=epochs, seeds=seeds, budget_seconds=budget,
                                                        n_boot=400, max_nodes=1200),
                            out_dir=Path(path).parent / "runs", save_predictions=True)
    print()
    for line in result["table"].splitlines():
        print(f"      {line}")
    best = next((row for row in result["rows"] if row["rel_l2_mean"] is not None), None)
    if best is None:
        print("      no architecture finished training")
        return 1
    if best.get("stalled"):
        # the leaderboard number is not enough: a prediction that barely moves is the mean of the training data, and
        # its relative L2 measures how easy the field is to guess, not what the model learned
        print(f"      WARNING: the prediction of {best['architecture']} barely varies "
              f"(spread {best['pred_spread']:.3g} of the reference field): the model learned the mean. "
              "The error below does not describe a usable model — more epochs, another scale, or another target.")

    # -- [4/6] -----------------------------------------------------------------------------------
    print(f"\n[4/6] THE GEOMETRY THE MODEL NEVER SAW — error per test case ({best['architecture']})")
    trials = [t for t in result["trials"]
              if t["architecture"] == best["architecture"] and t.get("status") == "ok"]
    geometry_of = {str(c["id"]): str(c.get("geometry_id") or c["id"]) for c in spec.cases}
    for i, case in enumerate(data.splits["test"]):
        errors = [t["per_geometry"][i] for t in trials if t.get("per_geometry")]
        if not errors:
            continue
        error = float(np.mean(errors))
        bar = "█" * max(1, int(error * 100))
        print(f"      {case:<10} geometry {geometry_of.get(case, '?'):<12} {error * 100:5.1f} %  {bar}")

    # -- [5/6] -----------------------------------------------------------------------------------
    print(f"\n[5/6] THE VERIFICATION (VeriPhysics) — gates on the prediction, tolerance {args.tolerance:.1%}")
    # the prediction is the one from the model on the leaderboard, read from the file the experiment wrote — not a
    # model retrained here, which would be another model with the same configuration
    stored = result["paths"].get("predictions")
    if not stored:
        print("      the experiment wrote no predictions; run with a writable output folder")
        return 1
    saved = np.load(stored)
    test_cases = data.splits["test"]
    channels = len(spec.fields)
    predicted = np.concatenate([np.asarray(saved[f"{best['architecture']}__{i}"]).reshape(-1, channels)
                                for i in range(len(test_cases))], axis=0)
    reference = np.concatenate([data[case].target().reshape(-1, channels) for case in test_cases], axis=0)
    field_names = list(spec.fields)
    unit = spec.units.get(field_names[0], "1")
    gates = tuple(g.strip() for g in args.gates.split(",") if g.strip())
    reports = verify(predicted, reference, field_names, unit, tolerance=args.tolerance, gates=gates)
    verdict, lines = verification_summary(reports)
    print(f"      model: {best['architecture']} (seed {seeds[0]}), the one on the leaderboard above")
    for line in lines:
        print(line)
    print(f"      -> verdict: {verdict}")
    if verdict != "APPROVED":
        print("         (a gate that could not be asked is not approved — that is the rule of VeriPhysics;")
        print(f"          and the tolerance is the engineering one: --tolerance {args.tolerance} is what was declared)")

    # -- [6/6] -----------------------------------------------------------------------------------
    print("\n[6/6] WHAT STAYS ON DISK")
    for key, where in sorted(result["paths"].items()):
        print(f"      {key:<12} {where}")
    print(f"\n      total time: {time.time() - started:.1f} s")
    print("\n" + "=" * 100)
    print("How this runs on real data: point --data at the folder with the dataset.json")
    print("(template in examples/pump_surrogate_demo/dataset.example.json) and the rest is the same command.")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
