"""Command line of the field-surrogate lab: list the architectures, check a dataset, run an experiment.

    python -m pinneapple_arena.fieldbench architectures
    python -m pinneapple_arena.fieldbench validate bench/pump/dataset.json
    python -m pinneapple_arena.fieldbench run bench/pump/dataset.json \\
        --architectures geotransolver,transolver,pointnet --epochs 60 --seeds 0,1,2 --budget 900 --out runs/pump

``validate`` exits 1 when the description would mislead a run, so it can sit in front of a campaign. ``run`` writes
``config.json``, ``metrics.json``, ``leaderboard.md`` and ``report.md`` in ``--out`` and prints the leaderboard.
"""
from __future__ import annotations

import argparse
import sys

__all__ = ["main"]


def _architectures(args: argparse.Namespace) -> int:
    from .library import catalog

    rows = catalog(scale=args.scale)
    width = max(len(r["name"]) for r in rows) if rows else 10
    print(f"{'name'.ljust(width)}  {'source':<11} {'family':<14} available  what it is for")
    for row in rows:
        available = "yes" if row["available"] else f"no ({row['reason'][:70]})"
        print(f"{row['name'].ljust(width)}  {row['source']:<11} {row['family']:<14} {available:<10} "
              f"{row['best_for'] or row['notes'][:60]}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    from .dataset import OpenDatasetError, OpenDatasetSpec

    try:
        spec = OpenDatasetSpec.load(args.dataset)
    except OpenDatasetError as exc:
        print(exc)
        return 1
    manifest = spec.manifest()
    print(f"{spec.name}: {manifest['n_cases']} case(s), {len(manifest['geometry_ids'])} geometry id(s)")
    print(f"  splits: {manifest['splits']}")
    print(f"  design: {', '.join(spec.design) or 'none'}")
    if spec.geometry:
        extra = [name for name in spec.design_channel_names() if name not in spec.design]
        print(f"  geometry: {spec.geometry.get('dxf')} -> {len(extra)} shape channel(s) ({', '.join(extra[:4])}…)")
    print(f"  fields: {', '.join(spec.fields)}")
    print(f"  units:  {', '.join(f'{k}={v}' for k, v in spec.units.items())}")
    print(f"  fingerprint: {manifest['fingerprint']}")
    return 0


def _geometry(args: argparse.Namespace) -> int:
    from .geometry import DESCRIPTOR_NAMES, boundary_points, read_outline, shape_descriptor

    outline = read_outline(args.path)
    descriptor = shape_descriptor(outline)
    print(f"{args.path}: {outline.n_polylines} polyline(s), {outline.n_vertices} vertices")
    if outline.ignored:
        print(f"  not read: {', '.join(f'{k} x{v}' for k, v in sorted(outline.ignored.items()))}")
    for name in DESCRIPTOR_NAMES:
        print(f"  {name:<22} {descriptor[name]:.6g}")
    if args.points:
        points = boundary_points(outline, args.points, scale=args.scale)
        print(f"  boundary points ({args.points}, scale {args.scale!r}): {points.shape}")
        print("  " + "  ".join(f"({x:.3f}, {y:.3f})" for x, y in points[:5]) + ("  …" if len(points) > 5 else ""))
    return 0


def _benchmarks(args: argparse.Namespace) -> int:
    from .presets import describe, preset

    if args.dataset:
        one = preset(args.dataset)
        print(f"{one.name} ({one.dataset_id}) — {one.status}, {one.domain}")
        print(f"  splits:  {', '.join(one.splits)}")
        print(f"  outputs: {', '.join(one.outputs)}")
        print(f"  scoring: {one.metric_note}")
        if one.data_note:
            print(f"  data:    {one.data_note}")
        return 0
    print(describe(only_open=args.open_only))
    return 0


def _run(args: argparse.Namespace) -> int:
    from .dataset import OpenDatasetSpec
    from .experiment import ExperimentSettings, run_experiment

    spec = OpenDatasetSpec.load(args.dataset)
    settings = ExperimentSettings(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience,
        seeds=tuple(int(s) for s in args.seeds.split(",") if s.strip()), budget_seconds=args.budget,
        scale=args.scale, device=args.device, n_boot=args.n_boot, max_nodes=args.max_nodes)
    names = [n.strip() for n in args.architectures.split(",") if n.strip()] if args.architectures else None
    result = run_experiment(spec, architectures=names, settings=settings, out_dir=args.out,
                            save_predictions=args.save_predictions)
    print(result["table"])
    if result["paths"]:
        print("\nwritten:")
        for key, path in sorted(result["paths"].items()):
            print(f"  {key}: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pinneapple_arena.fieldbench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_arch = sub.add_parser("architectures", help="list the model rows and whether they build here")
    p_arch.add_argument("--scale", default="small", choices=("small", "paper"))
    p_arch.set_defaults(func=_architectures)

    p_val = sub.add_parser("validate", help="check a dataset.json against the open dataset contract")
    p_val.add_argument("dataset")
    p_val.set_defaults(func=_validate)

    p_geo = sub.add_parser("geometry", help="read a 2-D DXF: the shape descriptor, and optionally boundary points")
    p_geo.add_argument("path")
    p_geo.add_argument("--points", type=int, default=0, help="also resample the outline to this many points")
    p_geo.add_argument("--scale", default="chord", choices=("chord", "raw"))
    p_geo.set_defaults(func=_geometry)

    p_bench = sub.add_parser("benchmarks", help="the FluidsBench datasets, their splits and how they are scored")
    p_bench.add_argument("dataset", nargs="?", default="", help="one dataset by id; without it, the whole table")
    p_bench.add_argument("--open-only", action="store_true", help="only the ones accepting submissions")
    p_bench.set_defaults(func=_benchmarks)

    p_run = sub.add_parser("run", help="train every requested architecture on a dataset and file the result")
    p_run.add_argument("dataset")
    p_run.add_argument("--architectures", default="", help="comma separated; default is every row")
    p_run.add_argument("--epochs", type=int, default=60)
    p_run.add_argument("--batch-size", type=int, default=1)
    p_run.add_argument("--lr", type=float, default=1e-3)
    p_run.add_argument("--patience", type=int, default=15)
    p_run.add_argument("--seeds", default="0,1,2")
    p_run.add_argument("--budget", type=float, default=None, help="wall-clock seconds per model and seed")
    p_run.add_argument("--scale", default="small", choices=("small", "paper"))
    p_run.add_argument("--device", default=None)
    p_run.add_argument("--n-boot", type=int, default=2000)
    p_run.add_argument("--max-nodes", type=int, default=None, help="subsample every geometry to this many points")
    p_run.add_argument("--out", default="")
    p_run.add_argument("--save-predictions", action="store_true")
    p_run.set_defaults(func=_run)

    args = parser.parse_args(argv)
    if hasattr(args, "out"):
        args.out = args.out or None
    return int(args.func(args))


if __name__ == "__main__":                                   # pragma: no cover
    sys.exit(main())
