"""Runnable civil hull plating FEA and optional native LPM dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pinneapple_simulation.naval.hull_panel import (
    HullPanel,
    compare_hull_panel,
    hull_panel_lpm_case,
    hull_panel_lpm_problem,
    solve_hull_panel,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=["solidfem", "calculix", "both"], default="solidfem")
    parser.add_argument("--length", type=float, default=1.2)
    parser.add_argument("--height", type=float, default=0.6)
    parser.add_argument("--thickness", type=float, default=0.02)
    parser.add_argument("--depth-top", type=float, default=2)
    parser.add_argument("--cells", nargs=3, type=int, default=(12, 8, 2))
    parser.add_argument("--lpm-dataset", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    p = HullPanel(
        length_m=args.length,
        height_m=args.height,
        thickness_m=args.thickness,
        depth_top_m=args.depth_top,
        cells=tuple(args.cells),
    )
    if args.backend == "both":
        out = compare_hull_panel(p, native_workdir=args.out / "native")
        for b in ("solidfem", "calculix"):
            out[b].save(args.out / b)
        (args.out / "comparison.json").write_text(json.dumps(out["comparison"], indent=2) + "\n")
    else:
        result = solve_hull_panel(
            p,
            backend=args.backend,
            native_workdir=args.out / "native" if args.backend == "calculix" else None,
        )
        result.save(args.out / args.backend)
    if args.lpm_dataset:
        import pinneapple as pp

        backend = "solidfem" if args.backend == "both" else args.backend
        pp.lpm.generate_dataset(
            hull_panel_lpm_problem(backend=backend),
            args.out / "lpm",
            n_geometries=2,
            conditions_per_geometry=2,
            seed=42,
            simulate=lambda spec: hull_panel_lpm_case(
                spec, cells=tuple(args.cells), backend=backend
            ),
        )
    print(args.out)


if __name__ == "__main__":
    main()
