"""Run the explicit native guided automotive safety material-coupon impact demonstration."""

from __future__ import annotations

import argparse
import json

from pinneapple_simulation.external_solvers.calculix.automotive_impact import (
    GuidedImpact,
    run_guided_impact,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="new output directory")
    parser.add_argument("--speed", type=float, default=2.0, help="initial speed, m/s")
    parser.add_argument(
        "--young-modulus", type=float, default=1e8, help="synthetic elastic modulus, Pa"
    )
    parser.add_argument("--density", type=float, default=1000.0, help="density, kg/m³")
    parser.add_argument("--nx", type=int, default=20)
    parser.add_argument("--dt", type=float, default=1e-6, help="maximum explicit increment, s")
    parser.add_argument("--period", type=float, default=0.001, help="ending time, s")
    parser.add_argument("--output-every", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    cfg = GuidedImpact(
        speed=args.speed,
        young_modulus=args.young_modulus,
        density=args.density,
        nx=args.nx,
        max_time_increment=args.dt,
        end_time=args.period,
        output_every=args.output_every,
    )
    result = run_guided_impact(cfg, args.out, threads=args.threads)
    print(json.dumps(result.metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
