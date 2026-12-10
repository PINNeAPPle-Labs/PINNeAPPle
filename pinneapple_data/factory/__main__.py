"""``python -m pinneapple_data.factory``: the matrix, a recommendation, a plan, and the check of a plan.

    python -m pinneapple_data.factory matrix
    python -m pinneapple_data.factory spaces
    python -m pinneapple_data.factory recommend --physics cfd --dimension 3 --transient --fidelity high
    python -m pinneapple_data.factory plan --space pipe --n 100 --seed 7 --out runs/pipe --commercial
    python -m pinneapple_data.factory verify runs/pipe

``plan`` exits 1 when no solver answers the request or a licence forbids the use; ``verify`` exits 1 when the tree no
longer matches its manifest, and prints what moved.
"""
from __future__ import annotations

import argparse
import json
import sys

from .design import DesignError
from .manifest import ManifestError
from .plan import plan, verify
from .solvers import COST, FIDELITY, Need, matrix_table, recommend
from .spaces import SPACES, LicenseError, check_use, space


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m pinneapple_data.factory",
                                description="The dataset factory: designs, solver choice and the manifest.")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("matrix", help="the capability matrix of the solvers, with what is installed here")
    sub.add_parser("spaces", help="the design spaces the factory ships, with their licences")

    r = sub.add_parser("recommend", help="rank the solvers against a request, with the reason beside every row")
    r.add_argument("--physics", required=True)
    r.add_argument("--dimension", type=int, default=3)
    r.add_argument("--transient", action="store_true")
    r.add_argument("--multiphase", action="store_true")
    r.add_argument("--contact", action="store_true")
    r.add_argument("--fidelity", choices=FIDELITY, default="high")
    r.add_argument("--max-cost", choices=COST, default="hours")
    r.add_argument("--licence", action="append", default=None, help="an accepted licence; repeatable")
    r.add_argument("--installed-only", action="store_true")
    r.add_argument("--json", action="store_true")

    pl = sub.add_parser("plan", help="sample the designs, choose the backend, write the table and the manifest")
    pl.add_argument("--space", required=True, choices=sorted(SPACES))
    pl.add_argument("--physics", default=None, help="the physics the cases ask for (default: the space's own)")
    pl.add_argument("--dimension", type=int, default=3)
    pl.add_argument("--transient", action="store_true")
    pl.add_argument("--fidelity", choices=FIDELITY, default=None,
                    help="what the answer has to be worth; the space's own default when omitted")
    pl.add_argument("--n", type=int, default=100)
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--method", choices=("sobol", "lhs"), default="sobol")
    pl.add_argument("--out", required=True)
    pl.add_argument("--commercial", action="store_true", help="the dataset will be used commercially")
    pl.add_argument("--installed-only", action="store_true", help="only a backend this machine can run now")

    v = sub.add_parser("verify", help="check a plan's folder against its manifest")
    v.add_argument("folder")
    return p


#: what each shipped space is asked for when the command line does not say: the pipe and the fin are answered by the
#: closed-form analyses, the disc needs a field solver
_DEFAULT_PHYSICS = {"pipe": "pipe", "fin": "fin", "perforated_disc": "cfd"}
_DEFAULT_FIDELITY = {"pipe": "analytical", "fin": "analytical", "perforated_disc": "high"}
_DEFAULT_COST = {"pipe": "seconds", "fin": "seconds", "perforated_disc": "hours"}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    if args.command == "matrix":
        print(matrix_table())
        return 0

    if args.command == "spaces":
        for spec in SPACES.values():
            print(f"| {spec.name} | {spec.licence} | {'yes' if spec.commercial_ok else 'no'} | "
                  f"{spec.space.dimension} | {spec.description} |")
        return 0

    if args.command == "recommend":
        need = Need(physics=args.physics, dimension=args.dimension, transient=args.transient,
                    multiphase=args.multiphase, contact=args.contact, fidelity=args.fidelity,
                    max_cost=args.max_cost, licences=tuple(args.licence or ("any",)),
                    requires_installed=args.installed_only)
        rec = recommend(need)
        print(json.dumps(rec.to_dict(), indent=1) if args.json else rec.explain())
        return 0 if rec.chosen else 1

    if args.command == "plan":
        spec = space(args.space)
        try:
            check_use(spec, commercial=args.commercial)
        except LicenseError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 1
        need = Need(physics=args.physics or _DEFAULT_PHYSICS.get(spec.name, "pde"),
                    dimension=args.dimension, transient=args.transient,
                    fidelity=args.fidelity or _DEFAULT_FIDELITY.get(spec.name, "high"),
                    max_cost=_DEFAULT_COST.get(spec.name, "hours"), requires_installed=args.installed_only)
        try:
            manifest = plan(spec.space, need, n=args.n, seed=args.seed, out_dir=args.out, factory=spec.name,
                            method=args.method)
        except (DesignError, ManifestError) as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 1
        print(f"wrote {args.out}/designs.csv and {args.out}/manifest.json "
              f"({len(manifest.designs)} designs, backend {manifest.solvers.get('chosen')}, "
              f"digest {manifest.digest()[:12]})")
        return 0

    if args.command == "verify":
        try:
            problems = verify(args.folder)
        except ManifestError as exc:
            print(f"cannot verify: {exc}", file=sys.stderr)
            return 1
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        print(f"{args.folder}: every recorded file still hashes to what the manifest says")
        return 0

    return 2                                  # pragma: no cover - argparse refuses an unknown command first


if __name__ == "__main__":                    # pragma: no cover
    raise SystemExit(main())
