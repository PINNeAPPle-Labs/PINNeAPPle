"""``python -m pinneapple_arena.aiphysics`` -- list the accepted problems, inspect one, check or pack an archive.

    python -m pinneapple_arena.aiphysics list                       # every accepted benchmarkId, its case count
    python -m pinneapple_arena.aiphysics show airfrans-scarce       # inputs, scored names, metric
    python -m pinneapple_arena.aiphysics check submission.tar.gz    # contract check, exit 1 on any error
    python -m pinneapple_arena.aiphysics pack submission/ -o submission.tar.gz
    python -m pinneapple_arena.aiphysics scaffold airfrans-scarce submission/ \\
        --display-name mgn-v1 --architecture MeshGraphNet
"""
from __future__ import annotations

import argparse
import json
import sys

from .archive import check_archive, pack_directory
from .plugin import write_scaffold
from .problems import ARCHIVE_LIMIT_BYTES, PLATFORM, REJECTED, get, problem_ids

__all__ = ["main"]


def _list(_args: argparse.Namespace) -> int:
    rows = [("benchmarkId", "problem", "cases", "archive", "layout")]
    for ids in problem_ids().values():
        for benchmark_id in ids:
            benchmark = get(benchmark_id)
            rows.append((benchmark.id, benchmark.problem, str(benchmark.cases or "-"), benchmark.train_archive,
                         benchmark.layout))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
    print(f"\n{len(rows) - 1} accepted ids across {len(problem_ids())} problems; "
          f"archive limit {ARCHIVE_LIMIT_BYTES / 1e6:.0f} MB compressed; reference job: {PLATFORM['gpu']}, "
          f"{PLATFORM['ram_gb']} GB RAM, {PLATFORM['vcpu']} vCPU")
    print("not accepted: " + ", ".join(sorted(REJECTED)))
    return 0


def _show(args: argparse.Namespace) -> int:
    benchmark = get(args.benchmark_id)
    if args.json:
        print(json.dumps(benchmark.as_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"{benchmark.id} -- {benchmark.title} ({benchmark.category})")
    print(f"  split: {benchmark.split}; cases: {benchmark.cases}; train archive: {benchmark.train_archive}")
    print("  inputs: " + (", ".join(f"{i.name} [{i.unit}]" if i.unit else i.name for i in benchmark.inputs) or "-"))
    print("  fields (written as <name>_pred): " + (", ".join(benchmark.fields) or "-"))
    print("  globals: " + (", ".join(benchmark.globals) or "-"))
    print(f"  metric: {benchmark.metric}")
    if benchmark.notes:
        print(f"  notes: {benchmark.notes}")
    for page, names in benchmark.alternatives:
        print(f"  other spelling on {page}: {', '.join(names)}")
    return 0


def _check(args: argparse.Namespace) -> int:
    report = check_archive(args.archive, benchmark_id=args.benchmark_id)
    print(report)
    if args.json_out:
        report.write(args.json_out)
        print(f"report written to {args.json_out}")
    return 0 if report.ok else 1


def _pack(args: argparse.Namespace) -> int:
    path, report = pack_directory(args.directory, args.output)
    print(report)
    return 0 if report.ok else 1


def _scaffold(args: argparse.Namespace) -> int:
    scaffold = write_scaffold(
        args.dest, args.benchmark_id, display_name=args.display_name, architecture=args.architecture,
        summary=args.summary, training_time_seconds=args.training_time_seconds, hardware_summary=args.hardware,
        hardware_details=args.hardware_details, overwrite=args.force)
    print(f"scaffold for {scaffold.benchmark_id} written to {scaffold.root}")
    print(f"  inputs: {', '.join(scaffold.parameters) or '-'}")
    print(f"  fields: {', '.join(scaffold.fields)}; globals: {', '.join(scaffold.globals) or '-'}")
    print(f"  next: {scaffold.next_step}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pinneapple_arena.aiphysics", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", help="every accepted benchmarkId").set_defaults(run=_list)

    show = commands.add_parser("show", help="one benchmark's contract")
    show.add_argument("benchmark_id")
    show.add_argument("--json", action="store_true")
    show.set_defaults(run=_show)

    check = commands.add_parser("check", help="check a packed archive against the contract")
    check.add_argument("archive")
    check.add_argument("--benchmark-id", default=None)
    check.add_argument("--json-out", default=None)
    check.set_defaults(run=_check)

    pack = commands.add_parser("pack", help="write a deterministic .tar.gz and check it")
    pack.add_argument("directory")
    pack.add_argument("-o", "--output", required=True)
    pack.set_defaults(run=_pack)

    scaffold = commands.add_parser("scaffold", help="write submission.json and a BYOM plugin for one benchmark")
    scaffold.add_argument("benchmark_id")
    scaffold.add_argument("dest")
    scaffold.add_argument("--display-name", required=True)
    scaffold.add_argument("--architecture", required=True)
    scaffold.add_argument("--summary", default=None)
    scaffold.add_argument("--training-time-seconds", type=float, default=None)
    scaffold.add_argument("--hardware", default=None, help="short hardware label, e.g. '1x RTX 4090'")
    scaffold.add_argument("--hardware-details", default=None)
    scaffold.add_argument("--force", action="store_true", help="overwrite an existing scaffold")
    scaffold.set_defaults(run=_scaffold)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (KeyError, FileExistsError, ValueError, FileNotFoundError, NotADirectoryError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
