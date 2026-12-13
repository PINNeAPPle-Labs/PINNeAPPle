#!/usr/bin/env python3
"""The 44-phase program tracker: validate ``docs/program/status.json`` and report progress from it.

Why this exists
---------------
The program of 44 phases has one failure mode that a written roadmap does not
catch: a phase drifts to "done" because classes and documentation exist, not
because anything was executed and compared against a reference. The status file
is therefore not a narrative — it is a claim per acceptance criterion, and each
claim that matters carries the evidence that settles it (a test id, a benchmark
artifact, a command with its output). This script is the only thing that reads
it, so the vocabulary is enforced here rather than in prose.

Progress is ``verified criteria / criteria recorded``, per phase and overall.
It is deliberately *criteria*-weighted, not phase-weighted: a phase with one
criterion and a phase with twelve do not count the same, because the number is
meant to answer "how much of what we promised is actually settled", not "how
many phases have we touched".

The dependency check is the other half. The 44 phases form a DAG, and an
implementation order that contradicts it is how shared foundations get built
after the things that need them. ``--check`` rejects a cycle, a dangling
dependency, and a phase whose dependencies are not at least ``in_progress``
while it claims ``complete``.

Usage
-----
::

    python scripts/program_status.py --check      # the gate: schema, graph, consistency
    python scripts/program_status.py --table      # the 44 rows, with progress
    python scripts/program_status.py --json       # the same as data
    python scripts/program_status.py --unblocked  # what can be started now

Exit codes: 0 clean, 1 the status file contradicts itself, 2 the file is absent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "docs" / "program" / "status.json"

SCHEMA = "pinneapple.program-status/1"

#: The only vocabulary a phase status may use. ``blocked`` is a real state and not a
#: synonym for ``not_started``: it says work was attempted and something external
#: stopped it, which is a different next action.
STATUSES = ("not_started", "in_progress", "partially_complete", "complete", "blocked")

RANK = {name: i for i, name in enumerate(STATUSES)}

#: Phases the program names, so a status file that quietly drops one is caught.
PHASE_IDS = tuple(f"{n:02d}" for n in range(1, 45))

REQUIRED_PHASE_KEYS = (
    "id", "title", "status", "dependencies", "acceptance", "remaining", "blockers", "next_actions",
)


class Problem(str):
    """One reason the status file cannot be trusted. A string that reads as the sentence it is."""


def load(path: Path = DEFAULT_PATH) -> dict:
    if not path.exists():
        raise SystemExit(f"status file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def phases(document: dict) -> list[dict]:
    return document.get("phases", [])


def progress(phase: dict) -> tuple[int, int]:
    """``(verified, recorded)`` acceptance criteria for one phase."""
    criteria = phase.get("acceptance", [])
    return sum(1 for c in criteria if c.get("verified")), len(criteria)


def phase_progress(phase: dict) -> float:
    verified, recorded = progress(phase)
    return 0.0 if recorded == 0 else verified / recorded


def overall(document: dict) -> float:
    verified = recorded = 0
    for phase in phases(document):
        v, r = progress(phase)
        verified += v
        recorded += r
    return 0.0 if recorded == 0 else verified / recorded


def find_cycles(edges: dict[str, list[str]]) -> list[list[str]]:
    """Every cycle in the dependency graph, as the list of ids that closes it.

    Depth-first with a colour map, and the path is kept on the stack so the report names the
    loop instead of just saying there is one.
    """
    WHITE, GREY, BLACK = 0, 1, 2
    colour = {node: WHITE for node in edges}
    cycles: list[list[str]] = []
    stack: list[str] = []

    def visit(node: str) -> None:
        colour[node] = GREY
        stack.append(node)
        for dep in edges.get(node, ()):
            if dep not in colour:
                continue
            if colour[dep] == GREY:
                start = stack.index(dep)
                cycles.append(stack[start:] + [dep])
            elif colour[dep] == WHITE:
                visit(dep)
        stack.pop()
        colour[node] = BLACK

    for node in edges:
        if colour[node] == WHITE:
            visit(node)
    return cycles


def check(document: dict) -> list[Problem]:
    """Every way the document contradicts itself, in the order a reader would fix them."""
    problems: list[Problem] = []

    if document.get("schema") != SCHEMA:
        problems.append(Problem(f"schema is {document.get('schema')!r}, expected {SCHEMA!r}"))

    seen = phases(document)
    if not seen:
        problems.append(Problem("no phases recorded"))
        return problems

    ids = [p.get("id") for p in seen]
    missing = [pid for pid in PHASE_IDS if pid not in ids]
    unknown = [pid for pid in ids if pid not in PHASE_IDS]
    duplicated = sorted({pid for pid in ids if ids.count(pid) > 1})

    if missing:
        problems.append(Problem(f"phases missing from the program: {', '.join(missing)}"))
    if unknown:
        problems.append(Problem(f"ids outside 01-44: {', '.join(map(str, unknown))}"))
    if duplicated:
        problems.append(Problem(f"ids recorded twice: {', '.join(duplicated)}"))

    by_id = {p.get("id"): p for p in seen}

    for phase in seen:
        pid = phase.get("id")
        for key in REQUIRED_PHASE_KEYS:
            if key not in phase:
                problems.append(Problem(f"{pid}: required key missing: {key}"))

        status = phase.get("status")
        if status not in STATUSES:
            problems.append(Problem(f"{pid}: status {status!r} is not one of {', '.join(STATUSES)}"))

        verified, recorded = progress(phase)
        if recorded and verified > recorded:
            problems.append(Problem(f"{pid}: more criteria verified than recorded"))

        # The rule that keeps the file honest: a status is a summary of its criteria, never a
        # substitute for them. Nothing can be complete while a criterion is unverified, and
        # nothing can be partially complete without at least one criterion verified.
        if status == "complete":
            if recorded == 0:
                problems.append(Problem(f"{pid}: claims complete with no acceptance criteria"))
            elif verified != recorded:
                problems.append(Problem(
                    f"{pid}: claims complete but {recorded - verified} of {recorded} criteria are unverified"))
        if status == "partially_complete" and verified == 0:
            problems.append(Problem(f"{pid}: claims partially complete with no verified criterion"))
        if status in ("not_started", "blocked") and verified:
            problems.append(Problem(
                f"{pid}: claims {status} but has {verified} verified criteria -- record it as in_progress"))

        seen_criteria: set[str] = set()
        for criterion in phase.get("acceptance", []):
            if not criterion.get("criterion"):
                problems.append(Problem(f"{pid}: an acceptance criterion has no text"))
            elif criterion["criterion"] in seen_criteria:
                # a duplicated criterion inflates the denominator and lets a phase look further along than
                # it is; phase 21 carried two of them, one verified and one not
                problems.append(Problem(f"{pid}: acceptance criterion recorded twice: {criterion['criterion']!r}"))
            else:
                seen_criteria.add(criterion["criterion"])
            if criterion.get("verified") and not criterion.get("evidence"):
                problems.append(Problem(
                    f"{pid}: criterion {criterion.get('criterion')!r} is verified without evidence"))

        # ``tests`` is a count, not a list of file names: the report sums it, and a list silently became
        # zero there while the file still validated. The schema is checked here so it cannot happen twice.
        stats = phase.get("tests")
        if stats is not None:
            if not isinstance(stats, dict):
                problems.append(Problem(
                    f"{pid}: tests must be a dict of counts, not a {type(stats).__name__}"))
            else:
                missing = {"executed", "passed"} - set(stats)
                if missing:
                    problems.append(Problem(f"{pid}: tests is missing {', '.join(sorted(missing))}"))
                elif int(stats["passed"]) > int(stats["executed"]):
                    problems.append(Problem(f"{pid}: tests passed more than were executed"))

        if phase.get("blockers") and status not in ("blocked", "in_progress", "partially_complete"):
            problems.append(Problem(
                f"{pid}: has blockers recorded but status is {status!r}"))

        for dep in phase.get("dependencies", []):
            if dep == pid:
                problems.append(Problem(f"{pid}: depends on itself"))
            elif dep not in by_id:
                problems.append(Problem(f"{pid}: depends on {dep}, which is not in the program"))

    edges = {p.get("id"): [d for d in p.get("dependencies", []) if d in by_id] for p in seen}
    for cycle in find_cycles(edges):
        problems.append(Problem(f"dependency cycle: {' -> '.join(cycle)}"))

    # A phase cannot be finished on top of work that has not started. This catches the most
    # common dishonesty in a roadmap: marking the visible result done while its foundation is
    # still a plan.
    for phase in seen:
        if phase.get("status") != "complete":
            continue
        for dep in phase.get("dependencies", []):
            other = by_id.get(dep)
            if other and other.get("status") in ("not_started", "blocked"):
                problems.append(Problem(
                    f"{phase.get('id')}: complete while dependency {dep} is {other.get('status')}"))

    return problems


def unblocked(document: dict) -> list[dict]:
    """Phases that can be started now: not started, and every dependency at least in progress.

    An ``in_progress`` phase is not offered: it has already been started, and a list that mixes
    "what is next" with "what is running" answers neither question.
    """
    by_id = {p.get("id"): p for p in phases(document)}
    ready = []
    for phase in phases(document):
        if phase.get("status") != "not_started":
            continue
        deps = [by_id.get(d) for d in phase.get("dependencies", [])]
        if all(d is None or d.get("status") in ("in_progress", "partially_complete", "complete") for d in deps):
            ready.append(phase)
    return ready


def report_table(document: dict) -> str:
    lines = [f"{'id':>3}  {'status':18s} {'criteria':>9s}  {'deps':16s} title"]
    for phase in phases(document):
        verified, recorded = progress(phase)
        ratio = f"{verified}/{recorded}" if recorded else "0/0"
        lines.append(
            f"{phase.get('id'):>3}  {phase.get('status'):18s} {ratio:>9s}  "
            f"{','.join(phase.get('dependencies', [])) or '-':16s} {phase.get('title', '')}"
        )
    lines.append("")
    lines.append(f"overall: {overall(document):.1%} of recorded acceptance criteria verified")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH, help="status file (default: docs/program/status.json)")
    parser.add_argument("--check", action="store_true", help="validate schema, dependency graph and consistency")
    parser.add_argument("--table", action="store_true", help="print the 44 rows with progress")
    parser.add_argument("--json", action="store_true", help="print the document plus computed progress")
    parser.add_argument("--unblocked", action="store_true", help="phases that can be started now")
    args = parser.parse_args(argv)

    if not any((args.check, args.table, args.json, args.unblocked)):
        args.table = True

    document = load(args.path)

    if args.check:
        problems = check(document)
        for problem in problems:
            print(f"  x {problem}")
        if problems:
            print(f"\nSTATUS INVALID: {len(problems)} problem(s)")
            return 1
        print(f"STATUS OK: {len(phases(document))} phases, "
              f"{sum(1 for p in phases(document) if p.get('status') == 'complete')} complete, "
              f"{overall(document):.1%} of criteria verified")

    if args.table:
        print(report_table(document))

    if args.unblocked:
        ready = unblocked(document)
        print("\ncan start now:")
        for phase in ready:
            print(f"  {phase.get('id')}  {phase.get('title')}")
        if not ready:
            print("  (nothing -- every startable phase is already in flight)")

    if args.json:
        payload = dict(document)
        payload["computed"] = {
            "overall_verified_fraction": round(overall(document), 6),
            "per_phase": {
                p.get("id"): {
                    "verified": progress(p)[0],
                    "recorded": progress(p)[1],
                    "fraction": round(phase_progress(p), 6),
                }
                for p in phases(document)
            },
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
