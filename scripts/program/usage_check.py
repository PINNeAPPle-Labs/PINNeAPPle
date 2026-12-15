#!/usr/bin/env python3
"""Run every usage template in ``docs/program/usage/`` and report what actually happened.

A template is documentation that claims a call works. This script is the claim's check: it extracts each fenced
``python`` block from each phase file and executes it in a fresh interpreter, so a snippet that drifted from the code
fails here instead of in a reader's terminal.

A block that needs something this machine does not have says so on the line above it::

    <!-- requires: openfoam -->

and is reported as ``skipped`` with the requirement named. Anything else must run. Exit code 1 on a failure.

    python scripts/program/usage_check.py [--only 12 40] [--list] [--timeout 300]
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
USAGE = ROOT / "docs" / "program" / "usage"
BLOCK = re.compile(r"```python\n(.*?)```", re.S)
REQUIRES = re.compile(r"<!--\s*requires:\s*([^>]+?)\s*-->")
PHASE_FILE = re.compile(r"^(\d+)-")


def requirements(text: str) -> list[str]:
    """The optional dependencies the file declares, from the last ``requires`` comment before each block."""
    found = []
    for match in BLOCK.finditer(text):
        header = text[: match.start()]
        declared = REQUIRES.findall(header)
        found.append([name.strip() for name in declared[-1].split(",")] if declared else [])
    return found


def blocks(path: Path) -> list[tuple[str, list[str]]]:
    text = path.read_text()
    needs = requirements(text)
    return [(code, needs[index]) for index, code in enumerate(BLOCK.findall(text), start=0)]


def template_files(only: list[str]) -> list[Path]:
    files = sorted(USAGE.glob("*.md"))
    if not only:
        return [path for path in files if PHASE_FILE.match(path.name)]
    wanted = set(only)
    return [path for path in files if (PHASE_FILE.match(path.name) and PHASE_FILE.match(path.name).group(1) in wanted)]


def run(code: str, timeout: int) -> tuple[str, str, float]:
    """Run one snippet in a clean interpreter, from the repository root, and report (status, output, seconds).

    The working directory is the repository, because that is where a reader runs a template: a snippet about the
    program's status file has to see ``docs/program/status.json``. Anything a snippet writes goes to a temporary
    directory it creates itself, so running the templates leaves the tree unchanged.
    """
    started = time.time()
    environment = {**os.environ, "MPLBACKEND": "Agg", "PYTHONWARNINGS": "ignore"}
    try:
        finished = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=environment,
        )
    except subprocess.TimeoutExpired:
        return "timeout", f"exceeded {timeout}s", time.time() - started
    output = (finished.stdout or "") + (finished.stderr or "")
    status = "passed" if finished.returncode == 0 else "failed"
    return status, output.strip(), time.time() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=[], help="phase numbers, e.g. --only 12 40")
    parser.add_argument("--list", action="store_true", help="list the templates and their declared requirements")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--workers", type=int, default=4, help="blocks run at once; each is its own interpreter")
    arguments = parser.parse_args(argv)

    files = template_files(arguments.only)
    if not files:
        print("no usage templates found", file=sys.stderr)
        return 1
    if arguments.list:
        for path in files:
            for index, (_, needs) in enumerate(blocks(path), start=1):
                print(f"{path.name}\tblock {index}\t{', '.join(needs) if needs else 'runs here'}")
        return 0

    failures: list[tuple[str, int, str]] = []
    skipped: list[tuple[str, int, str]] = []
    planned: list[tuple[str, int, str, list[str]]] = []
    for path in files:
        for index, (code, needs) in enumerate(blocks(path), start=1):
            planned.append((path.name, index, code, needs))
    total = len(planned)
    slowest = 0.0

    def one(item: tuple[str, int, str, list[str]]) -> tuple[str, int, list[str], tuple[str, str, float] | None]:
        name, index, code, needs = item
        if needs:
            return name, index, needs, None
        return name, index, needs, run(code, arguments.timeout)

    # each block is its own interpreter, so running four at once is the same measurement done sooner
    with ThreadPoolExecutor(max_workers=max(1, arguments.workers)) as pool:
        outcomes = list(pool.map(one, planned))
    for name, index, needs, outcome in outcomes:
        label = f"{name} block {index}"
        if outcome is None:
            skipped.append((name, index, ", ".join(needs)))
            print(f"  - skip {label} (needs {', '.join(needs)})")
            continue
        status, output, seconds = outcome
        slowest = max(slowest, seconds)
        print(f"  {status:>7} {label} ({seconds:.1f}s)")
        if status != "passed":
            failures.append((name, index, output))

    print(
        f"\n{total} templates: {total - len(failures) - len(skipped)} ran, "
        f"{len(skipped)} declared a requirement, {len(failures)} failed (slowest {slowest:.1f}s)"
    )
    for name, index, output in failures:
        print(f"\n--- {name} block {index}\n{output[-2500:]}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
