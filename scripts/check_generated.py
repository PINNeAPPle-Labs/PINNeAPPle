"""Reproduce the ``generated`` job of ``.github/workflows/tests.yml`` locally, in one command.

The job has six steps and the first five are ordinary module invocations. The sixth is different in kind: it needs
the docs toolchain from ``requirements-docs.txt``, and nothing in the repository said so. A contributor fixing the
first four gates and then hitting ``ModuleNotFoundError: No module named 'mkdocs'`` had to push and wait for CI to
answer (the case recorded in #964).

This script runs the same commands, in the same order, in the same directory, and it checks the toolchain *first* and
names the exact install command. It is the local stand-in for the CI job, so the answer to "does ``generated``
pass?" arrives in this checkout instead of on a runner.

    python scripts/check_generated.py              # all six steps; needs requirements-docs.txt
    python scripts/check_generated.py --skip-docs  # the four cheap gates, no docs toolchain
    python scripts/check_generated.py --list       # print the steps and exit

What is generated here is git-ignored (AGENTS.md, "Generated files"): the command that builds each file is what the
job runs, and the last step fails if a generated file has been committed.

Exit codes: 0 all steps passed, 1 a step failed, 2 the docs toolchain is missing and ``--skip-docs`` was not given.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Modules imported by mkdocs.yml's plugins and by tools/gen_flow_docs.py. The names are the import names, which is
# what a missing install breaks; the distribution names differ (mkdocs-material, mkdocstrings[python], ...).
DOCS_MODULES = (
    "mkdocs",
    "mkdocs_gen_files",
    "mkdocs_literate_nav",
    "mkdocstrings",
    "mkdocs_material",
    "pymdownx",
)
DOCS_INSTALL = 'pip install -r requirements-docs.txt'

# The three pages the docs build generates through tools/gen_flow_docs.py, and the built page each must produce.
GENERATED_PAGES = (
    "docs/flow_studio/COVERAGE.md",
    "docs/flow_studio/EXAMPLES_AS_FLOWS.md",
    "docs/studio/COVERAGE.md",
)
SITE_PAGES = (
    "site/flow_studio/COVERAGE/index.html",
    "site/flow_studio/EXAMPLES_AS_FLOWS/index.html",
    "site/studio/COVERAGE/index.html",
)

# The files the job asserts are not tracked. Kept in one place so tests/test_generated_job_gate.py can compare it
# against the workflow.
TRACKED_MUST_BE_EMPTY = (
    "data/web/hub/index.json",
    *GENERATED_PAGES,
)


class MissingDocsToolchain(RuntimeError):
    """The docs step cannot run in this interpreter."""


def missing_docs_modules() -> list[str]:
    """Return the docs modules this interpreter cannot import, in DOCS_MODULES order."""
    return [name for name in DOCS_MODULES if importlib.util.find_spec(name) is None]


def _run(name: str, argv: list[str], *, env: dict[str, str] | None = None) -> tuple[bool, float, str]:
    """Run one step, returning (passed, seconds, output). Output is captured and returned, not streamed."""
    started = time.monotonic()
    merged = dict(os.environ)
    if env:
        merged.update(env)
    result = subprocess.run(argv, cwd=ROOT, env=merged, capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - started
    output = (result.stdout + result.stderr).strip()
    return result.returncode == 0, elapsed, output


def _run_sequence(argv_list: list[list[str]]) -> tuple[bool, float, str]:
    """Run several commands as one step, stopping at the first failure."""
    started = time.monotonic()
    outputs: list[str] = []
    for argv in argv_list:
        ok, _, output = _run(" ".join(argv[-2:]), argv)
        if output:
            outputs.append(output)
        if not ok:
            return False, time.monotonic() - started, "\n".join(outputs)
    return True, time.monotonic() - started, "\n".join(outputs)


def _check_site_pages() -> tuple[bool, float, str]:
    """The build step's own assertion: each generated page reached the site."""
    started = time.monotonic()
    missing = [page for page in SITE_PAGES if not (ROOT / page).is_file() or (ROOT / page).stat().st_size == 0]
    elapsed = time.monotonic() - started
    if missing:
        return False, elapsed, "missing or empty after the docs build: " + ", ".join(missing)
    return True, elapsed, ", ".join(SITE_PAGES)


def _check_nothing_tracked() -> tuple[bool, float, str]:
    """The last step: a generated file must not be committed."""
    started = time.monotonic()
    result = subprocess.run(
        ["git", "ls-files", *TRACKED_MUST_BE_EMPTY],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - started
    tracked = result.stdout.strip()
    if result.returncode != 0:
        return False, elapsed, result.stderr.strip() or "git ls-files failed"
    if tracked:
        return False, elapsed, "generated files are tracked: " + ", ".join(tracked.split())
    return True, elapsed, "no generated file is tracked"


def _docs_build() -> tuple[bool, float, str]:
    """The step that is different in kind: remove the generated pages, build the site, assert the pages exist."""
    started = time.monotonic()
    for page in GENERATED_PAGES:
        (ROOT / page).unlink(missing_ok=True)
    ok, _, output = _run(
        "docs",
        [sys.executable, "-m", "mkdocs", "build", "--clean"],
        env={"PINNEAPPLE_DOCS_STRICT": "1"},
    )
    if not ok:
        return False, time.monotonic() - started, output
    pages_ok, _, pages_output = _check_site_pages()
    return pages_ok, time.monotonic() - started, pages_output if pages_ok else output + "\n" + pages_output


Step = tuple[str, Callable[[], tuple[bool, float, str]]]

# One entry per step of the CI job that runs module commands: the step name, and the commands it runs, each as the
# argv after the interpreter. tests/test_generated_job_gate.py reads this and compares it against the workflow, so a
# step added to one and not the other fails a test instead of drifting.
MODULE_STEPS: tuple[tuple[str, tuple[tuple[str, ...], ...]], ...] = (
    (
        "Hub index -- build, every snippet has a passing run of its current code",
        (("-m", "pinneapple_hub.library", "check"),),
    ),
    (
        "Flow Studio coverage -- every public module has a node or a stated reason",
        (("-m", "pinneapple_flow", "coverage", "-o", "docs/flow_studio/COVERAGE.md"),),
    ),
    (
        "Examples as flows -- every examples/* folder has a flow or a stated reason",
        (("-m", "pinneapple_flow", "example-flows", "check"), ("-m", "pinneapple_flow", "example-flows", "doc")),
    ),
    (
        "Studio coverage -- every public symbol has a category and every tool a smoke run or a reason",
        (("-m", "pinneapple_studio", "coverage", "-o", "docs/studio/COVERAGE.md"),),
    ),
)

DOCS_COMMAND = ("-m", "mkdocs", "build", "--clean")


def module_commands() -> set[tuple[str, ...]]:
    """Every module command the script runs, as argv after the interpreter. The anti-drift surface for the test."""
    return {command for _, commands in MODULE_STEPS for command in commands} | {DOCS_COMMAND}


def plan(*, skip_docs: bool) -> list[Step]:
    """The steps of the CI job, in order, as (name, zero-argument callable)."""
    steps: list[Step] = [
        (
            name,
            (lambda commands=commands: _run_sequence([[sys.executable, *c] for c in commands])),
        )
        for name, commands in MODULE_STEPS
    ]
    if not skip_docs:
        steps.append(("Docs site builds with the generated pages", _docs_build))
    steps.append(("Nothing generated is tracked", _check_nothing_tracked))
    return steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--skip-docs",
        action="store_true",
        help="run every step except the docs build (no requirements-docs.txt needed)",
    )
    parser.add_argument("--list", action="store_true", help="print the steps and exit")
    args = parser.parse_args(argv)

    steps = plan(skip_docs=args.skip_docs)
    if args.list:
        for index, (name, _) in enumerate(steps, start=1):
            print(f"{index}. {name}")
        return 0

    if not args.skip_docs:
        missing = missing_docs_modules()
        if missing:
            print(
                f"the docs step needs {', '.join(missing)}, which this interpreter cannot import.\n"
                f"  install them:  {sys.executable} -m {DOCS_INSTALL}\n"
                "  or run the rest: python scripts/check_generated.py --skip-docs",
                file=sys.stderr,
            )
            return 2

    if shutil.which("git") is None:
        print("git is not on PATH; the last step needs it", file=sys.stderr)
        return 2

    failures = 0
    for index, (name, step) in enumerate(steps, start=1):
        ok, elapsed, output = step()
        mark = "PASS" if ok else "FAIL"
        print(f"[{index}/{len(steps)}] {mark}  {elapsed:6.1f}s  {name}")
        if not ok:
            failures += 1
            if output:
                print("\n".join("    " + line for line in output.splitlines()[-40:]))

    print()
    if failures:
        print(f"GENERATED FAIL ({failures} of {len(steps)} steps)")
        return 1
    print(f"GENERATED PASS ({len(steps)} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
