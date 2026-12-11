"""``python -m pinneapple_agent``: one engineering request, one validated report, one call log.

    python -m pinneapple_agent "a 12 mm steel wall with k = 200 W/mK, 300 degC inside, air at 25 degC outside and
    h = 12 W/m2K" --out runs/wall

The command prints every tool call as it happens, then the decision and why, and writes ``report.md``,
``calls.jsonl`` and ``agent.json`` into ``--out``. ``--json`` prints the machine-readable run instead of the prose and
the report, so a pipeline can read it without parsing the Markdown.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .agent import DesignObjective, run_agent
from .tools import engineering_registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pinneapple_agent",
                                     description="An engineering agent over PINNeAPPle's typed APIs.")
    parser.add_argument("request", nargs="?", default="",
                        help="the request, in words: what to study and, if you want, the design question")
    parser.add_argument("--out", default="agent_run", help="folder for report.md, calls.jsonl and agent.json")
    parser.add_argument("--physics-ai", action="store_true", help="also train and score a surrogate on the solver")
    parser.add_argument("--optimize", action="store_true",
                        help="search one design value even when the request does not ask for one (the smallest it "
                             "can be within the family's range)")
    parser.add_argument("--no-optimize", action="store_true", help="do not search a design, whatever the request says")
    parser.add_argument("--answers", default="", metavar="JSON",
                        help='answers to the questions the contract asks, e.g. \'{"height": "20 mm"}\'')
    parser.add_argument("--provider", default=None,
                        help="plan with a language model instead of the deterministic sequence (anthropic/openai/ollama)")
    parser.add_argument("--model", default=None, help="the model, with --provider")
    parser.add_argument("--json", action="store_true", help="print the run as JSON")
    parser.add_argument("--tools", action="store_true", help="print the tool schema and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.tools:
        print(json.dumps(engineering_registry().schemas(), indent=2))
        return 0
    if not args.request.strip():
        parser.error("a request is needed, unless you only want --tools")
    answers: dict[str, Any] = json.loads(args.answers) if args.answers else {}
    design: Any = "auto"
    if args.optimize:
        design = DesignObjective(prefer="smallest", quote="--optimize")
    if args.no_optimize:
        design = None
    try:
        run = run_agent(args.request, out_dir=args.out, answers=answers, design=design,
                        mode="physics_ai" if args.physics_ai else "simulation",
                        provider=args.provider, model=args.model,
                        log=lambda line: print(line, file=sys.stderr))
    except Exception as exc:  # noqa: BLE001 - a run that cannot start is reported, not raised at the shell
        print(f"pinneapple_agent: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(run.to_dict(), indent=2))
    else:
        print(run.to_markdown())
        print(run.summary())
    return 0 if run.approved else 2


__all__ = ["main", "build_parser"]
