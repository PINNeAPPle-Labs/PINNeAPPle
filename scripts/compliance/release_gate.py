#!/usr/bin/env python
"""F6 - the release blocker: refuse to cut a release whose compliance picture is not proven.

A release is blocked when any of the following is true:

* an SBOM for the version about to ship is missing or invalid;
* the licence scan has a blocked finding without triage;
* the provenance registry reports a problem (NOTICE, ledger and curated records disagree);
* the commercial profile fails, or a commercial release asks for an extra that is not commercial-ready;
* the release interpreter has a conditional/blocked component installed;
* an exception in ``docs/compliance/exceptions.json`` is expired or malformed.

Exceptions are narrow and explicit: an entry names the component, the scope, the approver, the reason and an
expiry date. Without one, a blocked component is simply not allowed in the artifact — which is the policy's
ressalva, enforced by the release.

    python scripts/compliance/release_gate.py                    # library release
    python scripts/compliance/release_gate.py --commercial --extras cfd,enterprise
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate  # noqa: E402
import inventory  # noqa: E402
import release_exceptions  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _version() -> str:
    return inventory.read_pyproject()["project"]["version"]


def _exceptions_check() -> list[str]:
    return release_exceptions.problems()


def build(*, commercial: bool, extras: list[str], python: str | None) -> dict[str, Any]:
    version = _version()
    blockers: list[dict[str, str]] = []
    notes: list[str] = []

    def block(kind: str, what: str, fix: str) -> None:
        blockers.append({"kind": kind, "what": what, "fix": fix})

    steps = [gate.supply_chain_step(), gate.scan_step(), gate.provenance_step()]
    profile_result, rep = gate.profile_step(python)
    steps.append(profile_result)
    steps.extend([gate.sbom_step(python), gate.registry_step(), gate.governance_step()])
    for step in steps:
        for problem in step["problems"]:
            block(step["check"], problem, "run `make compliance` and fix the named record")
        notes.extend(step["notes"])

    for problem in _exceptions_check():
        block("exceptions", problem, "fix docs/compliance/exceptions.json")

    if commercial:
        step = gate.commercial_step(rep, extras, python)
        for problem in step["problems"]:
            if "is not commercial-ready" in problem or "is not allowed" in problem:
                pass
            block("commercial", problem, "remove the component from the artifact or record an approved exception")
        # a conditional/blocked extra may ship only with a valid, unexpired exception
        verdicts = rep["extras"]["extras"]
        for extra in extras:
            if extra in verdicts and verdicts[extra]["verdict"] != "allowed":
                if not release_exceptions.covers(extra, scope="commercial"):
                    block("commercial", f"extra {extra!r} is {verdicts[extra]['verdict']} and has no approved exception",
                          "remove the extra or record an exception in docs/compliance/exceptions.json")
    return {"schema": "pinneapple.release_gate/1", "version": version, "commercial": commercial,
            "extras": extras, "blockers": blockers, "notes": notes,
            "ok": not blockers}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--commercial", action="store_true")
    parser.add_argument("--extras", default="")
    parser.add_argument("--python", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    extras = [e.strip() for e in args.extras.split(",") if e.strip()]
    report = build(commercial=args.commercial, extras=extras, python=args.python)
    if args.json:
        json.dump(report, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
    print(f"release gate for pinneapple {report['version']}"
          + (" (commercial)" if args.commercial else " (library)"))
    for n in report["notes"]:
        print(f"  · {n}")
    for b in report["blockers"]:
        print(f"  ✗ [{b['kind']}] {b['what']}", file=sys.stderr)
    if report["ok"]:
        print("  ✓ release gate: no blocker")
        return 0
    print(f"  {len(report['blockers'])} blocker(s): the release is refused")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
