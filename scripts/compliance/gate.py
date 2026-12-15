#!/usr/bin/env python
"""F6 - the local compliance gate: every machine-checkable obligation, one command.

Runs the checks the other phases produce, offline against the committed records:

1. **supply chain** - floors and licences (`scripts/licensing/supply_chain.py --check`);
2. **licence scan** - the committed ScanCode report, its triage and its blocked findings;
3. **provenance** - NOTICE, the harvest ledger and the curated scientific record;
4. **commercial profile** - isolation, guards, pins, decisions and the commercial-mode probe;
5. **SBOM** - SPDX 2.3 and CycloneDX 1.5 documents valid for the current version;
6. **third-party registry** - every external component with a verdict;
7. **governance files** - POLICY, NOTICE, LICENSE present and linked.

``--commercial`` is the stricter profile for a release artifact: the interpreter must not have any conditional
or blocked component installed, and every extra named with ``--extras`` must be commercial-ready.

    python scripts/compliance/gate.py --check
    python scripts/compliance/gate.py --check --commercial --extras cfd,enterprise
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commercial_profile  # noqa: E402
import inventory  # noqa: E402
import provenance  # noqa: E402
import sbom  # noqa: E402
import scan_report  # noqa: E402
import third_party  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCAN = ROOT / "docs" / "compliance" / "license_scan.json"
TRIAGE = ROOT / "docs" / "compliance" / "scan_triage.json"
PROFILE = ROOT / "docs" / "compliance" / "commercial_profile.json"
GOVERNANCE = [ROOT / "LICENSE", ROOT / "NOTICE", ROOT / "docs" / "licensing.md",
              ROOT / "docs" / "compliance" / "POLICY.md", ROOT / "docs" / "compliance" / "THIRD_PARTY_REGISTRY.md"]


def _step(name: str, problems: list[str], notes: list[str] | None = None) -> dict[str, Any]:
    return {"check": name, "ok": not problems, "problems": problems, "notes": notes or []}


def supply_chain_step() -> dict[str, Any]:
    script = ROOT / "scripts" / "licensing" / "supply_chain.py"
    result = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True, timeout=300)
    problems = [line.strip(" -") for line in result.stderr.splitlines() if line.strip().startswith("- ")]
    notes = [line for line in result.stdout.splitlines() if line.strip()][-1:]
    if result.returncode != 0 and not problems:
        problems = [result.stderr.strip()[-500:] or "supply_chain.py --check failed"]
    return _step("supply-chain", problems, notes)


def scan_step() -> dict[str, Any]:
    if not SCAN.is_file():
        return _step("license-scan", [f"missing {SCAN.relative_to(ROOT)}: run scan_report.py --write"])
    report = json.loads(SCAN.read_text(encoding="utf-8"))
    entries = json.loads(TRIAGE.read_text(encoding="utf-8")).get("entries", []) if TRIAGE.is_file() else []
    problems = scan_report.check(report, entries)
    s = report.get("summary", {})
    return _step("license-scan", problems,
                 [f"{s.get('findings', 0)} findings, {s.get('blocked', 0)} blocked, {s.get('waived', 0)} waived, "
                  f"{s.get('keyword_only_detections', 0)} keyword-only matches"])


def provenance_step() -> dict[str, Any]:
    reg = provenance.build_registry()
    return _step("provenance", reg["problems"],
                 [f"{reg['summary']['ledger_sources']} sources, {reg['summary']['verified']} verified, "
                  f"{reg['summary']['documented']} documented, {reg['summary']['commercial_blocked']} blocked"])


def profile_step(python: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    profile = commercial_profile.load_profile(PROFILE)
    rep = commercial_profile.build(profile, ROOT, python)
    ok = _step("commercial-profile", rep["problems"],
               [f"extras ready {len(rep['extras']['commercial_ready'])}, conditional "
                f"{len(rep['extras']['conditional'])}, review {len(rep['extras']['review'])}, "
                f"blocked {len(rep['extras']['blocked'])}"])
    return ok, rep


def sbom_step(python: str | None) -> dict[str, Any]:
    version = inventory.read_pyproject()["project"]["version"]
    out_dir = sbom.OUT_DIR
    spdx_path = out_dir / f"pinneapple-{version}.spdx.json"
    cdx_path = out_dir / f"pinneapple-{version}.cdx.json"
    problems: list[str] = []
    if not spdx_path.is_file() or not cdx_path.is_file():
        problems.append(f"missing SBOM for version {version} in {out_dir.relative_to(ROOT)}: run sbom.py --write")
    else:
        inv = inventory.build_inventory(python)
        spdx = json.loads(spdx_path.read_text(encoding="utf-8"))
        cdx = json.loads(cdx_path.read_text(encoding="utf-8"))
        problems += sbom.check_documents(spdx, cdx, inv)
    return _step("sbom", problems, [f"SPDX 2.3 + CycloneDX 1.5 for pinneapple {version}"])


def registry_step() -> dict[str, Any]:
    reg = third_party.build_registry()
    return _step("third-party-registry", reg["problems"],
                 [f"{reg['summary']['entries']} entries"])


def governance_step() -> dict[str, Any]:
    problems = [f"missing {p.relative_to(ROOT)}" for p in GOVERNANCE if not p.is_file()]
    text = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8") if (ROOT / "CONTRIBUTING.md").is_file() else ""
    if "docs/compliance/POLICY.md" not in text:
        problems.append("CONTRIBUTING.md does not link docs/compliance/POLICY.md")
    return _step("governance", problems)


def commercial_step(rep: dict[str, Any], extras: list[str], python: str | None) -> dict[str, Any]:
    """A release artifact must not carry a conditional or blocked component."""
    problems: list[str] = []
    profile = commercial_profile.load_profile(PROFILE)
    forbidden = {c["id"].lower().replace("_", "-") for c in profile.get("components", [])
                 if c.get("commercial") in ("conditional", "blocked")}
    installed = {inventory.normalise_name(d["name"]) for d in inventory.env_snapshot(python or sys.executable)}
    shipped = sorted(installed & forbidden)
    if shipped:
        problems.append("the release interpreter has conditional/blocked components installed: " + ", ".join(shipped))
    verdicts = rep["extras"]["extras"]
    for extra in extras:
        if extra not in verdicts:
            problems.append(f"extra {extra!r} is not declared in pyproject.toml")
        elif verdicts[extra]["verdict"] != "allowed":
            problems.append(f"extra {extra!r} is {verdicts[extra]['verdict']} "
                            f"({'; '.join(verdicts[extra]['reasons'][:3])})")
    return _step("commercial-release-profile", problems,
                 [f"release extras checked: {extras or 'none'}; installed forbidden: {shipped or 'none'}"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run every check (default)")
    parser.add_argument("--commercial", action="store_true", help="stricter profile for a commercial release")
    parser.add_argument("--extras", default="", help="comma-separated extras that the commercial artifact installs")
    parser.add_argument("--python", default=None, help="interpreter for environment-dependent checks")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    extras = [e.strip() for e in args.extras.split(",") if e.strip()]
    steps = [supply_chain_step(), scan_step(), provenance_step()]
    profile_result, rep = profile_step(args.python)
    steps.append(profile_result)
    steps.extend([sbom_step(args.python), registry_step(), governance_step()])
    if args.commercial:
        steps.append(commercial_step(rep, extras, args.python))
    result = {"schema": "pinneapple.compliance_gate/1", "commercial": args.commercial,
              "steps": steps, "ok": all(s["ok"] for s in steps)}
    if args.json:
        json.dump(result, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
    for s in steps:
        mark = "✓" if s["ok"] else "✗"
        print(f"  {mark} {s['check']}" + (f" — {s['notes'][0]}" if s["notes"] else ""))
        for p in s["problems"][:12]:
            print(f"      · {p}", file=sys.stderr)
        if len(s["problems"]) > 12:
            print(f"      · … {len(s['problems']) - 12} more", file=sys.stderr)
    print(("compliance gate: PASS" if result["ok"] else "compliance gate: FAIL")
          + (" (commercial profile)" if args.commercial else ""))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
