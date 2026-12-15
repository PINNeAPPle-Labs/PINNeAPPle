#!/usr/bin/env python
"""F5 - the third-party registry: one list of everything from outside this repository.

Combines the records the other phases produce into ``docs/compliance/THIRD_PARTY_REGISTRY.json`` and a
readable ``THIRD_PARTY_REGISTRY.md``:

* **adapted code** - every NOTICE block (source, licence, copyright, attribution);
* **scientific implementations** - the curated record, with its provenance status and commercial verdict;
* **dependencies** - every declared dependency with the licence on record, the extras that declare it and the
  commercial verdict; unobserved and unreadable dependencies are listed as unknown and blocked, never guessed;
* **external executables** - the process-boundary components from the commercial profile;
* **datasets and models** - the catalogued resources with their licence and commercial status.

``--check`` verifies that the registry still agrees with the tree: every adapted NOTICE file is present, every
profile component appears, every entry has a verdict, and no dependency is silently missing.

    python scripts/compliance/third_party.py --write
    python scripts/compliance/third_party.py --check
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inventory  # noqa: E402
import policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "docs" / "compliance" / "commercial_profile.json"
PROVENANCE = ROOT / "docs" / "compliance" / "provenance_registry.json"
LICENCES = ROOT / "docs" / "dev" / "dependency_licenses.json"
OUT_JSON = ROOT / "docs" / "compliance" / "THIRD_PARTY_REGISTRY.json"
OUT_MD = ROOT / "docs" / "compliance" / "THIRD_PARTY_REGISTRY.md"
SCHEMA = "pinneapple.third_party_registry/1"


def _profile() -> dict[str, Any]:
    return json.loads(PROFILE.read_text(encoding="utf-8"))


def _provenance() -> dict[str, Any]:
    if PROVENANCE.is_file():
        return json.loads(PROVENANCE.read_text(encoding="utf-8"))
    import provenance  # noqa: E402
    return provenance.build_registry()


def _dependency_entries() -> list[dict[str, Any]]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    record = json.loads(LICENCES.read_text(encoding="utf-8")) if LICENCES.is_file() else {}
    packages = record.get("packages") or {}
    unobserved = set(record.get("unobserved") or [])
    unreadable = set(record.get("unreadable") or {})
    scopes: dict[str, list[str]] = {}
    for scope, reqs in [("core", project.get("dependencies", []))] + list((project.get("optional-dependencies") or {}).items()):
        for req in reqs:
            name = re.split(r"[<>=!~;\[@ ]", req.strip(), maxsplit=1)[0]
            if inventory.normalise_name(name) == inventory.normalise_name(project["name"]):
                continue
            scopes.setdefault(name, [])
            if scope not in scopes[name]:
                scopes[name].append(scope)
    out = []
    for name, extras in sorted(scopes.items()):
        entry = packages.get(name)
        if entry:
            licence = entry["licence"]
            version = entry.get("version", "")
            state = "observed"
        elif name in unobserved:
            licence, version, state = "", "", "unobserved"
        elif name in unreadable:
            licence, version, state = "", "", "unreadable"
        else:
            licence, version, state = "", "", "unaccounted"
        usage = "bundled" if "core" in extras else "optional-dependency"
        decision = policy.decide(licence or "unknown", usage)
        out.append({
            "kind": "dependency", "name": name, "version": version,
            "extras": sorted(extras), "licence": licence or "unknown", "state": state,
            "category": decision.category, "commercial": decision.decision,
            "obligations": list(decision.obligations),
            "provenance": "installed metadata (PEP 639 / trove classifier)" if entry else
                          "no recording environment has read it" if state == "unobserved" else
                          "installed but metadata declares no licence",
        })
    return out


def _adapted_entries(prov: dict[str, Any]) -> list[dict[str, Any]]:
    sources = {s["project"]: s for s in prov.get("sources", [])}
    out = []
    for block in prov.get("adapted_implementations", []):
        project = ""
        for name in sources:
            short = name.split("(")[0].strip()
            if short.lower() in block["text"].lower():
                project = name
                break
        src = sources.get(project, {})
        decision = policy.decide(" AND ".join(block["licences"]) or "unknown", "modified")
        out.append({
            "kind": "adapted-code", "name": block["file"], "version": "",
            "extras": [], "licence": " AND ".join(block["licences"]) or "unknown",
            "state": "adapted", "category": decision.category, "commercial": decision.decision,
            "obligations": list(decision.obligations),
            "provenance": {"source_project": project or "see NOTICE", "source_url": src.get("url", ""),
                           "source_commit": src.get("commit", ""), "attribution": "NOTICE"},
        })
    return out


def _scientific_entries(prov: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for rec in prov.get("scientific_implementations", []):
        out.append({
            "kind": "implementation", "name": rec["name"], "version": rec.get("source_commit", ""),
            "extras": [], "licence": rec.get("licence", "unknown"),
            "state": rec.get("provenance_status", ""), "category": rec.get("licence_category", "unknown"),
            "commercial": rec.get("commercial", {}).get("decision", "blocked"),
            "obligations": rec.get("commercial", {}).get("obligations", []),
            "provenance": {"path": rec.get("path", ""), "source_project": rec.get("source_project", ""),
                           "source_url": rec.get("source_url", ""), "source_commit": rec.get("source_commit", ""),
                           "attribution": rec.get("attribution", "")},
        })
    return out


def _resource_entries(inv: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for kind in ("models", "datasets"):
        for r in inv.get(kind, []):
            licence = r.get("license", "unknown")
            decision = policy.decide(licence, "dataset" if kind == "datasets" else "model-weights")
            out.append({
                "kind": "model" if kind == "models" else "dataset", "name": r.get("name", r.get("id", "")),
                "version": "", "extras": [], "licence": licence, "state": "catalogued",
                "category": decision.category,
                "commercial": "allowed" if r.get("commercial") == "yes" else "blocked",
                "obligations": list(decision.obligations),
                "provenance": {"url": r.get("url", ""), "rating": r.get("rating", ""),
                               "catalogued_commercial": r.get("commercial", "")},
            })
    return out


def _external_entries(profile: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for c in profile.get("components", []):
        if c.get("kind") != "external-executable":
            continue
        out.append({
            "kind": "external-executable", "name": c["id"], "version": "", "extras": [],
            "licence": c.get("licence", "unknown"), "state": "profile", "category": policy.classify(c.get("licence", "")),
            "commercial": c.get("commercial", "blocked"),
            "obligations": [c["reason"]] if c.get("reason") else [],
            "provenance": {"isolation": c.get("isolation", ""), "usage": c.get("usage", "")},
        })
    return out


def _profile_components(profile: dict[str, Any], existing: set[str]) -> list[dict[str, Any]]:
    """Profile components that are not a declared dependency (weights, transitive libraries, research data)."""
    out = []
    for c in profile.get("components", []):
        if c["id"] in existing or c.get("kind") == "source":
            continue
        out.append({
            "kind": c.get("kind", "component"), "name": c["id"], "version": "", "extras": c.get("extras", []),
            "licence": c.get("licence", "unknown"), "state": "profile", "category": policy.classify(c.get("licence", "")),
            "commercial": c.get("commercial", "blocked"),
            "obligations": [c["reason"]] if c.get("reason") else [],
            "provenance": {"isolation": c.get("isolation", ""), "usage": c.get("usage", "")},
        })
    return out


def build_registry() -> dict[str, Any]:
    profile = _profile()
    prov = _provenance()
    inv = inventory.build_inventory(include_env=False)
    entries = (_dependency_entries() + _adapted_entries(prov) + _scientific_entries(prov)
               + _external_entries(profile) + _resource_entries(inv))
    entries += _profile_components(profile, {e["name"] for e in entries})
    by_kind = Counter(e["kind"] for e in entries)
    by_commercial = Counter(e["commercial"] for e in entries)
    problems = check_registry(entries, profile, prov)
    return {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "policy": "docs/compliance/POLICY.md",
        "summary": {"entries": len(entries), "by_kind": dict(by_kind), "by_commercial": dict(by_commercial)},
        "entries": entries,
        "problems": problems,
        "compliant": not problems,
    }


def check_registry(entries: list[dict[str, Any]], profile: dict[str, Any], prov: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for e in entries:
        if not e.get("name"):
            problems.append(f"registry entry without a name: {e}")
        if e.get("commercial") not in ("allowed", "conditional", "blocked"):
            problems.append(f"{e.get('name')}: no commercial verdict")
        if e["kind"] in ("dependency", "adapted-code", "implementation") and not e.get("licence"):
            problems.append(f"{e.get('name')}: no licence recorded")
    names = {e["name"] for e in entries}
    for block in prov.get("adapted_implementations", []):
        if block["file"] not in names:
            problems.append(f"NOTICE file missing from registry: {block['file']}")
        if not (ROOT / block["file"]).exists():
            problems.append(f"NOTICE file does not exist: {block['file']}")
    for c in profile.get("components", []):
        if c["id"] not in names and c.get("kind") not in ("source",):
            problems.append(f"profile component missing from registry: {c['id']}")
    return problems


def markdown(reg: dict[str, Any]) -> str:
    s = reg["summary"]
    lines = [
        "# Third-party registry",
        "",
        "Generated by `python scripts/compliance/third_party.py --write` — do not edit by hand. It lists every",
        "component from outside this repository, its licence, where its provenance is recorded and its verdict in",
        "the commercial profile (`docs/compliance/POLICY.md`).",
        "",
        f"- entries: **{s['entries']}** — " + ", ".join(f"{k}: {v}" for k, v in sorted(s["by_kind"].items())),
        "- commercial verdicts: " + ", ".join(f"{k}: {v}" for k, v in sorted(s["by_commercial"].items())),
        "",
        "## What may not ship in a commercial artifact",
        "",
        "| kind | name | licence | state | verdict |",
        "|---|---|---|---|---|",
    ]
    for e in sorted(reg["entries"], key=lambda x: (x["commercial"] != "blocked", x["kind"], x["name"].lower())):
        if e["commercial"] == "allowed":
            continue
        lines.append(f"| {e['kind']} | `{e['name']}` | {e['licence']} | {e['state']} | **{e['commercial']}** |")
    lines += ["", "The full machine-readable record, including the allowed components and their obligations, is",
              "`THIRD_PARTY_REGISTRY.json`.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    reg = build_registry()
    if args.write:
        OUT_JSON.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        OUT_MD.write_text(markdown(reg), encoding="utf-8")
        print(f"wrote {OUT_JSON}\nwrote {OUT_MD}", file=sys.stderr)
    if args.json:
        json.dump(reg, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
    s = reg["summary"]
    print(f"third-party registry: {s['entries']} entries "
          f"({', '.join(f'{k} {v}' for k, v in sorted(s['by_commercial'].items()))})")
    if args.check:
        for p in reg["problems"]:
            print(f"  ✗ {p}", file=sys.stderr)
        if not reg["problems"]:
            print("  ✓ third-party registry agrees with NOTICE, the profile and the dependency records")
        return 1 if reg["problems"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
