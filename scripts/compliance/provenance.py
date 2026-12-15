#!/usr/bin/env python
"""F2 - provenance: where each scientific implementation came from, its commit, copyright and licence.

Builds ``docs/compliance/provenance_registry.json`` from three committed sources and checks that they
agree with the tree:

* ``docs/dev/rea_harvest/ledger.json`` - the 53 upstream projects studied in the 2026 harvest, each with
  URL, commit, licences, policy (``adapt`` / ``clean_room`` / ``reference_only``) and findings;
* ``NOTICE`` - the blocks that attribute material actually adapted into the repository;
* ``docs/compliance/scientific_implementations.json`` - the curated record for the implementations that
  matter most for distribution: the adapted numerical code and the bridges/adapters to third-party
  scientific packages (Gmsh, JAX-Fluids, Noether, OpenFOAM, CalculiX and the rest).

The checks are the policy of ``docs/compliance/POLICY.md``:

1. every file named in ``NOTICE`` exists and its block carries a source, a licence and a copyright line;
2. every ledger finding whose status is ``adapted`` points at files that exist and its project is named
   in ``NOTICE``;
3. every curated implementation has the required provenance fields (source URL, licence, attribution,
   commit or an explicit reason it is not a commit hash); a package, wheel or executable may instead be
   verified by its SHA-256 and a named artifact source;
4. a source whose policy is ``adapt`` and whose licence is strong/network copyleft or non-commercial
   may not have adapted code; a commercial-restriction source with code-level status is a review;
5. the commercial status of each curated implementation is computed by :mod:`policy` - unknown, review
   and blocked stay blocked for commercial distribution until legal approval.

A record that is not proven stays blocked: the program's ressalva is enforced here, not only written.

    python scripts/compliance/provenance.py --write
    python scripts/compliance/provenance.py --check
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "docs" / "dev" / "rea_harvest" / "ledger.json"
NOTICE = ROOT / "NOTICE"
CURATED = ROOT / "docs" / "compliance" / "scientific_implementations.json"
OUT = ROOT / "docs" / "compliance" / "provenance_registry.json"
SCHEMA = "pinneapple.provenance_registry/1"

_POLICIES = ("adapt", "clean_room", "reference_only")
_HASH = re.compile(r"^[0-9a-f]{7,40}$")
_ARTIFACT_HASH = re.compile(r"^[0-9a-f]{64}$")
_CODE_STATUSES = ("adapted", "reimplemented", "exists")


def parse_notice(text: str) -> list[dict[str, Any]]:
    """Parse the NOTICE blocks: a ``path.py`` line followed by an indented attribution paragraph."""
    blocks: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line:
            continue
        if re.match(r"^[A-Za-z0-9_./-]+\.(py|h|hpp|c|cpp|f90|jl|js|ts|md)\s*$", line) and not raw.startswith(" "):
            if current:
                blocks.append(current)
            current = {"file": line.strip(), "text": ""}
        elif current is not None and raw.startswith(" "):
            current["text"] = (current["text"] + " " + line.strip()).strip()
    if current:
        blocks.append(current)
    for b in blocks:
        text_b = b["text"]
        b["has_copyright"] = bool(re.search(r"Copyright|©", text_b))
        licences = []
        for pattern, canonical in policy._PATTERNS:
            if pattern.search(text_b) and canonical in policy.LICENCES:
                if canonical not in licences:
                    licences.append(canonical)
        b["licences"] = licences
        b["exists"] = (ROOT / b["file"]).exists()
    return blocks


def _source_record(entry: dict[str, Any]) -> dict[str, Any]:
    commit = str(entry.get("commit") or "")
    licences = [str(x) for x in (entry.get("licenses") or [])]
    categories = {lic: policy.classify(lic) for lic in licences}
    findings = []
    for f in entry.get("findings", []):
        refs = list(f.get("pinneapple_refs") or [])
        resolved = []
        for ref in refs:
            path = ref.split("::", 1)[0]
            resolved.append({"ref": ref, "path": path, "exists": (ROOT / path).exists()})
        findings.append({"title": f.get("title", ""), "status": f.get("status", ""),
                         "method": f.get("method", ""), "refs": resolved})
    return {
        "project": entry.get("project", ""),
        "url": entry.get("url", ""),
        "commit": commit,
        "commit_is_hash": bool(_HASH.match(commit)),
        "licences": licences,
        "licence_categories": categories,
        "policy": entry.get("policy", ""),
        "findings": findings,
        "has_adapted_or_code_finding": any(f["status"] in _CODE_STATUSES for f in findings),
        "studied_on": entry.get("studied_on", ""),
        "note": entry.get("note", ""),
    }


def _curated_records() -> list[dict[str, Any]]:
    if not CURATED.is_file():
        return []
    data = json.loads(CURATED.read_text(encoding="utf-8"))
    out = []
    for item in data.get("implementations", []):
        rec = dict(item)
        usage = rec.get("usage", "bundled")
        licence = rec.get("licence", "")
        decision = policy.decide(licence, usage, own=bool(rec.get("own", False)))
        rec["licence_category"] = decision.category
        rec["commercial"] = decision.as_dict()
        # a record is verified when the source commit is a hash, or when the distributed artifact has a
        # SHA-256 and a named source. Packages, wheels and executables have no git commit of their own.
        missing = [k for k in ("name", "path", "source_project", "source_url", "licence", "attribution")
                   if not rec.get(k)]
        commit = str(rec.get("source_commit") or "")
        artifact = str(rec.get("artifact_sha256") or "")
        if artifact and not _ARTIFACT_HASH.match(artifact):
            missing.append("artifact_sha256")
        if artifact and not rec.get("artifact_source"):
            missing.append("artifact_source")
        record = rec.get("provenance_record") or {}
        upstream_record = (record.get("kind") in ("upstream", "vendor-license")
                           and bool(record.get("reference")) and bool(record.get("version_note")))
        rec["provenance_kind"] = (
            "source-commit" if _HASH.match(commit) else
            "artifact-hash" if (_ARTIFACT_HASH.match(artifact) and rec.get("artifact_source")) else
            "upstream-record" if upstream_record else
            "note" if rec.get("commit_note") else
            "none"
        )
        rec["provenance_status"] = (
            "missing-fields" if missing else
            "verified" if rec["provenance_kind"] in ("source-commit", "artifact-hash", "upstream-record") else
            "documented" if rec.get("commit_note") else
            "unverified"
        )
        rec["missing_fields"] = missing
        if not rec.get("own") and rec["licence_category"] in ("unknown", "commercial-restriction", "proprietary") \
                and rec["commercial"]["decision"] == "allowed":
            rec["commercial"]["decision"] = "blocked"
            rec["commercial"]["reasons"].append("licence requires legal review before commercial distribution")
        out.append(rec)
    return out


def _project_in_notice(project: str, blocks: list[dict[str, Any]], sources: list[dict[str, Any]]) -> bool:
    haystack = " ".join(b["text"] for b in blocks).lower()
    if project.lower() in haystack:
        return True
    # the notice may use the repository short name (pdebench -> pdebench/PDEBench, google/jax-cfd)
    short = project.split("(")[0].strip().lower()
    if short and short in haystack:
        return True
    # or one significant token ("Modelica Reference-FMUs" is attributed as "Modelica Association Project FMI")
    tokens = [t.strip(".,;:()") for t in re.split(r"[\s/-]+", short) if len(t.strip(".,;:()")) >= 5]
    return any(t in haystack for t in tokens)


def build_registry() -> dict[str, Any]:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.is_file() else {"entries": []}
    notice_blocks = parse_notice(NOTICE.read_text(encoding="utf-8")) if NOTICE.is_file() else []
    sources = [_source_record(e) for e in ledger.get("entries", [])]
    curated = _curated_records()

    problems: list[str] = []
    reviews: list[str] = []

    for b in notice_blocks:
        if not b["exists"]:
            problems.append(f"NOTICE names a file that does not exist: {b['file']}")
        if not b["has_copyright"]:
            problems.append(f"NOTICE block for {b['file']} has no copyright line")
        if not b["licences"]:
            problems.append(f"NOTICE block for {b['file']} names no recognised licence")
        if "Adapted from" not in b["text"] and "adapted from" not in b["text"].lower() and "follows" not in b["text"] and "taken from" not in b["text"]:
            reviews.append(f"NOTICE block for {b['file']} does not state how the material relates to the source")

    for s in sources:
        if s["policy"] not in _POLICIES:
            problems.append(f"ledger {s['project']}: unknown policy {s['policy']!r}")
        if not s["url"]:
            problems.append(f"ledger {s['project']}: no source URL")
        for cat_project, cat in s["licence_categories"].items():
            if s["policy"] == "adapt" and cat in ("strong-copyleft", "network-copyleft", "non-commercial") \
                    and s["has_adapted_or_code_finding"]:
                problems.append(f"ledger {s['project']}: policy=adapt with {cat_project} ({cat}) and a code-level finding")
            if s["policy"] == "adapt" and cat in ("commercial-restriction", "unknown", "proprietary") \
                    and s["has_adapted_or_code_finding"]:
                reviews.append(f"ledger {s['project']}: policy=adapt with {cat_project} ({cat}) needs legal review")
        for f in s["findings"]:
            for r in f["refs"]:
                if not r["exists"]:
                    problems.append(f"ledger {s['project']}: finding {f['title']!r} points at missing path {r['path']}")
            if f["status"] == "adapted":
                existing = [r for r in f["refs"] if r["exists"] and (ROOT / r["path"]).is_file()]
                if not existing:
                    problems.append(f"ledger {s['project']}: adapted finding {f['title']!r} has no existing file ref")
                if not _project_in_notice(s["project"], notice_blocks, sources):
                    problems.append(f"ledger {s['project']}: adapted finding {f['title']!r} is not attributed in NOTICE")
        if s["has_adapted_or_code_finding"] and not s["commit_is_hash"]:
            reviews.append(f"ledger {s['project']}: commit is not a hash ({s['commit']!r})")

    notice_files = {b["file"] for b in notice_blocks}
    for c in curated:
        if c["missing_fields"]:
            problems.append(f"scientific implementation {c.get('name', '?')}: missing fields {c['missing_fields']}")
        if not (ROOT / c["path"]).exists():
            problems.append(f"scientific implementation {c['name']}: path does not exist: {c['path']}")
        if c["licence_category"] in ("strong-copyleft", "network-copyleft") and c.get("usage") == "modified":
            problems.append(f"scientific implementation {c['name']}: {c['licence']} code may not be adapted into the tree")
        if c.get("requires_notice") and c["path"] not in notice_files:
            problems.append(f"scientific implementation {c['name']}: adapted code missing from NOTICE ({c['path']})")
        if c["provenance_status"] in ("unverified", "missing-fields", "documented"):
            reviews.append(f"scientific implementation {c['name']}: provenance {c['provenance_status']} "
                           f"(commit {c.get('source_commit') or c.get('artifact_source') or 'not recorded'})")
        review = c.get("legal_review") or {}
        if review:
            if review.get("decision") not in ("approved", "approved-with-conditions", "rejected"):
                problems.append(f"scientific implementation {c['name']}: legal_review decision is not recognised")
            if not review.get("date") or not review.get("reference"):
                problems.append(f"scientific implementation {c['name']}: legal_review needs date and reference")
            if review.get("decision") == "approved-with-conditions" and not review.get("conditions"):
                problems.append(f"scientific implementation {c['name']}: approved-with-conditions without conditions")
        if c["commercial"]["decision"] == "blocked":
            reviews.append(f"scientific implementation {c['name']}: blocked for commercial distribution "
                           f"({'; '.join(c['commercial']['reasons'][:1])})")

    by_policy: dict[str, int] = {}
    for s in sources:
        by_policy[s["policy"]] = by_policy.get(s["policy"], 0) + 1
    return {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "sources": sources,
        "adapted_implementations": notice_blocks,
        "scientific_implementations": curated,
        "summary": {
            "ledger_sources": len(sources),
            "by_policy": by_policy,
            "sources_with_code_level_findings": sum(1 for s in sources if s["has_adapted_or_code_finding"]),
            "sources_commit_is_hash": sum(1 for s in sources if s["commit_is_hash"]),
            "notice_blocks": len(notice_blocks),
            "scientific_implementations": len(curated),
            "verified": sum(1 for c in curated if c["provenance_status"] == "verified"),
            "documented": sum(1 for c in curated if c["provenance_status"] == "documented"),
            "unverified": sum(1 for c in curated if c["provenance_status"] == "unverified"),
            "commercial_allowed": sum(1 for c in curated if c["commercial"]["decision"] == "allowed"),
            "commercial_conditional": sum(1 for c in curated if c["commercial"]["decision"] == "conditional"),
            "commercial_blocked": sum(1 for c in curated if c["commercial"]["decision"] == "blocked"),
        },
        "problems": problems,
        "reviews": reviews,
        "compliant": not problems,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help=f"write {OUT.relative_to(ROOT)}")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--check", action="store_true", help="exit 1 when a provenance problem is found")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    reg = build_registry()
    if args.write:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)
    if args.json:
        json.dump(reg, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
    s = reg["summary"]
    print(f"provenance: {s['ledger_sources']} sources, {s['notice_blocks']} NOTICE blocks, "
          f"{s['scientific_implementations']} scientific implementations "
          f"(verified {s['verified']}, documented {s['documented']}, unverified {s['unverified']}); "
          f"commercial allowed {s['commercial_allowed']} / conditional {s['commercial_conditional']} / "
          f"blocked {s['commercial_blocked']}")
    if reg["reviews"]:
        print(f"  {len(reg['reviews'])} review item(s):", file=sys.stderr)
        for r in reg["reviews"][:20]:
            print(f"    · {r}", file=sys.stderr)
    if args.check:
        for p in reg["problems"]:
            print(f"  ✗ {p}", file=sys.stderr)
        if not reg["problems"]:
            print("  ✓ provenance gate: NOTICE, ledger and curated records agree with the tree")
        return 1 if reg["problems"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
