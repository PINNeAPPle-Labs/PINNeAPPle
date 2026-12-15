#!/usr/bin/env python
"""F1 - ScanCode results normalised into licence findings and a gate.

ScanCode runs outside this script (it is a large dependency and a slow scan): point this script at
the shard JSONs it wrote, or at one merged ``--json-pp`` file, and it produces
``docs/compliance/license_scan.json``:

* every ScanCode detection is classified with :mod:`policy` (the same table the rest of the
  compliance program uses) into a category and a verdict for source code in this repository;
* **substantive** detections - an actual licence text, a real header, an SPDX tag - are kept with
  file, line, expression, category and evidence rule; keyword-only matches (the word "GPL" inside a
  docstring that explains the licence policy, a SPDX id in a test fixture) are counted apart and do
  not become findings;
* a finding the repository accepts is recorded in ``docs/compliance/scan_triage.json`` with a reason;
  anything blocked and not triaged fails ``--check``.

The rule for this repository's own source: public-domain and permissive are allowed; weak copyleft
is a review (it is allowed only with the obligations in the policy); strong copyleft, network
copyleft, non-commercial, commercial-restriction, proprietary and unknown are blocked.

    python scripts/compliance/scan_report.py --scancode ~/compliance-runs/shards --write
    python scripts/compliance/scan_report.py --scancode scan.json --write --check
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "compliance" / "license_scan.json"
TRIAGE = ROOT / "docs" / "compliance" / "scan_triage.json"
SCHEMA = "pinneapple.license_scan/1"

#: matches below this relevance or length are words, not licences (ScanCode's bare-word rules score 50)
MIN_RELEVANCE = 80
MIN_MATCHED_LENGTH = 10
#: rule identifiers that identify a licence in code even when the matched span is short
_TAG_RULES = ("spdx", "license_id", "license_tag", "copyright", "license_ref")


def is_substantive(match: dict[str, Any]) -> bool:
    """True when a ScanCode match is licence evidence rather than a bare keyword."""
    relevance = float(match.get("rule_relevance") or match.get("score") or 0)
    length = int(match.get("matched_length") or 0)
    rule = (match.get("rule_identifier") or "").lower()
    if "bare_word" in rule or "bare_single_word" in rule:
        return False
    if relevance < MIN_RELEVANCE:
        return False
    if length >= MIN_MATCHED_LENGTH:
        return True
    return any(tag in rule for tag in _TAG_RULES)


def load_scancode(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one JSON-PP file or every ``*.json`` shard in a directory."""
    files: list[dict[str, Any]] = []
    tool: dict[str, Any] = {}
    paths = sorted(path.glob("*.json")) if path.is_dir() else [path]
    for p in paths:
        if p.name.startswith("_"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if "files" not in d:
            continue
        # ScanCode reports paths relative to the input it was given. Our scans are per directory (a single input,
        # because ScanCode does not accept a list of files as codebases), so restore the directory prefix that the
        # report's paths otherwise lose - a finding has to name the file in the repository, not in the shard.
        headers = d.get("headers") or [{}]
        inputs = (headers[0].get("options") or {}).get("input") or []
        base = ""
        if len(inputs) == 1:
            candidate = str(inputs[0]).strip().rstrip("/")
            if candidate and not re.search(r"\.[A-Za-z0-9]{1,8}$", candidate):
                base = candidate.lstrip("./")
        for f in d.get("files", []):
            if base and not str(f.get("path", "")).startswith(f"{base}/"):
                f["path"] = f"{base}/{f.get('path', '')}"
        files.extend(d.get("files", []))
        for header in d.get("headers", []):
            if header.get("tool_name") and not tool:
                tool = {"name": header.get("tool_name"), "version": header.get("tool_version"),
                        "options": header.get("options")}
    # a file that appears in two shards keeps one record (the one with the most detections)
    by_path: dict[str, dict[str, Any]] = {}
    for f in files:
        key = f.get("path", "")
        if key not in by_path or len(f.get("license_detections", [])) > len(by_path[key].get("license_detections", [])):
            by_path[key] = f
    return list(by_path.values()), tool


def verdict_for(category: str) -> str:
    if category in ("public-domain", "permissive"):
        return "allowed"
    if category == "weak-copyleft":
        return "review"
    return "blocked"


def _triage_match(path: str, licence_id: str, category: str, entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    for entry in entries:
        if entry.get("licence") not in (None, licence_id) and entry.get("category") not in (None, category):
            continue
        glob = entry.get("path") or entry.get("path_glob") or ""
        if glob and fnmatch.fnmatch(path, glob):
            return entry
    return None


def build_report(files: list[dict[str, Any]], tool: dict[str, Any],
                 triage_entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    triage_entries = triage_entries or []
    findings: list[dict[str, Any]] = []
    keyword_counts: Counter[str] = Counter()
    licences_found: Counter[str] = Counter()
    scanned = 0
    with_detections = 0
    for f in files:
        path = f.get("path", "")
        scanned += 1
        detections = f.get("license_detections") or []
        if detections:
            with_detections += 1
        for det in detections:
            substantive = [m for m in det.get("matches", []) if is_substantive(m)]
            expression = det.get("license_expression") or ""
            if not substantive:
                keyword_counts[policy.classify(expression)] += 1
                continue
            spdx_expr = " AND ".join(sorted({m.get("license_expression_spdx") or m.get("license_expression")
                                             for m in substantive}))
            category = policy.classify(spdx_expr)
            ids = policy.licences_in(spdx_expr)
            for i in ids:
                licences_found[i] += 1
            best = max(substantive, key=lambda m: (m.get("rule_relevance", 0), m.get("matched_length", 0)))
            verdict = verdict_for(category)
            finding = {
                "path": path,
                "start_line": best.get("start_line"),
                "end_line": best.get("end_line"),
                "scancode_expression": expression,
                "licence_expression": spdx_expr,
                "licences": ids,
                "category": category,
                "verdict": verdict,
                "match": {"score": best.get("score"), "rule_relevance": best.get("rule_relevance"),
                          "matched_length": best.get("matched_length"),
                          "rule_identifier": best.get("rule_identifier")},
            }
            triage = _triage_match(path, ids[0] if ids else "", category, triage_entries) if verdict != "allowed" else None
            if triage is not None:
                finding["triaged"] = True
                finding["triage"] = {"reason": triage.get("reason", ""), "approved_by": triage.get("approved_by", ""),
                                     "date": triage.get("date", "")}
                finding["effective_verdict"] = "waived"
            else:
                finding["triaged"] = False
                finding["effective_verdict"] = verdict
            findings.append(finding)

    findings.sort(key=lambda x: (x["effective_verdict"] != "blocked", x["effective_verdict"] != "review", x["path"]))
    by_category = Counter(f["category"] for f in findings)
    by_verdict = Counter(f["effective_verdict"] for f in findings)
    blocked = [f for f in findings if f["effective_verdict"] == "blocked"]
    review = [f for f in findings if f["effective_verdict"] == "review"]
    return {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "tool": tool or {"name": "scancode-toolkit"},
        "scope": {"scanned_files": scanned, "files_with_detections": with_detections,
                  "filter": {"min_relevance": MIN_RELEVANCE, "min_matched_length": MIN_MATCHED_LENGTH,
                             "note": "bare-word and short keyword matches are counted apart, not as findings"}},
        "summary": {
            "findings": len(findings),
            "by_category": dict(by_category),
            "by_verdict": dict(by_verdict),
            "licences": dict(licences_found.most_common()),
            "keyword_only_detections": sum(keyword_counts.values()),
            "keyword_only_by_category": dict(keyword_counts),
            "blocked": len(blocked),
            "review": len(review),
            "waived": by_verdict.get("waived", 0),
        },
        "findings": findings,
        "compliant": not blocked,
    }


def check(report: dict[str, Any], triage_entries: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    for f in report["findings"]:
        if f["effective_verdict"] == "blocked":
            problems.append(f"blocked licence in source: {f['path']}:{f['start_line']} "
                            f"{f['licence_expression']} ({f['category']})")
    blocked_keys = {(f["path"], f["licence_expression"]) for f in report["findings"]}
    for entry in triage_entries:
        glob = entry.get("path") or entry.get("path_glob") or ""
        if glob and not any(fnmatch.fnmatch(p, glob) for p, _ in blocked_keys):
            problems.append(f"stale triage entry (matches no finding): {glob}")
    if report["scope"]["scanned_files"] == 0:
        problems.append("scan is empty: no files were read from the ScanCode input")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scancode", required=True, help="ScanCode JSON file or directory of shard JSONs")
    parser.add_argument("--triage", default=str(TRIAGE), help="triage file (default docs/compliance/scan_triage.json)")
    parser.add_argument("--out", default=str(OUT), help="report path")
    parser.add_argument("--write", action="store_true", help="write the report JSON")
    parser.add_argument("--check", action="store_true", help="exit 1 when a blocked finding is not triaged")
    args = parser.parse_args(argv)

    triage_path = Path(args.triage)
    triage_entries = json.loads(triage_path.read_text(encoding="utf-8")).get("entries", []) if triage_path.is_file() else []
    files, tool = load_scancode(Path(args.scancode))
    report = build_report(files, tool, triage_entries)
    if args.write:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)
    s = report["summary"]
    print(f"scanned {report['scope']['scanned_files']} files, {s['findings']} findings "
          f"(blocked {s['blocked']}, review {s['review']}, waived {s['waived']}); "
          f"keyword-only detections {s['keyword_only_detections']}")
    if args.check:
        problems = check(report, triage_entries)
        for p in problems:
            print(f"  ✗ {p}", file=sys.stderr)
        if not problems:
            print("  ✓ license scan gate: no untriaged blocked licence")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
