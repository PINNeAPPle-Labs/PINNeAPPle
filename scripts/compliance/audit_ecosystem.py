#!/usr/bin/env python
"""F8 - the ecosystem audit: the same compliance questions asked of every repository in the workspace.

Walks the sibling repositories (and the ``saas/`` directory of the core checkout, which is deliberately not
tracked) and records, per repository:

* **licence** - the licence file's family (Apache-2.0, MIT, proprietary, none) and the notice files;
* **compliance tooling** - `scripts/compliance`, `scripts/licensing`, `scripts/license_inventory.py`,
  `docs/compliance`, `docs/licensing.md`, `docs/dev/LICENCIAMENTO.md`;
* **SBOM** - a committed CycloneDX or SPDX document, and where;
* **dependencies** - how many are declared and whether any known copyleft/non-commercial component is declared
  (gmsh, jaxfluids, emmiai-noether, asyncua, cadquery/OCCT, Ansys, MATLAB);
* **source licence headers** - a bounded scan for `SPDX-License-Identifier` GPL/AGPL/LGPL or GNU licence text in
  the first lines of source files (for the core repository, the full ScanCode report is used instead);
* **verdict** - ``high-risk`` (no licence, copyleft source, or non-commercial dependency), ``gaps`` (missing
  notice/SBOM/tooling), or ``compliant``.

Repositories are classified by name (core, product, apps, domain, site, research, tools). The audit is
read-only for the siblings: it writes only into the core repository's ``docs/compliance/audit/``.

    python scripts/compliance/audit_ecosystem.py --root .. --write
    python scripts/compliance/audit_ecosystem.py --root .. --check        # fails if a product repo is high-risk
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "compliance" / "audit"
SCHEMA = "pinneapple.ecosystem_audit/1"

_LICENCE_FILES = ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING", "COPYING.md", "LICENCE")
_NOTICE_FILES = ("NOTICE", "NOTICE.md", "NOTICE.txt", "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICE.md")
_TOOLING = ("scripts/compliance", "scripts/licensing", "scripts/license_inventory.py",
            "docs/compliance", "docs/licensing.md", "docs/dev/LICENCIAMENTO.md", "docs/dev/SBOM.json",
            "docs/COMPLIANCE.md", "docs/LICENSE_PROVENANCE_GATE.md")
_SBOM_GLOBS = ("docs/dev/SBOM.json", "docs/compliance/sbom/*.json", "sbom/*.json", "sbom.json",
               "docs/dev/sbom/*.json")
_SOURCE_EXT = {".py", ".js", ".ts", ".jsx", ".tsx", ".c", ".h", ".cpp", ".cu", ".f90", ".f", ".jl", ".m"}
_COPYLEFT_HEADER = re.compile(r"SPDX-License-Identifier:\s*.*?(A?GPL|LGPL)|"
                              r"GNU (Affero )?(Lesser )?General Public License", re.I)
_COMMENT = re.compile(r"^\s*(#|//|/\*|\*|--|<!--|;;)")
_RESTRICTED = {
    "gmsh": "GPL-2.0-or-later", "jaxfluids": "GPL-3.0-only", "emmiai-noether": "LicenseRef-ENPL",
    "asyncua": "LGPL-3.0-or-later", "cadquery": "Apache-2.0 (pulls LGPL OCCT)",
    "pymapdl-reader": "MIT (Ansys data terms)", "pyfluent": "MIT (Ansys data terms)",
    "petsc4py": "BSD-2-Clause (PETSc terms)", "fenics-dolfinx": "LGPL-3.0", "dolfinx": "LGPL-3.0",
}
_CORE_NAMES = {"pinneapple", "pp-aiphysics", "pp-aiphysics-compat", "wt-compliance-core"}
_CATEGORIES = (
    ("product", ("pinneapple-studio", "veriphysics", "opportunity", "lead-engine", "products", "pinnfactory",
                 "physcurator", "pinnaitor", "tempest", "helm", "liminal", "furio", "reality2physics",
                 "wt-compliance-vp", "wt-compliance-studio")),
    ("apps", ("pinneapple-apps", "pinneapple-arena", "pinneapple-simr")),
    ("domain", ("aerospace", "automotive", "cfd", "climate", "defense", "energy", "maritime", "oilgas",
                "splashcfd", "research", "benchmark", "casos-de-sucesso", "talk", "creator", "os")),
    ("site", ("github.io", "-site")),
)


def category_of(name: str) -> str:
    low = name.lower()
    if low in _CORE_NAMES:
        return "core"
    for category, needles in _CATEGORIES:
        if any(n in low for n in needles):
            return category
    return "tools"


def git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def licence_family(text: str) -> str:
    low = text.lower()
    if "apache license" in low and "version 2.0" in low:
        return "Apache-2.0"
    if "mit license" in low or re.search(r"permission is hereby granted, free of charge", low):
        return "MIT"
    if "all rights reserved" in low or "proprietary" in low or "confidential" in low:
        return "Proprietary"
    if "gnu general public license" in low:
        return "GPL"
    return "Other"


def licence_info(repo: Path) -> dict[str, Any]:
    for name in _LICENCE_FILES:
        path = repo / name
        if path.is_file():
            return {"file": name, "family": licence_family(path.read_text(encoding="utf-8", errors="ignore")[:20000])}
    return {"file": "", "family": "none"}


def notices(repo: Path) -> list[str]:
    return [n for n in _NOTICE_FILES if (repo / n).is_file()]


def tooling(repo: Path) -> list[str]:
    return [t for t in _TOOLING if (repo / t).exists()]


def sboms(repo: Path) -> list[str]:
    found = []
    for pattern in _SBOM_GLOBS:
        found.extend(str(p.relative_to(repo)) for p in sorted(repo.glob(pattern)) if p.is_file())
    return sorted(dict.fromkeys(found))


def declared_dependencies(repo: Path) -> dict[str, Any]:
    path = repo / "pyproject.toml"
    if not path.is_file():
        return {"count": 0, "names": [], "restricted": []}
    try:
        project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
    except Exception:
        return {"count": 0, "names": [], "restricted": [], "error": "unreadable pyproject.toml"}
    reqs = list(project.get("dependencies", []))
    for extra in (project.get("optional-dependencies") or {}).values():
        reqs += list(extra)
    names = []
    restricted: dict[str, dict[str, str]] = {}
    for req in reqs:
        name = re.split(r"[<>=!~;\[@ ]", req.strip(), maxsplit=1)[0]
        names.append(name)
        low = name.lower().replace("_", "-")
        if low in _RESTRICTED:
            restricted[low] = {"name": name, "reason": _RESTRICTED[low]}
    return {"count": len(set(names)), "names": sorted(set(names)),
            "restricted": sorted(restricted.values(), key=lambda r: r["name"].lower())}


def source_scan(repo: Path, limit_files: int = 3000, limit_bytes: int = 600_000) -> dict[str, Any]:
    """Bounded header scan: GPL/AGPL/LGPL identifiers or GNU licence text near the top of source files."""
    hits: list[dict[str, Any]] = []
    scanned = 0
    for path in repo.rglob("*"):
        if scanned >= limit_files:
            break
        if not path.is_file() or path.suffix.lower() not in _SOURCE_EXT:
            continue
        parts = set(path.parts)
        if parts & {"node_modules", ".git", "docs", "site-packages", "venv", ".venv", "__pycache__"}:
            continue
        try:
            if path.stat().st_size > limit_bytes:
                continue
            head = path.read_text(encoding="utf-8", errors="ignore")[:8000]
        except Exception:
            continue
        scanned += 1
        for i, line in enumerate(head.splitlines()[:80], start=1):
            if _COPYLEFT_HEADER.search(line) and _COMMENT.search(line):
                hits.append({"path": str(path.relative_to(repo)), "line": i, "text": line.strip()[:160]})
                break
        if len(hits) >= 40:
            break
    return {"scanned_files": scanned, "header_hits": hits}


def core_scan_summary() -> dict[str, Any] | None:
    path = ROOT / "docs" / "compliance" / "license_scan.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return {"source": "docs/compliance/license_scan.json", "scanned_files": report.get("scope", {}).get("scanned_files"),
            "findings": report.get("summary", {}).get("findings"),
            "blocked": report.get("summary", {}).get("blocked"),
            "compliant": report.get("compliant")}


def audit_repo(repo: Path, category: str | None = None) -> dict[str, Any]:
    name = repo.name
    info = {
        "name": name, "path": str(repo), "category": category or category_of(name),
        "tracked": (repo / ".git").exists(),
        "remote": git(repo, "remote", "get-url", "origin"),
        "branch": git(repo, "branch", "--show-current"),
        "commit": git(repo, "rev-parse", "--short", "HEAD"),
        "dirty_files": len([line for line in git(repo, "status", "--porcelain").splitlines() if line.strip()]),
        "licence": licence_info(repo),
        "notices": notices(repo),
        "tooling": tooling(repo),
        "sboms": sboms(repo),
        "dependencies": declared_dependencies(repo),
    }
    scan = core_scan_summary() if info["category"] == "core" and repo.resolve() == ROOT.resolve() else None
    info["scan"] = scan or {**source_scan(repo), "source": "header scan"}
    problems: list[str] = []
    gaps: list[str] = []
    if info["licence"]["family"] == "none":
        problems.append("no licence file at the repository root")
    if info["licence"]["family"] in ("GPL",):
        problems.append("repository licence is GPL")
    restricted = ", ".join(f"{r['name']} ({r['reason']})" for r in info["dependencies"].get("restricted", []))
    has_profile = (repo / "docs" / "compliance" / "commercial_profile.json").is_file()
    if restricted:
        # A library/domain repository declares a copyleft component as an optional extra and documents the decision;
        # a product that installs it in the artifact is the boundary problem. The tooling is what tells them apart.
        if info["category"] in ("product", "saas"):
            problems.append(f"product declares restricted/copyleft components: {restricted}")
        elif info["tooling"] and has_profile:
            info["restricted_reviewed"] = True
        elif info["tooling"]:
            gaps.append(f"restricted components declared as optional extras (review the profile): {restricted}")
        else:
            problems.append(f"declares restricted/copyleft components with no compliance tooling: {restricted}")
    hits = info["scan"].get("header_hits") or []
    if hits:
        problems.append(f"{len(hits)} source file(s) carry a GPL/AGPL/LGPL header (inspect before distribution)")
    if not info["notices"] and (repo / "pyproject.toml").is_file():
        gaps.append("no NOTICE / THIRD_PARTY_NOTICES")
    if not info["tooling"]:
        gaps.append("no licence/compliance tooling")
    if not info["sboms"] and (repo / "pyproject.toml").is_file():
        gaps.append("no committed SBOM")
    if info["dirty_files"]:
        gaps.append(f"{info['dirty_files']} uncommitted file(s)")
    if not info["tracked"]:
        gaps.append("not a git repository (source not versioned)")
    info["problems"] = problems
    info["gaps"] = gaps
    info["verdict"] = "high-risk" if problems else ("gaps" if gaps else "compliant")
    return info


def audit(root: Path, extras: tuple[Path, ...] = ()) -> dict[str, Any]:
    repos = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / ".git").exists()]
    entries = [audit_repo(p) for p in repos]
    entries += [audit_repo(p) for p in extras if p.is_dir() and p not in repos]
    saas = root / "PINNeAPPle" / "saas"
    if saas.is_dir():
        entry = audit_repo(saas, category="saas")
        entry["name"] = "PINNeAPPle/saas"
        entry["tracked"] = False
        entry["gaps"] = sorted(set(entry["gaps"] + ["contains the SaaS products, deliberately untracked in the core checkout"]))
        entry["verdict"] = "high-risk" if entry["problems"] else "gaps"
        entries.append(entry)
    forks = root / "forkes"
    if forks.is_dir():
        forks_repos = [p.name for p in sorted(forks.iterdir()) if p.is_dir() and (p / ".git").exists()]
    else:
        forks_repos = []
    # keep machine-specific absolute paths out of the committed evidence
    for entry in entries:
        path = Path(entry["path"])
        try:
            entry["path"] = str(path.relative_to(root))
        except ValueError:
            entry["path"] = f"../{path.name}"
    by_verdict = Counter(e["verdict"] for e in entries)
    by_category = Counter(e["category"] for e in entries)
    return {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "workspace": root.name,
        "repositories": entries,
        "external_clones_not_audited": forks_repos,
        "summary": {
            "repositories": len(entries),
            "by_verdict": dict(by_verdict),
            "by_category": dict(by_category),
            "no_licence": [e["name"] for e in entries if e["licence"]["family"] == "none"],
            "high_risk": [e["name"] for e in entries if e["verdict"] == "high-risk"],
            "gaps": [e["name"] for e in entries if e["verdict"] == "gaps"],
            "compliant": [e["name"] for e in entries if e["verdict"] == "compliant"],
            "with_sbom": [e["name"] for e in entries if e["sboms"]],
            "with_tooling": [e["name"] for e in entries if e["tooling"]],
        },
    }


def markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# Ecosystem compliance audit",
        "",
        f"Generated by `python scripts/compliance/audit_ecosystem.py --root <workspace> --write` on "
        f"{report['generated_at']}. The audit is read-only for the sibling repositories.",
        "",
        f"- repositories audited: **{s['repositories']}** — " + ", ".join(f"{k}: {v}" for k, v in sorted(s["by_verdict"].items())),
        f"- no licence file: **{len(s['no_licence'])}** — " + (", ".join(f"`{n}`" for n in s["no_licence"]) or "none"),
        f"- with a committed SBOM: **{len(s['with_sbom'])}** — " + (", ".join(f"`{n}`" for n in s["with_sbom"]) or "none"),
        f"- with compliance tooling: **{len(s['with_tooling'])}**",
        f"- external clones under `forkes/` (out of scope, not audited): {len(report['external_clones_not_audited'])}",
        "",
        "## Per repository",
        "",
        "| repository | category | licence | notices | SBOM | deps | restricted | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in sorted(report["repositories"], key=lambda x: (x["verdict"] != "high-risk", x["verdict"] != "gaps", x["name"])):
        lines.append(
            f"| `{e['name']}` | {e['category']} | {e['licence']['family']} | "
            f"{'yes' if e['notices'] else 'no'} | {'yes' if e['sboms'] else 'no'} | "
            f"{e['dependencies']['count']} | "
            f"{', '.join(r['name'] for r in e['dependencies'].get('restricted', [])) or '—'} | **{e['verdict']}** |")
    lines += ["", "## Findings", ""]
    for e in report["repositories"]:
        if not e["problems"] and not e["gaps"]:
            continue
        lines.append(f"### `{e['name']}` — {e['verdict']}")
        for p in e["problems"]:
            lines.append(f"- **problem:** {p}")
        for g in e["gaps"]:
            lines.append(f"- gap: {g}")
        if e["scan"].get("header_hits"):
            lines.append(f"- first header hit: `{e['scan']['header_hits'][0]['path']}:"
                         f"{e['scan']['header_hits'][0]['line']}` — {e['scan']['header_hits'][0]['text']}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(Path.home() / "Documents" / "GitHub" / "pinneapple-labs"),
                        help="workspace directory containing the sibling repositories")
    parser.add_argument("--also", action="append", default=[],
                        help="additional checkout to audit (repeatable), e.g. a compliance worktree")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true", help="fail if a product/category repository is high-risk")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    report = audit(root, tuple(Path(p).resolve() for p in args.also))
    if args.write:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "ecosystem_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
        (OUT_DIR / "ECOSYSTEM_AUDIT.md").write_text(markdown(report) + "\n", encoding="utf-8")
        print(f"wrote {OUT_DIR / 'ecosystem_audit.json'}\nwrote {OUT_DIR / 'ECOSYSTEM_AUDIT.md'}", file=sys.stderr)
    if args.json:
        json.dump(report, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
    s = report["summary"]
    print(f"ecosystem audit: {s['repositories']} repositories — "
          + ", ".join(f"{k} {v}" for k, v in sorted(s["by_verdict"].items()))
          + f"; {len(s['no_licence'])} without a licence file")
    if args.check:
        risky = [e for e in report["repositories"] if e["verdict"] == "high-risk" and e["category"] in ("core", "product", "saas")]
        for e in risky:
            print(f"  ✗ {e['name']}: {'; '.join(e['problems'])}", file=sys.stderr)
        if not risky:
            print("  ✓ no core/product repository is high-risk")
        return 1 if risky else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
