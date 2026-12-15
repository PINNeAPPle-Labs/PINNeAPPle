#!/usr/bin/env python
"""F8/F4 - SPDX 2.3 and CycloneDX 1.5 SBOMs for any repository in the ecosystem.

The core :mod:`sbom` module is tied to the PINNeAPPle tree because it also inventories solvers, catalog
resources and datasets. This sibling reads only a repository's ``pyproject.toml`` and an interpreter's
installed metadata, so the Studio, VeriPhysics and the other Python checkouts can have the same two
documents without pretending they have the core's scientific inventory.

    python scripts/compliance/repo_sbom.py --root ../pinneapple-studio --python ../pinneapple-studio/.venv/bin/python --write
    python scripts/compliance/repo_sbom.py --root ../veriphysics --check
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inventory  # noqa: E402
import sbom  # noqa: E402

SCHEMA = "pinneapple.repo_sbom/1"


def _licence(project: dict[str, Any], root: Path) -> str:
    raw = project.get("license", "")
    if isinstance(raw, dict):
        raw = raw.get("text") or raw.get("file") or ""
    raw = str(raw or "").strip()
    if raw:
        return raw
    licence = root / "LICENSE"
    if licence.is_file():
        text = licence.read_text(encoding="utf-8", errors="replace")[:2000]
        if "Apache License" in text:
            return "Apache-2.0"
        if "MIT License" in text:
            return "MIT"
        if "ISC License" in text:
            return "ISC"
        if "All rights reserved" in text:
            return "LicenseRef-Proprietary"
    return "LicenseRef-Proprietary"


def _git_commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return ""


def build(root: Path, python: str | None = None, include: list[str] | None = None) -> dict[str, Any]:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        raise SystemExit(f"no pyproject.toml in {root}")
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = data.get("project") or {}
    direct = inventory.direct_dependencies(project)
    scopes = inventory.flatten_direct(direct)
    # Packages the image installs outside pyproject (the PINNeAPPle library itself, for the Studio) are
    # still part of the product SBOM; name them and they join the closure as a runtime dependency.
    for name in include or []:
        scopes.setdefault(inventory.normalise_name(name), []).append("runtime")
    installed = inventory.env_snapshot(python or sys.executable)
    transitive = inventory.transitive_dependencies(installed, scopes)
    return {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "repository": {"name": project.get("name", root.name), "version": project.get("version", "0.0.0"),
                       "licence": _licence(project, root), "requires_python": project.get("requires-python", ""),
                       "description": project.get("description", ""), "commit": _git_commit(root),
                       "path": str(root)},
        "direct_dependencies": direct,
        "transitive_dependencies": transitive,
        "environment": {"python": python or sys.executable, "observed": True, "distributions": len(installed)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="repository checkout with a pyproject.toml")
    parser.add_argument("--python", default=None, help="interpreter whose installed set is the closure")
    parser.add_argument("--include", action="append", default=[], metavar="DIST",
                        help="installed distribution the image adds outside pyproject (repeatable)")
    parser.add_argument("--out-dir", default=None, help="default: <root>/docs/compliance/sbom")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir) if args.out_dir else root / "docs" / "compliance" / "sbom"
    inv = build(root, args.python, args.include)
    repo = inv["repository"]
    created = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    spdx = sbom._build_spdx(inv, created)  # noqa: SLF001 - the builders are the shared implementation
    cdx = sbom._build_cdx(inv, created)    # noqa: SLF001
    name = f"{repo['name']}-{repo['version']}"
    spdx_path = out_dir / f"{name}.spdx.json"
    cdx_path = out_dir / f"{name}.cdx.json"
    if args.write:
        out_dir.mkdir(parents=True, exist_ok=True)
        spdx_path.write_text(json.dumps(spdx, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        cdx_path.write_text(json.dumps(cdx, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {spdx_path}\nwrote {cdx_path}", file=sys.stderr)
    problems = sbom.validate_spdx(spdx) + sbom.validate_cdx(cdx)
    if args.check:
        if not spdx_path.is_file() or not cdx_path.is_file():
            problems.append(f"SBOM documents not found: expected {spdx_path.name} and {cdx_path.name}")
        else:
            committed_spdx = json.loads(spdx_path.read_text(encoding="utf-8"))
            committed_cdx = json.loads(cdx_path.read_text(encoding="utf-8"))
            if committed_spdx.get("name") != name:
                problems.append(f"SPDX name {committed_spdx.get('name')!r} != {name!r}")
            if committed_cdx.get("metadata", {}).get("component", {}).get("version") != repo["version"]:
                problems.append("CycloneDX root version does not match pyproject")
            problems += sbom.validate_spdx(committed_spdx) + sbom.validate_cdx(committed_cdx)
        for p in problems:
            print(f"  ✗ {p}", file=sys.stderr)
        if not problems:
            print(f"  ✓ SBOM gate: {name} has valid SPDX 2.3 and CycloneDX 1.5 documents")
        return 1 if problems else 0
    print(f"{name}: SPDX {len(spdx['packages'])} packages, CycloneDX {len(cdx['components'])} components, "
          f"{len(inv['direct_dependencies'])} scopes")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
