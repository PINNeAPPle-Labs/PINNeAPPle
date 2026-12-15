#!/usr/bin/env python
"""F0 - the inventory: repository, direct and transitive dependencies, solvers, models, datasets.

Writes ``docs/compliance/inventory.json``. Everything in it is read from the tree or from an
interpreter's installed metadata; nothing is guessed:

* **repository** - name, version, licence, requires-python, extras, git commit of the checkout;
* **direct dependencies** - every requirement in ``pyproject.toml`` core and extras, with its floor;
* **transitive dependencies** - the distributions actually installed in the recording environment
  (``--python``), each with its version, declared licence and the distributions it requires; edges to
  the direct names come from ``Requires-Dist`` and the closure is computed, not assumed;
* **solvers** - the external-solver backends (class, kind, licence requirement text) and every module
  under ``pinneapple_simulation/external_solvers/``, including the ones not registered yet;
* **models** and **datasets** - the public resources catalogued in ``pinneapple_catalog/resources.py``
  with the licence and commercial status each entry carries.

    python scripts/compliance/inventory.py --write
    python scripts/compliance/inventory.py --python path/to/python --write
    python scripts/compliance/inventory.py --json
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "compliance" / "inventory.json"
SCHEMA = "pinneapple.compliance_inventory/1"

#: probe run in the target interpreter: distributions, their metadata licence and their requirement names
_ENV_PROBE = r"""
import importlib.metadata as m, json, re
from pathlib import Path
def from_files(d):
    base = Path(str(d._path))
    candidates = []
    for pattern in ("licenses/*", "LICENSE*", "COPYING*", "NOTICE*"):
        candidates += [p for p in base.glob(pattern) if p.is_file()]
    for path in candidates[:8]:
        try:
            text = path.read_text(errors="replace")[:20000]
        except OSError:
            continue
        if "Apache License" in text:
            return "Apache-2.0"
        if "GNU LESSER GENERAL PUBLIC LICENSE" in text or "GNU Library General Public License" in text:
            return "LGPL-3.0-only" if "Version 3" in text else "LGPL-2.1-only"
        if "GNU GENERAL PUBLIC LICENSE" in text:
            return "GPL-3.0-only" if "Version 3" in text else "GPL-2.0-only"
        if "Mozilla Public License" in text:
            return "MPL-2.0"
        if "ISC License" in text or "Permission to use, copy, modify, and/or distribute" in text:
            return "ISC"
        if "MIT License" in text or "Permission is hereby granted, free of charge" in text:
            return "MIT"
        if "Redistribution and use in source and binary forms" in text:
            return "BSD-3-Clause" if "Neither the name" in text else "BSD-2-Clause"
        if "The Unlicense" in text or "This is free and unencumbered software" in text:
            return "Unlicense"
    return ""
def lic(d):
    meta = d.metadata
    expr = (meta.get("License-Expression") or "").strip()
    if expr:
        return expr
    cls = [c.split("::")[-1].strip() for c in (meta.get_all("Classifier") or []) if c.startswith("License ::")]
    cls = [c for c in cls if c.lower() not in ("osi approved", "unknown")]
    if cls:
        return "; ".join(dict.fromkeys(cls))
    raw = (meta.get("License") or "").strip()
    first = raw.splitlines()[0].strip() if raw else ""
    if first and len(first) <= 120 and first.upper() not in ("OSI APPROVED", "UNKNOWN") \
            and not first.lower().startswith("copyright"):
        return first
    return from_files(d)
out = []
for d in m.distributions():
    name = (d.metadata.get("Name") or "").strip()
    if not name:
        continue
    reqs = []
    for r in (d.requires or []):
        n = re.split(r"[<>=!~;\[@ ]", r.strip(), maxsplit=1)[0].strip().lower().replace("_", "-")
        if n:
            reqs.append(n)
    out.append({"name": name, "version": (d.version or "").strip(), "licence": lic(d),
                "requires": sorted(set(reqs))})
print(json.dumps(out))
"""


def normalise_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def parse_requirement(req: str) -> dict[str, str]:
    """Split one PEP 508 requirement string into name, specifier, marker and direct URL."""
    text = req.strip()
    marker = ""
    if ";" in text:
        text, marker = [p.strip() for p in text.split(";", 1)]
    url = ""
    if " @ " in text:
        left, right = text.split(" @ ", 1)
        url = right.strip()
        text = left.strip()
    m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(.*)$", text)
    if not m:
        return {"name": text, "specifier": "", "marker": marker, "url": url}
    return {"name": m.group(1), "specifier": m.group(2).strip(), "marker": marker, "url": url}


def read_pyproject(path: Path = ROOT / "pyproject.toml") -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def repository_record(project: dict[str, Any]) -> dict[str, Any]:
    commit = ""
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=10).stdout.strip()
    except Exception:
        pass
    return {"name": project.get("name", ""), "version": project.get("version", ""),
            "licence": project.get("license", ""), "requires_python": project.get("requires-python", ""),
            "description": project.get("description", ""), "commit": commit, "path": str(ROOT)}


def direct_dependencies(project: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {"core": [parse_requirement(r) for r in project.get("dependencies", [])]}
    for extra, reqs in sorted((project.get("optional-dependencies") or {}).items()):
        out[extra] = [parse_requirement(r) for r in reqs]
    return out


def env_snapshot(python: str) -> list[dict[str, Any]]:
    result = subprocess.run([python, "-c", _ENV_PROBE], capture_output=True, text=True, timeout=180)
    if result.returncode != 0:
        raise RuntimeError(f"environment probe failed on {python}: {result.stderr.strip()[:500]}")
    return json.loads(result.stdout)


def flatten_direct(direct: dict[str, list[dict[str, str]]]) -> dict[str, list[str]]:
    """normalised dependency name -> the scopes (``core`` or extra names) that declare it."""
    scopes: dict[str, list[str]] = {}
    for scope, reqs in direct.items():
        for req in reqs:
            scopes.setdefault(normalise_name(req["name"]), [])
            if scope not in scopes[normalise_name(req["name"])]:
                scopes[normalise_name(req["name"])].append(scope)
    return scopes


def dependency_closure(installed: list[dict[str, Any]], roots: set[str]) -> tuple[set[str], dict[str, list[str]]]:
    """The names reachable from ``roots`` through ``Requires-Dist`` edges, and who requires each name."""
    by_name = {normalise_name(d["name"]): d for d in installed}
    reached: set[str] = set()
    parents: dict[str, list[str]] = {}
    stack = [r for r in roots if r in by_name]
    reached.update(stack)
    while stack:
        name = stack.pop()
        for req in by_name.get(name, {}).get("requires", []):
            parents.setdefault(req, [])
            if name not in parents[req]:
                parents[req].append(name)
            if req in by_name and req not in reached:
                reached.add(req)
                stack.append(req)
    return reached, parents


def transitive_dependencies(installed: list[dict[str, Any]], direct_scopes: dict[str, list[str]]) -> dict[str, Any]:
    roots = set(direct_scopes)
    reached, parents = dependency_closure(installed, roots)
    packages = []
    for d in sorted(installed, key=lambda x: normalise_name(x["name"])):
        name = normalise_name(d["name"])
        packages.append({
            "name": d["name"], "normalised_name": name, "version": d["version"], "licence": d["licence"],
            "direct": name in roots,
            "scopes": direct_scopes.get(name, []),
            "transitive": name not in roots and name in reached,
            "required_by": parents.get(name, []),
            "requires": d.get("requires", []),
        })
    direct_missing = sorted(n for n in roots if n not in {p["normalised_name"] for p in packages})
    return {
        "packages": packages,
        "summary": {"total": len(packages),
                    "direct": sum(1 for p in packages if p["direct"]),
                    "transitive": sum(1 for p in packages if p["transitive"]),
                    "unrelated_to_declared": sum(1 for p in packages
                                                 if not p["direct"] and not p["transitive"]),
                    "declared_not_installed": direct_missing},
    }


def solvers_record() -> dict[str, Any]:
    base = ROOT / "src" / "pinneapple_simulation" / "external_solvers"
    modules = []
    for path in sorted(base.rglob("*.py")):
        rel = path.relative_to(base).as_posix()
        if "__pycache__" in rel:
            continue
        modules.append(rel)
    backends: list[dict[str, Any]] = []
    backends_file = base / "backends.py"
    if backends_file.is_file():
        tree = ast.parse(backends_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            bases = [ast.unparse(b) for b in node.bases]
            if not any("ExternalSolver" in b for b in bases):
                continue
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            licence_text = ""
            kind = ""
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign):
                    for target in sub.targets:
                        if isinstance(target, ast.Name) and target.id == "kind" and isinstance(sub.value, ast.Constant):
                            kind = str(sub.value.value)
                if isinstance(sub, ast.Call) and getattr(sub.func, "id", "") == "Requirement" and sub.args:
                    first = sub.args[0]
                    if isinstance(first, ast.Name) and first.id == "LICENCE" and len(sub.args) >= 4:
                        last = sub.args[-1]
                        if isinstance(last, ast.Constant):
                            licence_text = str(last.value)
            backends.append({"class": node.name, "kind": kind, "summary": doc[0] if doc else "",
                             "licence_requirement": licence_text})
    # the solver modules that are adapters but are not registered in the contract yet
    registered_kinds = {b["kind"] for b in backends}
    adapters = {}
    for path in sorted(base.glob("*.py")):
        if path.name in ("__init__.py", "contract.py", "backends.py", "field_contract.py", "generic_contract.py",
                         "mesh_export.py", "mesh_import.py", "native_ingest.py", "field_export.py", "campaign_cases.py"):
            continue
        adapters[path.stem] = {"module": f"pinneapple_simulation.external_solvers.{path.stem}",
                               "registered_in_contract": path.stem in registered_kinds}
    return {"modules": modules, "backends": backends, "adapters": adapters,
            "registered_kinds": sorted(registered_kinds)}


def _literal_kwargs(call: ast.Call) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kw in call.keywords:
        if kw.arg is None:
            continue
        try:
            out[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            continue
    return out


def resources_record() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    path = ROOT / "src" / "pinneapple_catalog" / "resources.py"
    if not path.is_file():
        return [], []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    models: list[dict[str, Any]] = []
    datasets: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_r":
            kw = _literal_kwargs(node)
            if "id" not in kw:
                continue
            rec = {k: kw.get(k) for k in ("id", "name", "kind", "domain", "license", "commercial", "url",
                                          "rating", "hf_repo", "tags") if k in kw}
            rec["tags"] = list(rec.get("tags", ()))
            if rec.get("kind") == "model":
                models.append(rec)
            elif rec.get("kind") == "dataset":
                datasets.append(rec)
    return models, datasets


def build_inventory(python: str | None = None, *, include_env: bool = True) -> dict[str, Any]:
    project = read_pyproject()["project"]
    direct = direct_dependencies(project)
    scopes = flatten_direct(direct)
    transitive: dict[str, Any] = {"packages": [], "summary": {}}
    env_info: dict[str, Any] = {"python": python or sys.executable, "observed": False}
    if include_env:
        installed = env_snapshot(python or sys.executable)
        transitive = transitive_dependencies(installed, scopes)
        env_info = {"python": python or sys.executable, "observed": True,
                    "distributions": len(installed)}
    models, datasets = resources_record()
    return {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "repository": repository_record(project),
        "direct_dependencies": direct,
        "transitive_dependencies": transitive,
        "environment": env_info,
        "solvers": solvers_record(),
        "models": models,
        "datasets": datasets,
        "summary": {
            "extras": len(direct) - 1,
            "direct_core": len(direct.get("core", [])),
            "declared_names": len(scopes),
            "installed_direct": transitive["summary"].get("direct", 0),
            "installed_transitive": transitive["summary"].get("transitive", 0),
            "solver_backends": len(solvers_record()["backends"]),
            "solver_modules": len(solvers_record()["modules"]),
            "models": len(models),
            "datasets": len(datasets),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--python", default=None, help="interpreter whose installed metadata is the env snapshot")
    parser.add_argument("--no-env", action="store_true", help="skip the installed/transitive snapshot")
    parser.add_argument("--write", action="store_true", help=f"write {OUT.relative_to(ROOT)}")
    parser.add_argument("--out", default=None, help="write the JSON to this path instead")
    parser.add_argument("--json", action="store_true", help="print the inventory to stdout")
    args = parser.parse_args(argv)
    inv = build_inventory(args.python, include_env=not args.no_env)
    if args.json:
        json.dump(inv, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
    if args.write or args.out:
        target = Path(args.out) if args.out else OUT
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(inv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {target}", file=sys.stderr)
    if not (args.json or args.write or args.out):
        s = inv["summary"]
        print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
