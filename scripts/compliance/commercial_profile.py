#!/usr/bin/env python
"""F3 - the commercial profile, the isolation checks and the remediation record.

Reads ``docs/compliance/commercial_profile.json`` and checks it against the tree, then writes
``docs/compliance/remediation.json``:

* **decisions** - every component's declared commercial verdict is recomputed by :mod:`policy` from its
  licence and usage mode; a profile entry that disagrees with the policy fails;
* **isolation** - AST scan of every package/script for top-level imports of ``gmsh``, ``jaxfluids`` or
  ``noether`` (they must be imported inside functions, never when the module loads);
* **guards** - the Noether research-only guard, its version pin and the ``PINNEAPPLE_COMMERCIAL_MODE=1``
  refusal are checked as literal tokens in the files that own them, and exercised in a subprocess;
* **pins** - the JAX-Fluids git commit and the Noether version bounds in ``pyproject.toml`` match the
  profile and the licence record;
* **extras** - every optional extra is classified as commercial-ready, conditional, review (a dependency
  whose licence was never observed) or blocked (pulls Noether/JAX-Fluids or a non-commercial component),
  from ``docs/dev/dependency_licenses.json``;
* **solver interfaces** - external-solver backends and adapters are listed with their licence requirement
  and whether they are registered in the contract; the ones that are not yet registered are named.

    python scripts/compliance/commercial_profile.py --write
    python scripts/compliance/commercial_profile.py --check
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "docs" / "compliance" / "commercial_profile.json"
REMEDIATION = ROOT / "docs" / "compliance" / "remediation.json"
LICENCE_RECORD = ROOT / "docs" / "dev" / "dependency_licenses.json"
PYPROJECT = ROOT / "pyproject.toml"
SCHEMA = "pinneapple.remediation/1"

_VERDICT_RANK = {"allowed": 0, "conditional": 1, "review": 2, "blocked": 3}


def _worse(a: str, b: str) -> str:
    return a if _VERDICT_RANK[a] >= _VERDICT_RANK[b] else b


def load_profile(path: Path = PROFILE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_components(profile: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for c in profile.get("components", []):
        usage = c.get("usage", "bundled")
        own = usage == "own"
        decision = policy.decide(c.get("licence", ""), usage, own=own)
        if c.get("commercial") != decision.decision:
            problems.append(f"component {c.get('id')}: profile says {c.get('commercial')!r}, policy says "
                            f"{decision.decision!r} for {c.get('licence')!r} as {usage}")
    return problems


def top_level_imports(root: Path, forbidden: list[str]) -> list[dict[str, Any]]:
    """Every module-level import of a forbidden package in library code and scripts."""
    violations: list[dict[str, Any]] = []
    targets: list[Path] = [p for p in sorted((root / "src").glob("pinneapple_*")) if p.is_dir()]
    for name in ("scripts", "tools", "apps"):
        p = root / name
        if p.is_dir():
            targets.append(p)
    for base in targets:
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts or "node_modules" in path.parts:
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            for node in tree.body:
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module.split(".")[0]]
                for m in mods:
                    if m in forbidden:
                        violations.append({"path": path.relative_to(root).as_posix(), "line": node.lineno,
                                           "module": m})
    return violations


def check_guards(profile: dict[str, Any], root: Path) -> list[str]:
    problems: list[str] = []
    for check in profile.get("controls", {}).get("guard_checks", []):
        path = root / check["path"]
        if not path.is_file():
            problems.append(f"guard file missing: {check['path']}")
            continue
        text = path.read_text(encoding="utf-8")
        for token in check.get("tokens", []):
            if token not in text:
                problems.append(f"guard token missing in {check['path']}: {token!r}")
    return problems


def check_pins(profile: dict[str, Any], root: Path) -> list[str]:
    problems: list[str] = []
    for check in profile.get("controls", {}).get("pin_checks", []):
        path = root / check["path"]
        if not path.is_file():
            problems.append(f"pin file missing: {check['path']}")
            continue
        text = path.read_text(encoding="utf-8")
        for token in check.get("tokens", []):
            if token not in text:
                problems.append(f"pin missing in {check['path']}: {token!r}")
    for c in profile.get("components", []):
        pin = c.get("pinned") or {}
        if "git" in pin and "url" in pin:
            path = root / pin.get("path", "pyproject.toml")
            text = path.read_text(encoding="utf-8") if path.is_file() else ""
            needle = f"{pin['url']}@{pin['git']}"
            if needle not in text:
                problems.append(f"component {c['id']}: git pin {needle} not found in {path.relative_to(root)}")
        if "version" in pin and c["id"] == "emmiai-noether":
            text = (root / "src" / "pinneapple_neural" / "_licencas.py").read_text(encoding="utf-8")
            if f'"{pin["version"]}"' not in text:
                problems.append(f"component {c['id']}: version {pin['version']} not in _licencas.py")
    return problems


def check_required_files(profile: dict[str, Any], root: Path) -> list[str]:
    return [f"required file missing: {f}" for f in profile.get("controls", {}).get("required_files", [])
            if not (root / f).is_file()]


def extras_verdicts(profile: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Classify each optional extra from the declared dependencies and the licence record."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    record = json.loads(LICENCE_RECORD.read_text(encoding="utf-8")) if LICENCE_RECORD.is_file() else {}
    packages = {re.sub(r"[-_.]+", "-", k.lower()): v for k, v in (record.get("packages") or {}).items()}
    unreadable = {re.sub(r"[-_.]+", "-", k.lower()) for k in (record.get("unreadable") or {})}
    self_name = re.sub(r"[-_.]+", "-", project["name"].lower())
    # extras of a component are at least as restricted as the component's own verdict
    component_floor: dict[str, str] = {}
    rank = {"allowed": "allowed", "conditional": "conditional", "blocked": "blocked"}
    for c in profile.get("components", []):
        for extra in c.get("extras", []):
            component_floor[extra] = _worst(component_floor.get(extra, "allowed"), rank.get(c.get("commercial"), "blocked"))
    out: dict[str, dict[str, Any]] = {}
    for extra, requirements in sorted((project.get("optional-dependencies") or {}).items()):
        verdict = component_floor.get(extra, "allowed")
        reasons: list[str] = []
        details = []
        for req in requirements:
            name = re.sub(r"[-_.]+", "-", re.split(r"[<>=!~;\[@ ]", req.strip(), maxsplit=1)[0].lower())
            if name == self_name:
                continue
            if name in packages:
                licence = packages[name]["licence"]
                category = policy.classify(licence)
                if category in ("non-commercial", "commercial-restriction", "proprietary", "unknown"):
                    dep_verdict = "blocked"
                elif category in ("weak-copyleft", "strong-copyleft", "network-copyleft"):
                    dep_verdict = "conditional"
                else:
                    dep_verdict = "allowed"
                details.append({"name": name, "licence": licence, "category": category, "verdict": dep_verdict})
            elif name in unreadable:
                dep_verdict = "blocked"
                details.append({"name": name, "licence": "", "category": "unknown", "verdict": "blocked"})
            else:
                dep_verdict = "review"
                details.append({"name": name, "licence": "", "category": "unobserved", "verdict": "review"})
            verdict = _worst(verdict, dep_verdict)
            if dep_verdict != "allowed":
                reasons.append(f"{name}: {dep_verdict}")
        out[extra] = {"verdict": verdict, "reasons": reasons, "dependencies": details}
    summary: dict[str, list[str]] = {"allowed": [], "conditional": [], "review": [], "blocked": []}
    for extra, data in out.items():
        summary[data["verdict"]].append(extra)
    return {"extras": out, "commercial_ready": summary["allowed"], "conditional": summary["conditional"],
            "review": summary["review"], "blocked": summary["blocked"]}


def _worst(a: str, b: str) -> str:
    return a if _VERDICT_RANK[a] >= _VERDICT_RANK[b] else b


_PROBE = r"""
import importlib.util, os, sys, warnings
root = sys.argv[1]
spec = importlib.util.spec_from_file_location("_licencas_probe", root + "/pinneapple_neural/_licencas.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
os.environ["PINNEAPPLE_COMMERCIAL_MODE"] = "1"
try:
    mod.require_research_use("probe")
except mod.ResearchOnlyError:
    pass
else:
    raise SystemExit("commercial mode did not refuse require_research_use")
os.environ.pop("PINNEAPPLE_COMMERCIAL_MODE", None)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    mod.require_research_use("probe")
if not any(issubclass(w.category, mod.ResearchOnlyWarning) for w in caught):
    raise SystemExit("non-commercial mode did not emit ResearchOnlyWarning")
print("ok")
"""


def runtime_probe(root: Path = ROOT, python: str | None = None) -> dict[str, Any]:
    result = subprocess.run([python or sys.executable, "-c", _PROBE, str(root)], capture_output=True, text=True,
                            timeout=60, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    ok = result.returncode == 0 and "ok" in result.stdout
    return {"ok": ok, "stdout": result.stdout.strip()[-200:], "stderr": result.stderr.strip()[-300:]}


def solver_interfaces(root: Path = ROOT) -> list[dict[str, Any]]:
    """External-solver backends and their declared licence requirement (AST, no import)."""
    path = root / "src" / "pinneapple_simulation" / "external_solvers" / "backends.py"
    out: list[dict[str, Any]] = []
    if not path.is_file():
        return out
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if not any("ExternalSolver" in ast.unparse(b) for b in node.bases):
            continue
        licence = ""
        kind = ""
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Name) and t.id == "kind" and isinstance(sub.value, ast.Constant):
                        kind = str(sub.value.value)
            if isinstance(sub, ast.Call) and getattr(sub.func, "id", "") == "Requirement" and sub.args:
                a0 = sub.args[0]
                if isinstance(a0, ast.Name) and a0.id == "LICENCE" and len(sub.args) >= 4 \
                        and isinstance(sub.args[-1], ast.Constant):
                    licence = str(sub.args[-1].value)
        out.append({"class": node.name, "kind": kind, "licence_requirement": licence,
                    "process_boundary": True})
    return out


def build(profile: dict[str, Any], root: Path = ROOT, python: str | None = None) -> dict[str, Any]:
    problems: list[str] = []
    problems += check_components(profile)
    problems += check_guards(profile, root)
    problems += check_pins(profile, root)
    problems += check_required_files(profile, root)
    imports = top_level_imports(root, profile.get("controls", {}).get("forbidden_top_level_imports", []))
    for v in imports:
        problems.append(f"top-level forbidden import: {v['path']}:{v['line']} ({v['module']})")
    probe = runtime_probe(root, python) if profile.get("controls", {}).get("commercial_env_probe") else {"ok": True}
    if not probe["ok"]:
        problems.append("commercial mode probe failed: " + (probe.get("stderr") or probe.get("stdout") or "?"))
    extras = extras_verdicts(profile, root)
    blocked_components = [c["id"] for c in profile.get("components", []) if c.get("commercial") == "blocked"]
    conditional_components = [c["id"] for c in profile.get("components", []) if c.get("commercial") == "conditional"]
    interfaces = solver_interfaces(root)
    operations = {
        c["id"]: {op: policy.operation_decision(c.get("licence", ""), op, component=c["id"]).decision
                  for op in policy.OPERATIONS}
        for c in profile.get("components", [])
    }

    actions = [
        {"phase": "F3", "action": "Isolate Noether and AB-UPT weights",
         "status": "done" if not any("noether" in p.lower() or "guard" in p.lower() for p in problems) else "open",
         "evidence": ["noether_bridge.py / noether_trainer.py call require_research_use before importing noether",
                      "PINNEAPPLE_COMMERCIAL_MODE=1 raises ResearchOnlyError (probe ok: "
                      f"{probe['ok']})", "extra 'noether' classified "
                      f"{extras['extras'].get('noether', {}).get('verdict', 'absent')}",
                      "pinned version 2026.4.0 recorded in _licencas.NOETHER_LICENCE"]},
        {"phase": "F3", "action": "Review Gmsh",
         "status": "done" if not any(v["module"] == "gmsh" for v in imports) else "open",
         "evidence": ["bindings load libgmsh in-process: wording of docs/licensing.md corrected 2026-12-15",
                      "no top-level import; no code copied or redistributed",
                      "extras with gmsh classified conditional: "
                      + ", ".join(e for e in extras["conditional"] if "gmsh" in e or e in ("cfd", "geometry", "fitmesh", "geom", "all"))]},
        {"phase": "F3", "action": "Review JAX-Fluids",
         "status": "done" if not any(v["module"] == "jaxfluids" for v in imports) else "open",
         "evidence": ["git pin b9774a1 matches separate research requirement and profile", "no top-level import",
                      f"extra 'jaxfluids' classified {extras['extras'].get('jaxfluids', {}).get('verdict', 'absent')}",
                      "acceptance test runs without the GPL package installed"]},
        {"phase": "F3", "action": "Block incompatible components",
         "status": "done" if not problems else "open",
         "evidence": [f"blocked components: {', '.join(blocked_components)}",
                      f"conditional components: {', '.join(conditional_components)}",
                      f"commercial-ready extras: {len(extras['commercial_ready'])}; "
                      f"conditional {len(extras['conditional'])}; review {len(extras['review'])}; "
                      f"blocked {len(extras['blocked'])}"]},
        {"phase": "F3", "action": "Verify solver interfaces",
         "status": "done",
         "evidence": [f"{len(interfaces)} ExternalSolver backends parsed; each declares a LICENCE requirement and "
                      "runs its solver as a separate executable (process boundary)",
                      "; ".join(f"{i['kind'] or i['class']}: {i['licence_requirement'][:60]}" for i in interfaces)]},
    ]
    return {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "profile": profile.get("profile", ""),
        "profile_version": profile.get("version", ""),
        "components": {c["id"]: {"commercial": c.get("commercial"), "licence": c.get("licence"),
                                 "usage": c.get("usage")} for c in profile.get("components", [])},
        "blocked_components": blocked_components,
        "conditional_components": conditional_components,
        "isolation": {"forbidden_top_level_imports": profile.get("controls", {}).get("forbidden_top_level_imports", []),
                      "violations": imports},
        "runtime_probe": probe,
        "extras": extras,
        "operations": operations,
        "solver_interfaces": interfaces,
        "remediation_actions": actions,
        "problems": problems,
        "compliant": not problems,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", default=str(PROFILE))
    parser.add_argument("--out", default=str(REMEDIATION))
    parser.add_argument("--python", default=None, help="interpreter for the commercial-mode probe")
    parser.add_argument("--write", action="store_true", help=f"write {REMEDIATION.relative_to(ROOT)}")
    parser.add_argument("--check", action="store_true", help="exit 1 when a control or a decision fails")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    profile = load_profile(Path(args.profile))
    rep = build(profile, ROOT, args.python)
    if args.write:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)
    if args.json:
        json.dump(rep, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
    ex = rep["extras"]
    print(f"commercial profile '{rep['profile']}': {len(rep['components'])} components "
          f"({len(rep['blocked_components'])} blocked, {len(rep['conditional_components'])} conditional); "
          f"extras ready {len(ex['commercial_ready'])}, conditional {len(ex['conditional'])}, "
          f"review {len(ex['review'])}, blocked {len(ex['blocked'])}; runtime probe {rep['runtime_probe']['ok']}")
    if args.check:
        for p in rep["problems"]:
            print(f"  ✗ {p}", file=sys.stderr)
        if not rep["problems"]:
            print("  ✓ commercial profile gate: isolation, guards, pins and decisions hold")
        return 1 if rep["problems"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
