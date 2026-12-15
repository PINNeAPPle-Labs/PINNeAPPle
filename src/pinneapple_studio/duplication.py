"""Does an app compute anything the library already computes?

The program asks that the Studio "consume library APIs and duplicate no computation". That is not a property of a
screenshot, so this module measures it on the code, app by app, in the three ways duplication actually happens:

**It computes alone.** The app defines functions that touch ``numpy``/``scipy``/``torch`` and imports nothing from
this repository — a second implementation of something the library already has, with no name in common to notice.
This is the failure that matters, and it is the one a reviewer cannot see from a diff.

**It copies a function.** A function in an app whose body is structurally identical to a function in a library
package: names normalised, docstrings dropped, so a renamed copy is still a copy. Trivial bodies are excluded —
two three-line accessors look alike without being a duplication — and the threshold is stated rather than tuned
per app.

**It reads the library without importing it.** Not a duplication, and counted separately: a build script that
assembles files from a package's directory has no import to show.

The measurement is a verdict per app — ``delegates``, ``computes alone``, ``duplicates``, or ``no code`` — with the
functions that produced it, so the claim is checkable and the gate is a list of names rather than a colour.

    python -m pinneapple_studio.duplication          # the table, exit 1 when an app computes alone or copies
"""
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pinneapple_core._repo_paths import source_root

from .inventory import repo_root

__all__ = ["Duplicate", "AppAudit", "audit_apps", "summary", "problems", "markdown", "MIN_BODY_NODES"]

#: Modules that mean "this function computes something". A function that calls none of them is not the duplication
#: this module is looking for, however long it is.
NUMERIC_MODULES = frozenset({"numpy", "scipy", "torch", "jax", "math", "cmath"})

#: A body shorter than this many AST nodes is an accessor, not an implementation. Compared structurally, two
#: three-line accessors match constantly and mean nothing.
MIN_BODY_NODES = 25

STATUSES = ("delegates", "computes alone", "duplicates", "no code")


@dataclass(frozen=True)
class Duplicate:
    """One app function that is structurally the same as a library one."""

    app: str
    app_file: str
    app_symbol: str
    library_module: str
    library_symbol: str
    nodes: int

    def to_dict(self) -> dict[str, Any]:
        return {"app": self.app, "app_file": self.app_file, "app_symbol": self.app_symbol,
                "library_module": self.library_module, "library_symbol": self.library_symbol, "nodes": self.nodes}

    def describe(self) -> str:
        return (f"{self.app}/{self.app_file}::{self.app_symbol} is the same code as "
                f"{self.library_module}::{self.library_symbol} ({self.nodes} nodes)")


@dataclass
class AppAudit:
    """One app, measured: what it imports from this repository, what it computes itself, what it copied."""

    app: str
    files: int = 0
    library_modules: tuple[str, ...] = ()
    numeric_functions: tuple[str, ...] = ()
    duplicates: tuple[Duplicate, ...] = ()
    status: str = "no code"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"app": self.app, "files": self.files, "library_modules": list(self.library_modules),
                "numeric_functions": list(self.numeric_functions),
                "duplicates": [d.to_dict() for d in self.duplicates], "status": self.status, "reason": self.reason}


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[1:]
    return body


class _Normalise(ast.NodeTransformer):
    """Erase the names a copy is allowed to change: identifiers, attribute names and argument names."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id="_", ctx=node.ctx), node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = "_"
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        node.attr = "_"
        return node


def fingerprint(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, int]:
    """``(hash, node count)`` of a function's body with the names normalised and the docstring dropped."""
    node = ast.FunctionDef(name="_", args=fn.args, body=_strip_docstring(list(fn.body)), decorator_list=[],
                           returns=None, type_comment=None)
    normalised = _Normalise().visit(ast.fix_missing_locations(node))
    dump = ast.dump(normalised, annotate_fields=True, include_attributes=False)
    return hashlib.sha1(dump.encode()).hexdigest(), len(list(ast.walk(normalised)))


def _first_party() -> set[str]:
    """Every top-level package of this repository, which is what "uses the library" can mean."""
    root = repo_root()
    return {p.name for p in (*root.iterdir(), *source_root(root).iterdir())
            if p.is_dir() and not p.name.startswith((".", "_")) and (p / "__init__.py").exists()}


def _imported(tree: ast.Module) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            modules.add(node.module.split(".")[0])
    return modules


def _numeric_names(tree: ast.Module) -> set[str]:
    """The local names that refer to a numeric module: ``import numpy as np`` makes ``np`` one of them.

    Without this the check only saw code written as ``numpy.zeros(...)`` in full, and an app using ``np`` — which is
    every app — looked like it did no numerics at all.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in NUMERIC_MODULES:
                    names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            if node.module.split(".")[0] in NUMERIC_MODULES:
                names.update(alias.asname or alias.name for alias in node.names)
    return names | set(NUMERIC_MODULES)


def _uses_numeric(tree: ast.AST, numeric_names: set[str] | None = None) -> bool:
    numeric_names = NUMERIC_MODULES if numeric_names is None else numeric_names
    return any(isinstance(node, ast.Name) and node.id in numeric_names for node in ast.walk(tree))


def library_fingerprints(*, min_nodes: int = MIN_BODY_NODES) -> dict[str, tuple[str, str]]:
    """``{fingerprint: (module, symbol)}`` for every function in a ``pinneapple*`` package above the size floor."""
    root = repo_root()
    table: dict[str, tuple[str, str]] = {}
    for path in sorted(source_root(root).glob("pinneapple*/**/*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                digest, size = fingerprint(node)
                if size >= min_nodes:
                    table.setdefault(digest, (str(path.relative_to(root)), node.name))
    return table


def audit_apps(root: str | Path | None = None, *, library: dict[str, tuple[str, str]] | None = None,
               min_nodes: int = MIN_BODY_NODES) -> list[AppAudit]:
    """One :class:`AppAudit` per app directory, sorted by name."""
    root = Path(root) if root is not None else repo_root() / "apps"
    if not root.exists():
        return []
    library = library_fingerprints(min_nodes=min_nodes) if library is None else library
    first_party = _first_party()
    audits: list[AppAudit] = []
    for app in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        files = sorted(app.rglob("*.py"))
        modules: set[str] = set()
        numeric: list[str] = []
        duplicates: list[Duplicate] = []
        for path in files:
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
            except (OSError, SyntaxError):
                continue
            modules |= _imported(tree) & first_party
            numeric_names = _numeric_names(tree)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if _uses_numeric(node, numeric_names):
                    numeric.append(node.name)
                digest, size = fingerprint(node)
                if size >= min_nodes and digest in library:
                    module, symbol = library[digest]
                    duplicates.append(Duplicate(app.name, str(path.relative_to(app)), node.name, module, symbol, size))
        audit = AppAudit(app=app.name, files=len(files), library_modules=tuple(sorted(modules)),
                         numeric_functions=tuple(sorted(set(numeric))), duplicates=tuple(duplicates))
        if not files:
            audit.status = "no code"
            audit.reason = "no Python of its own (a static site, a deployment folder)"
        elif duplicates:
            audit.status = "duplicates"
            audit.reason = f"{len(duplicates)} function(s) copy a library implementation"
        elif numeric and not modules:
            audit.status = "computes alone"
            audit.reason = (f"{len(numeric)} numeric function(s) and no import from this repository: the "
                            "computation is a second implementation")
        elif modules:
            audit.status = "delegates"
            audit.reason = f"imports {', '.join(sorted(modules))}"
        else:
            audit.status = "no code"
            audit.reason = "Python, but neither numerics nor an import from this repository"
        audits.append(audit)
    return audits


def summary(audits: list[AppAudit] | None = None) -> dict[str, Any]:
    """Counts by status, and the apps that need a decision."""
    audits = audit_apps() if audits is None else audits
    by_status: dict[str, int] = {}
    for audit in audits:
        by_status[audit.status] = by_status.get(audit.status, 0) + 1
    return {"apps": len(audits), "by_status": dict(sorted(by_status.items())),
            "duplicates": sum(len(a.duplicates) for a in audits),
            "computes_alone": sorted(a.app for a in audits if a.status == "computes alone"),
            "copying": sorted(a.app for a in audits if a.status == "duplicates"),
            "with_numerics": sum(1 for a in audits if a.numeric_functions)}


def problems(audits: list[AppAudit] | None = None) -> list[str]:
    """The gate: an app that computes alone or copies a library function is a finding, not a style note."""
    audits = audit_apps() if audits is None else audits
    out = [f"{a.app}: {a.reason}" for a in audits if a.status == "computes alone"]
    out += [d.describe() for a in audits for d in a.duplicates]
    return out


def markdown(audits: list[AppAudit] | None = None) -> str:
    """The table, for ``docs/studio/DUPLICATION.md``."""
    audits = audit_apps() if audits is None else audits
    counted = summary(audits)
    lines = ["# Do the apps duplicate the library?", "",
             f"{counted['apps']} apps measured: {counted['by_status']}.", "",
             f"- computing without the library: {counted['computes_alone'] or 'none'}",
             f"- copying a library function: {counted['copying'] or 'none'}",
             f"- apps that do numerics of their own: {counted['with_numerics']}", "",
             "| app | status | files | repository imports | numeric functions |", "|---|---|---|---|---|"]
    for audit in audits:
        lines.append(f"| {audit.app} | {audit.status} | {audit.files} | {', '.join(audit.library_modules) or '—'} "
                     f"| {len(audit.numeric_functions)} |")
    return "\n".join(lines) + "\n"
