"""``pp.report``: one report from one source, in the formats this build can actually write.

Three writers already existed and none was reachable by the name a user types. ``paperkit`` builds an
A4 technical PDF (the program's own status report uses it); ``pinneapple_autolab.study.report`` writes
a study report from its sections; ``pinneapple_veriphysics.dossier`` writes the evidence dossier as
HTML. This module is the door onto all three, and it says which formats exist here rather than which
the project would like to support — DOCX has no writer in this checkout, and a table that claimed it
would be a promise the first user discovers is false.

    import pinneapple as pp

    pp.report.formats()["pdf"]           # {'available': True, 'writer': 'paperkit'}
    paper = pp.report.Paper(title="...", subtitle="...")
    paper.section("Results"); paper.p("..."); paper.build("out.pdf")

Which writer to use is a real choice and this module does not hide it: ``Paper`` is for a document you
compose, ``write_report`` is for a study whose sections already exist as data, and ``ValidationDossier``
is for evidence that has to carry its own verdicts. Picking one for the caller would mean guessing
what the report is for.
"""
from __future__ import annotations

import importlib
import importlib.util
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_autolab.study.report import write_report
    from pinneapple_tools.reporting.paperkit import Paper

__all__ = ["Paper", "write_report", "formats", "writers"]

_EXPORTS = {
    "Paper": ("pinneapple_tools.reporting.paperkit", "Paper"),
    "write_report": ("pinneapple_autolab.study.report", "write_report"),
}

#: format -> (the package that writes it, the entry point). ``""`` means no writer in this checkout.
_FORMATS: dict[str, tuple[str, str]] = {
    "pdf": ("reportlab", "pinneapple_tools.reporting.paperkit:Paper"),
    "html": ("", "pinneapple_veriphysics.dossier:ValidationDossier"),
    "markdown": ("", "pinneapple_autolab.study.report:write_report"),
    "json": ("", "pinneapple_core.jsonable:to_jsonable"),
    "docx": ("python-docx", ""),  # named by the program; no writer exists here
}


def formats() -> dict[str, dict[str, Any]]:
    """Which of the named formats this installation can write, and with what."""
    found: dict[str, dict[str, Any]] = {}
    for name, (package, entry) in _FORMATS.items():
        if not entry:
            found[name] = {"available": False, "writer": "", "package": package,
                           "reason": "no writer in this checkout"}
            continue
        if package and importlib.util.find_spec(package) is None:
            found[name] = {"available": False, "writer": entry, "package": package,
                           "reason": f"{package} is not installed"}
            continue
        found[name] = {"available": True, "writer": entry, "package": package or "built in"}
    return found


def writers() -> dict[str, str]:
    """The entry point behind each format that can be written here."""
    return {name: info["writer"] for name, info in formats().items() if info["available"]}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.report' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
