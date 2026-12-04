"""The templates: whole studies kept as ``pinneapple-design-study/v1`` documents, not as code.

A template is a JSON file in :data:`TEMPLATES_DIR` that a user copies, edits and runs. It is a complete study --
kind, base with its variables, evaluator with units, objectives, limits, budget and verifier -- so the Studio wizard
opens something already valid instead of an empty form, and a study that worked can be saved back as one.

Each document says how it is evaluated twice: the :class:`~.spec.Evaluator` section names the tool the way a report
would (``openfoam.external_flow``, ``vlm.wing_planform``), and ``metadata.evaluator_ref`` names the callable this
repository can bind to it right now (``package.module:function``). A template without a ref is one whose evaluator is
a real solver the machine has to provide; it still parses and describes the study, and :func:`template_evaluator`
refuses it with what is missing rather than inventing an answer.

    >>> from pinneapple_analysis.design_study import templates
    >>> study = templates.load_template("wing_vlm")
    >>> study.kind, study.evaluator.tool
    ('optimize', 'vlm.wing_planform')
    >>> sorted(templates.names())
    ['beam_fdm', 'heatsink', 'polar_surrogate', 'race_car_openfoam', 'slab_pinn', 'stl_ffd_morph', 'wing_vlm']
"""
from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .spec import SCHEMA, DesignStudy
from .study import StudyRun, run_study

__all__ = ["TEMPLATES_DIR", "names", "template_path", "load_template", "template_evaluator", "run_template",
           "catalogue"]

#: Where the documents live: shipped inside the package, so an installed library has them too.
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def names() -> list[str]:
    """The template names, sorted: a name is the file's stem."""
    return sorted(p.stem for p in TEMPLATES_DIR.glob("*.json"))


def template_path(name: str) -> Path:
    """The file of one template, refusing a name that is not there (with the ones that are)."""
    path = TEMPLATES_DIR / f"{name}.json"
    if path.name != f"{name}.json" or not path.is_file():
        raise ValueError(f"no template named {name!r}; available: {names()}")
    return path


def load_template(name: str) -> DesignStudy:
    """One template as a validated study. Strict: another schema version or an unknown field raises."""
    document = json.loads(template_path(name).read_text(encoding="utf-8"))
    schema = document.get("schema")
    if schema != SCHEMA:
        raise ValueError(f"template {name!r} is {schema!r}; this library reads {SCHEMA!r}")
    return DesignStudy.from_dict(document)


def template_evaluator(name: str) -> Callable[..., Any]:
    """The callable ``metadata.evaluator_ref`` names, imported lazily.

    A template whose evaluator is a solver case instead of a function carries no ref; asking for it raises with the
    ``metadata.requires`` the document declares, because an evaluator this library cannot bind is not one it can run.
    """
    study = load_template(name)
    ref = str(study.metadata.get("evaluator_ref") or "").strip()
    if not ref:
        needs = study.metadata.get("requires") or "an evaluator this library does not ship"
        raise ValueError(f"template {name!r} declares no evaluator_ref: it needs {needs}. Bind your own evaluator "
                         f"and pass it to run_study with the study from load_template({name!r})")
    module, _, attribute = ref.partition(":")
    if not module or not attribute:
        raise ValueError(f"template {name!r}: evaluator_ref {ref!r} is not 'module:function'")
    return getattr(importlib.import_module(module), attribute)


def run_template(name: str, **kwargs: Any) -> StudyRun:
    """Load a template, bind its evaluator and run it; every keyword goes to :func:`.study.run_study`."""
    return run_study(load_template(name), template_evaluator(name), **kwargs)


def catalogue() -> list[dict[str, Any]]:
    """What the wizard lists before it opens anything: one row per template, with whether it runs here."""
    rows = []
    for name in names():
        study = load_template(name)
        rows.append({
            "name": name,
            "title": study.title,
            "kind": study.kind,
            "tool": study.evaluator.tool,
            "fidelity": study.evaluator.fidelity,
            "variables": len(study.base.variables),
            "outputs": len(study.evaluator.outputs),
            "runnable": bool(study.metadata.get("evaluator_ref")),
            "requires": str(study.metadata.get("requires") or ""),
            "digest": study.digest(),
        })
    return rows
