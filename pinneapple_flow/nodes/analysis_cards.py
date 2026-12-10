"""Every analysis the library declares, as a node of the palette, built from its own card (#1696).

The flow package refers to library code by tool id (``pinneapple_flow/study_steps.py``) and the Studio gate asks
every module for a node or a stated reason. An *analysis* is a better thing to wrap than a bare function: it already
declares its inputs by name, unit and range, declares its outputs with units, and never raises at the caller -- it
returns a :class:`~pinneapple_core.analysis.contracts.Result` with a status and a sentence.

So the nodes here are **generated from the cards**, one per registered analysis, at import:

    >>> from pinneapple_flow.registry import REGISTRY
    >>> "analysis.pipe.friction_factor" in REGISTRY.types()
    True

Each generated node

* builds its form from the declared inputs -- the kind (number / integer / text / array), the range that is the
  model's domain of validity, the unit in the help, and ``card["example"]`` as the pre-filled value, so a node
  dropped in the palette already answers something;
* declares one output port per declared output, named as the analysis names it, so ``f`` of
  ``pipe.friction_factor`` wires to ``f`` of ``pipe.darcy_pressure_drop`` by name -- the flow document says which
  quantity travels, not which index of a tuple;
* also accepts **input ports of the same names**: a connected edge wins over the form value, which is what makes a
  chain of analyses a chain and not two forms a person copies between;
* turns ``insufficient_data`` and ``not_applicable`` into a step that did not run, with the analysis's own reason
  (``ctx.not_run``), and carries ``warning`` / ``bad`` with the severity in the report -- and, with ``stop_on``, stops
  the flow there, so a judgement is a decision a flow can take rather than a number in a table;
* reports the sentence the analysis wrote, in the language of the run, as the node's summary.

The section is *Classical solvers*: a closed-form correlation is the classical calculation an engineer reaches for
before any discretisation, and it is where a person looks for "compute the pressure drop", not in Validation.
"""
from __future__ import annotations

import inspect
from typing import Any

from pinneapple_core.analysis import Analysis, analyses, get_analysis
from pinneapple_core.analysis.contracts import Severity, Status
from pinneapple_core.workflows import StepFailed

from ..registry import Param, Port, node

#: node type prefix: ``analysis.pipe.friction_factor`` for the analysis ``pipe.friction_factor``
PREFIX = "analysis."

#: the palette section the generated nodes go to: a closed-form correlation is the classical calculation an engineer
#: reaches for before any discretisation, so it belongs where the solvers are
SECTION = "solvers"

#: a declared input's ``kind`` -> the form parameter kind
_PARAM_KIND = {"number": "float", "integer": "int", "text": "str", "array": "list", "any": "str"}

#: a declared input's ``kind`` -> the port type it travels on
_PORT_TYPE = {"number": "quantity", "integer": "quantity", "array": "dataset"}

#: the statuses that mean the analysis could not answer, which is a step that did not run -- not a failure
_NO_ANSWER = (Status.INSUFFICIENT_DATA, Status.NOT_APPLICABLE)


def _input_help(spec: dict[str, Any], name: str) -> str:
    """The declared input as one line of help: what it is, its unit, and the range the model holds in."""
    head = [str(spec.get("label") or name)]
    if spec.get("unit"):
        head.append(f"[{spec['unit']}]")
    bounds = [f"{sign} {spec[key]:g}" for key, sign in (("gt", ">"), ("min", ">="), ("lt", "<"), ("max", "<="))
              if spec.get(key) is not None]
    if bounds:
        head.append("(" + ", ".join(bounds) + ")")
    if not spec.get("required", True):
        head.append("(optional)")
    return " ".join(head) + (f" - {spec['doc']}" if spec.get("doc") else "")


def _output_help(spec: dict[str, Any], name: str) -> str:
    unit = spec.get("unit") or ""
    text = str(spec.get("label") or name) + (f" [{unit}]" if unit not in ("", "-") else "")
    return text + (f" -- {spec['doc']}" if spec.get("doc") else "")


def _setting_params(analysis: Analysis) -> list[Param]:
    """The function's own optional parameters that are not declared inputs (``tol``, ``max_iter``), as advanced
    form fields typed by their default, so a node can loosen a tolerance without losing the analysis."""
    sig = inspect.signature(analysis.function)
    out: list[Param] = []
    for name in analysis.settings():
        default = sig.parameters[name].default
        if isinstance(default, bool):
            kind = "bool"
        elif isinstance(default, int):
            kind = "int"
        elif isinstance(default, float):
            kind = "float"
        elif isinstance(default, str):
            kind = "str"
        else:
            continue
        out.append(Param(name, kind, default, advanced=True,
                         help=f"the analysis's own setting, not one of its declared inputs (default {default!r})"))
    return out


def _call(ctx, inputs: dict[str, Any], params: dict[str, Any], analysis: Analysis) -> dict[str, Any]:
    """Run one analysis with the wired inputs first and the form second, and map its status onto a step outcome."""
    card = analysis.card()
    values: dict[str, Any] = {}
    origin: dict[str, str] = {}
    for name in analysis.inputs:
        wired = inputs.get(name)
        if wired is not None:
            values[name] = wired
            origin[name] = "wired from an upstream node"
        elif params.get(name) is not None:
            values[name] = params[name]
            origin[name] = "the form"
    for name in analysis.settings():
        if params.get(name) is not None:
            values[name] = params[name]

    # the registry owns the wording of every input problem: it answers with a status, never with an exception
    result = analysis.run(**values)
    status, severity = result.status, result.severity
    reason = "; ".join(result.problems) or result.sentence or status.value
    ctx.metric("status", status.value, "what the analysis could answer, as the registry reports it")
    ctx.metric("severity", severity.value, "how much the finding matters to the person who reads it")

    if status in _NO_ANSWER:
        ctx.summary(f"{analysis.id}: {status.value} -- {reason}")
        ctx.not_run(f"{analysis.id}: {status.value} -- {reason}")
    if status is Status.ERROR:
        raise StepFailed(f"{analysis.id}: {reason}")

    rows = []
    for name, value in result.inputs.items():
        spec = card["inputs"].get(name) or {}
        rows.append([name, value, spec.get("unit", ""), origin.get(name, "the analysis's own default")])
    ctx.table(f"{analysis.id}: the inputs it used", ["input", "value", "unit", "where it came from"], rows)

    for name, value in result.metrics.items():
        spec = card["outputs"].get(name) or card["inputs"].get(name) or {}
        ctx.metric(name, value, _output_help(spec, name))

    if status in (Status.WARNING, Status.BAD):
        shown = "" if severity is Severity.NONE else f" (severity {severity.value})"
        ctx.warn(f"{analysis.id} judges the case {status.value}{shown}: {result.sentence}")
        stop_on = params.get("stop_on", "never")
        if stop_on == "warning" or (stop_on == "bad" and status is Status.BAD):
            if "stop_on" in ctx.explicit:
                ctx.user_choice("analysis.stop_on", f"the flow stops on a {status.value} judgement", stop_on)
            raise StepFailed(f"stopped on the analysis's judgement: {analysis.id} {status.value}"
                             f"{shown} -- {result.sentence}")

    outputs = {name: result.metrics[name] for name in card["outputs"] if name in result.metrics}
    payload = {"analysis": analysis.id, "status": status.value, "severity": severity.value,
               "sentence": result.sentence, "outputs": dict(outputs), "inputs": result.inputs,
               "maturity": result.maturity.value, "limitations": list(result.limitations),
               "references": [r.to_dict() for r in result.references]}
    ctx.summary(result.sentence or f"{analysis.id}: {status.value}")
    if "metrics" not in card["outputs"]:
        outputs["metrics"] = payload          # a copy above: the payload must not point back at this dict
    return outputs


def register(analysis: Analysis) -> str:
    """Register one analysis as a node type; returns the type."""
    card = analysis.card()
    inputs = card["inputs"]
    params: list[Param] = []
    in_ports: list[Port] = []
    for name, spec in inputs.items():
        params.append(Param(name, _PARAM_KIND.get(spec.get("kind", "number"), "float"),
                            card["example"].get(name), help=_input_help(spec, name)))
        in_ports.append(Port(name, _PORT_TYPE.get(spec.get("kind", "number"), "quantity"), required=False,
                             help=f"{_input_help(spec, name)} -- an edge here wins over the form value"))
    out_ports = [Port(name, "quantity", help=_output_help(spec, name))
                 for name, spec in card["outputs"].items()]
    if "metrics" not in card["outputs"]:
        out_ports.append(Port("metrics", "metrics",
                              help="the whole result: status, severity, the sentence, every output, the references"))
    params += _setting_params(analysis)
    if "stop_on" not in {p.name for p in params}:
        params.append(Param("stop_on", "enum", "never", choices=["never", "warning", "bad"],
                            help="stop the flow when the analysis judges the case (a warning, or a bad result) "
                                 "instead of carrying the judgement to the next node"))

    calls = (f"pinneapple_core.analysis: run_analysis({analysis.id}) "
             f"({analysis.function.__module__}.{analysis.function.__name__}, declared as an analysis there)")

    def run(ctx, node_inputs, node_params):
        return _call(ctx, node_inputs, node_params, analysis)

    run.__name__ = "run_" + analysis.id.replace(".", "_")
    run.__doc__ = (f"{analysis.label_of()}. {card['description']}\n\n"
                   f"Generated from the analysis card: the form is the declared inputs, the output ports are the "
                   f"declared outputs, and the step's outcome is the analysis's status.")
    type_ = PREFIX + analysis.id
    from ..palette import place
    from ..registry import REGISTRY
    if type_ in REGISTRY:
        return type_                     # a curated node of that name wins over the generated one
    node(type_, analysis.label_of(), category="Solvers", inputs=in_ports, outputs=out_ports, params=params,
         description=card["description"], calls=calls)(run)
    place(type_, SECTION)
    return type_


def registered() -> list[str]:
    """The node types this module registered, in analysis-id order."""
    return [PREFIX + a for a in analyses()]


for _id in analyses():
    register(get_analysis(_id))
