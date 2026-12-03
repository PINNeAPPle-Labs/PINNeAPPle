"""A design study from its spec (#1036, step 1): the ``pinneapple-design-study/v1`` document as a flow step.

The node is the Studio's door into :mod:`pinneapple_autolab.study_spec`: the whole study -- design variables,
objectives, limits, budget and the tool that produces the numbers -- is one JSON document in a parameter, and the
node reports what the autonomous lab did with it (runs used, the best design, whether it met every limit).

A tool id is ``"<module>:<symbol>"``, the form the Studio's catalog uses, so the same document that runs here runs in
the app. Passing ``tools`` explicitly overrides the resolution, which is what a script or a test wants.
"""
from __future__ import annotations

from ..registry import Param, Port, node

EXAMPLE = {
    "format": "pinneapple-design-study/v1",
    "kind": "optimize",
    "title": "narrow the plate",
    "variables": [{"name": "width", "lower": 0.015, "upper": 0.090, "unit": "m"}],
    "evaluator": {"tool": "pinneapple_design.design_optimizer.cantilever:tapered_cantilever",
                  "inputs": {"width": "h_root"}, "outputs": {"mass_kg": "kg", "stress_max_Pa": "Pa"},
                  "conditions": {"h_tip": 0.04, "thickness": 0.02, "n_through": 4}},
    "objectives": [{"name": "mass_kg", "sense": "min", "unit": "kg"}],
    "constraints": [{"name": "stress_max_Pa", "upper": 150e6, "unit": "Pa"}],
    "baseline": {"width": 0.12},
    "budget": {"max_runs": 12, "reserve_verify": 3},
}


@node("design.study", "Design study from a spec (pinneapple-design-study/v1)",
      category="Design",
      outputs=[Port("metrics", "metrics"), Port("report", "report")],
      params=[Param("spec", "dict", EXAMPLE, help="the study document, format pinneapple-design-study/v1"),
              Param("tools", "dict", {}, help="tool id -> callable; empty resolves each id from its module"),
              Param("n_doe", "int", 0, minimum=0, help="space-filling runs before the adaptive steps (0: the lab plans)"),
              Param("out_dir", "str", "runs/design_study", help="where study.json and the ledger are written")],
      calls="pinneapple_autolab.study_spec (StudySpec.from_dict, run_study, tool_from_catalog)")
def design_study(ctx, inputs, params):
    """Validate the document, run the study on its tool, and report the budget used and the design chosen.

    A spec the runner refuses fails the node with the reasons rather than returning a summary with no numbers: the
    refusal list is the useful output there, and it names the field.
    """
    from pinneapple_autolab.study_spec import StudySpec, run_study, tool_from_catalog

    spec = StudySpec.from_dict(params["spec"])
    tools = dict(params.get("tools") or {})
    if spec.evaluator.tool not in tools:
        tools[spec.evaluator.tool] = tool_from_catalog(spec.evaluator.tool)

    n_doe = int(params.get("n_doe") or 0) or None
    summary = run_study(spec, params.get("out_dir") or "runs/design_study", tools=tools, n_doe=n_doe)

    budget = summary.get("budget") or {}
    best = summary.get("best") or {}
    metrics = {
        "runs_used": budget.get("used_runs"),
        "runs_allowed": budget.get("max_runs"),
        "failed_runs": budget.get("failed_runs"),
        "conclusion": summary.get("conclusion"),
    }
    for key in ("params", "outputs"):
        for name, value in (best.get(key) or {}).items():
            metrics[f"best.{name}"] = value
    return {"metrics": metrics, "report": summary}
