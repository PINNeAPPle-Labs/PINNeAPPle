"""A whole Physics AI study as one node: a ``pinneapple-design-study/v1`` document in, the study's answer out (#1036).

The three ways in are the three the wizard offers: a document (``study``), a template name (``template``) or a
sentence (``sentence``). A template brings its own evaluator, so a template or a sentence runs here; a document
written by hand needs an evaluator this node cannot invent, and says so instead of running something else.
"""
from __future__ import annotations

from pathlib import Path

from ..registry import Param, Port, node


@node("design.study", "Design study (a pinneapple-design-study/v1 document: optimize, surrogate or PINN)",
      category="Design", outputs=[Port("metrics", "metrics")],
      params=[Param("study", "dict", {}, help="the study document (schema pinneapple-design-study/v1); {} reads "
                                              "template/sentence instead"),
              Param("template", "str", "", help="a shipped template: " + ", ".join(
                  ["wing_vlm", "heatsink", "polar_surrogate", "beam_fdm", "slab_pinn", "race_car_openfoam",
                   "stl_ffd_morph"]) + " ('' none)"),
              Param("sentence", "str", "", help="plain language; read into a document by "
                                                "pinneapple_analysis.design_study.text ('' none)"),
              Param("out_dir", "str", "", help="where the run writes its files ('' a temporary folder)")],
      calls="pinneapple_analysis.design_study.study.run_study (templates.load_template, templates.template_evaluator, "
            "text.study_from_text)")
def design_study(ctx, inputs, params):
    """Resolve the document, bind its evaluator and run it; the metrics are the study's answer."""
    from pinneapple_analysis.design_study import templates
    from pinneapple_analysis.design_study.spec import DesignStudy
    from pinneapple_analysis.design_study.study import run_study
    from pinneapple_analysis.design_study.text import study_from_text

    document = dict(params.get("study") or {})
    name = str(params.get("template") or "").strip()
    sentence = str(params.get("sentence") or "").strip()
    given = [bool(document), bool(name), bool(sentence)]
    if sum(given) != 1:
        raise ValueError("give exactly one of study, template or sentence: a study is one document, and two "
                         "candidates would silently win by order")

    if document:
        spec = DesignStudy.from_dict(document)
        raise ValueError(f"a study document given as data needs an evaluator this node cannot bind: {spec.kind} "
                         f"{spec.title!r} names the tool {spec.evaluator.tool!r}. Use template= or sentence= for a "
                         "study whose evaluator ships with the library, or run it with run_study and your own "
                         "evaluator")
    if sentence:
        draft = study_from_text(sentence)
        spec, evaluator = draft.study, templates.template_evaluator(draft.template)
        for reading in draft.readings:
            field = "".join(c if c.isalnum() or c in "._" else "." for c in reading.used_as).strip(".")
            ctx.metric(f"read.{field}", reading.value, f"{reading.unit} from {reading.quote!r}")
        if draft.notes:
            ctx.summary(sentence + " | " + "; ".join(draft.notes))
    else:
        spec, evaluator = templates.load_template(name), templates.template_evaluator(name)

    workdir = str(params.get("out_dir") or "") or None
    out_dir = None if workdir is None else str(Path(workdir))
    run = run_study(spec, evaluator, workdir=out_dir)
    ctx.metric("verdict", run.status, run.trust["decision"])
    ctx.metric("trust.decision", run.trust["decision"], str(run.trust.get("reason", "")))
    ctx.metric("pareto.size", len(run.pareto), "designs on the answer")
    ctx.metric("pareto.verified", sum(1 for d in run.pareto if d["verified"]), "of which measured, not predicted")
    if run.pareto:
        best = run.pareto[0]
        for name_, value in best["objectives"].items():
            ctx.metric(f"best.{name_}", value, "verified" if best["verified"] else "predicted by the surrogate")
        for name_, value in best["params"].items():
            ctx.metric(f"design.{name_}", value, "at the best design")
    ctx.table("pareto", ["design", "objectives", "verified"],
              [[", ".join(f"{k} = {v:.6g}" for k, v in d["params"].items()),
                ", ".join(f"{k} = {v:.6g}" for k, v in d["objectives"].items()),
                "measured" if d["verified"] else "predicted"] for d in run.pareto])
    if run.rejected:
        ctx.table("rejected", ["design", "reason"],
                  [[", ".join(f"{k} = {v:.6g}" for k, v in r.get("params", {}).items()), r.get("reason", "")]
                   for r in run.rejected])
    ctx.summary(f"{spec.kind} study {spec.title!r}: {len(run.pareto)} designs, {run.trust['decision']}"
                + (f", best {next(iter(run.pareto[0]['objectives']))} = "
                   f"{next(iter(run.pareto[0]['objectives'].values())):.6g}" if run.pareto else ""))
    return {"metrics": ctx.report["metrics"]}
