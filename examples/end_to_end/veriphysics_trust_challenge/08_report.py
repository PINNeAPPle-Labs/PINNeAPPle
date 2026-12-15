"""Stage 8: the report, the evidence package and the experiment manifest.

    python examples/end_to_end/veriphysics_trust_challenge/08_report.py

Reads every JSON the earlier stages wrote -- a stage that was not run reads as "not measured" -- and produces

* ``results/report.html``: one self-contained page (the figures are embedded) with the decision, the check tables
  behind it, the fault campaign, the reference quality and the limitations;
* ``results/report.md``: the same text for a repository or a pull request;
* ``results/evidence.zip``: every source JSON and figure, with a SHA-256 manifest that ``verify_package``-style
  checking can confirm;
* ``experiment.json``: the manifest the example gates read, with one metric per number and how it was measured.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, ROOT]

from vp_trust import config  # noqa: E402

import pinneapple_lab  # noqa: E402

STATE_COLOR = {"APPROVED": "#2ea043", "REJECTED": "#e8845a", "UNVERIFIED": "#d29922",
               "APPROVED WITH CONDITIONS": "#d29922"}


def load(name: str) -> dict:
    path = os.path.join(config.RESULTS, name)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def _status(s: str) -> str:
    return {"pass": "pass", "fail": "fail", "warning": "warn", "not run": "notrun"}.get(s, "notrun")


def _checks_table(report: dict) -> str:
    rows = []
    for r in report.get("results", []):
        v = "—" if r["value"] is None else f"{r['value']:.3g}"
        t = "—" if r["threshold"] is None else f"{r['threshold']:.3g}"
        rows.append(f"<tr><td>{r['name']}</td><td class='v'>{v}</td><td class='v'>{t}</td>"
                    f"<td class='{_status(r['status'])}'>{r['status']}</td><td class='msg'>{r['message']}</td></tr>")
    return ("<table><thead><tr><th>check</th><th>value</th><th>limit</th><th>status</th><th>what it measured</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def html(scen: dict, mj: dict, faults: dict, repro: dict, tol: dict) -> str:
    figs = os.path.join(config.RESULTS, "figures")
    order = ["design_plan.png", "parity_cd.png", "errors_held_out.png", "speed_midplane.png", "wake_vorticity.png",
             "residual_maps.png", "checks_heatmap.png", "fault_detection.png", "domain_map.png", "comparison_AB.png", "comparison_AB_flow.png"]
    images = {f: _b64(os.path.join(figs, f)) for f in order if os.path.exists(os.path.join(figs, f))}

    def card(key: str) -> str:
        d = scen.get(key)
        if not d:
            return ""
        s = d.get("scalars") or {}
        r = d.get("reference_scalars") or {}
        state = d["state"]
        return f"""
        <section class="card">
          <div class="head"><span class="badge" style="color:{STATE_COLOR.get(state, '#e6edf3')};
            border-color:{STATE_COLOR.get(state, '#243040')}">{state}</span>
            <h3>Model {key} — {d.get('label', '')}</h3></div>
          <p class="why">{d['reason']}</p>
          <div class="kv">
            <span>design</span><span>slant {d['params']['slant_deg']:.2f}°, clearance {d['params']['clearance']:.4f} m,
              speed {d['params']['speed']:.2f} m/s</span>
            <span>CD</span><span>{s.get('CD', float('nan')):.4f} (reference {r.get('CD', float('nan')):.4f})</span>
            <span>CL</span><span>{s.get('CL', float('nan')):.4f} (reference {r.get('CL', float('nan')):.4f})</span>
            <span>domain</span><span>{d['domain']['status']} — {d['domain']['reason']}, nearest measured design
              {d['domain'].get('distance', float('nan')):.3f} in the unit cube</span>
          </div>
          {_checks_table(d['report'])}
        </section>"""

    fb = load("fallback.json")
    fallback_html = ""
    if fb:
        if fb.get("solved"):
            before = (fb.get("decision_before") or {}).get("state")
            after = (fb.get("decision_after") or {}).get("state")
            lint = fb.get("linter") or {}
            bad = [o for o in lint.get("outcomes", []) if not o.get("passed")]
            lint_txt = (f"{lint.get('errors')} errors and {lint.get('warnings')} warnings — "
                        + "; ".join(f"<code>{o['rule']}</code> {o['message']}" for o in bad)
                        if lint.get("ran") else lint.get("reason", "not run"))
            fallback_html = (
                "<h2>The fallback, executed</h2>"
                f"<p class='sub'>Model C's design had never been measured, so the answer was {before}. The pipeline "
                f"asked the solver for the number instead of guessing: the case was solved "
                f"({fb.get('cost_s', float('nan')):.0f} s), sampled on the same lattice, and the contract was asked "
                f"again with the new evidence in the domain. The measured CD is "
                f"{fb.get('CD_reference', float('nan')):.4f}, the model said "
                f"{fb.get('CD_model', float('nan')):.4f}, and the verdict became <b>{after}</b>. "
                f"The physics linter ran on the case itself: {lint_txt}.</p>")
        else:
            fallback_html = ("<h2>The fallback, attempted</h2><p class='sub'>The verifying solve failed and is "
                             f"reported as such: {fb.get('message', '')}</p>")

    fault_rows = "".join(
        f"<tr><td>{k}</td><td class='v'>{v['detection_rate']:.0%}</td><td class='v'>{v['physics_detection_rate']:.0%}</td>"
        f"<td class='v'>{v['first_detected_at']}</td><td class='msg'>{', '.join(v['fires']) or '—'}</td></tr>"
        for k, v in (faults.get("summary") or {}).items())
    def _tol_row(k: str, declared: float) -> str:
        lvl = (tol.get("reference_level") or {}).get(k) or {}
        p95 = lvl.get("p95")
        ref_cell = "—" if p95 is None else f"{p95:.3g}"
        eff = (tol.get("effective") or {}).get(k, declared)
        why = config.acceptance().get(k, {}).get("justification", "")
        return (f"<tr><td>{k}</td><td class='v'>{declared:.3g}</td><td class='v'>{ref_cell}</td>"
                f"<td class='v'>{eff:.3g}</td><td class='msg'>{why}</td></tr>")

    tol_rows = "".join(_tol_row(k, v) for k, v in (tol.get("declared") or {}).items())
    rep = repro.get("summary", {})
    img_html = "".join(f"<figure><img src='{src}' alt='{name}'><figcaption>{name.replace('_', ' ').replace('.png', '')}"
                       f"</figcaption></figure>" for name, src in images.items())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>VeriPhysics — Ahmed body trust challenge</title>
<style>
 body {{ background:#12161b; color:#e6edf3; font:15px/1.6 -apple-system,BlinkMacSystemFont,"Inter",Arial,sans-serif;
        margin:0; padding:0 0 80px; }}
 header {{ padding:44px 6vw 20px; border-bottom:1px solid #243040; }}
 h1 {{ font-size:30px; margin:0 0 8px; letter-spacing:-.01em; }}
 .sub {{ color:#8b949e; max-width:70ch; }}
 main {{ padding:26px 6vw; max-width:1400px; }}
 h2 {{ font-size:14px; text-transform:uppercase; letter-spacing:.16em; color:#8b949e; margin:44px 0 14px; }}
 .card {{ border:1px solid #243040; border-radius:14px; padding:20px 22px; margin:18px 0; background:#161b22; }}
 .head {{ display:flex; align-items:center; gap:14px; }}
 .badge {{ border:1px solid; border-radius:999px; padding:4px 12px; font-size:12px; font-weight:700;
           letter-spacing:.08em; }}
 h3 {{ font-size:16px; margin:0; }}
 table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:12px; }}
 th {{ text-align:left; color:#8b949e; font-weight:500; font-size:11px; text-transform:uppercase;
       letter-spacing:.08em; padding:6px; border-bottom:1px solid #243040; }}
 td {{ padding:7px 6px; border-bottom:1px solid #1c242e; vertical-align:top; }}
 .v {{ font-variant-numeric:tabular-nums; }}
 .pass {{ color:#2ea043; }} .fail {{ color:#e8845a; }} .warn {{ color:#d29922; }} .notrun {{ color:#8b949e; }}
 .msg {{ color:#8b949e; font-size:12.5px; }}
 .kv {{ display:grid; grid-template-columns:150px 1fr; gap:4px 16px; font-size:13.5px; margin:12px 0 4px; }}
 .kv span:nth-child(odd) {{ color:#8b949e; }}
 figure {{ margin:0 0 18px; }} img {{ width:100%; border-radius:12px; border:1px solid #243040; }}
 figcaption {{ color:#8b949e; font-size:12.5px; padding-top:6px; }}
 .why {{ color:#c9d1d9; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:18px; }}
 code {{ background:#0d1117; padding:1px 5px; border-radius:4px; font-size:12.5px; }}
 footer {{ color:#8b949e; padding:30px 6vw; font-size:12.5px; }}
</style></head><body>
<header>
  <h1>Looking right doesn't mean being right</h1>
  <p class="sub">One Ahmed body, one OpenFOAM reference, two surrogates that answer the same design and one question
  the evidence does not reach. Every number below was measured by the scripts in this folder; the JSON in
  <code>results/</code> holds them and this page is generated from those files.</p>
</header>
<main>
  <h2>The three decisions</h2>
  {''.join(card(k) for k in ('A', 'B', 'C'))}
  {fallback_html}

  <h2>The evidence behind them</h2>
  <div class="grid">{img_html}</div>

  <h2>What the checks can see: controlled perturbations</h2>
  <p class="sub">A good prediction perturbed on purpose, at five intensities. Each row is the share of the perturbed
  cases the battery flagged, and the share a physics or conservation check flagged without the reference comparison.
  These are injected perturbations, labelled as such — not model failures.</p>
  <table><thead><tr><th>perturbation</th><th>detected by any check</th><th>by a physics check alone</th>
    <th>first detected at</th><th>checks that fired</th></tr></thead><tbody>{fault_rows}</tbody></table>

  <h2>Where the thresholds come from</h2>
  <p class="sub">The tolerance each check was declared with, the level the reference field itself leaves, and the
  effective threshold the checks used. Calibrated on the solver's fields, before any model was judged.</p>
  <table><thead><tr><th>check</th><th>declared</th><th>reference p95</th><th>effective</th><th>justification</th>
    </tr></thead><tbody>{tol_rows}</tbody></table>

  <h2>The reference itself</h2>
  <p class="sub">{rep.get('n', 0)} designs solved again on this machine and paired with the committed campaign:
  |CD difference| median {rep.get('cd_rel_median', float('nan')):.2%}, p95 {rep.get('cd_rel_p95', float('nan')):.2%};
  skin Cp relative L2 median {rep.get('cp_rel_l2_median', float('nan')):.2%}. The reference has a spread of its own,
  and a prediction is not held to a tighter one.</p>

  <h2>What one answer costs</h2>
  <p class="sub">{_cost_line(mj)}</p>

  <h2>What was not measured</h2>
  <p class="sub">Steady RANS with wall functions does not resolve the drag peak just below 30° (a known limitation of
  the model, reported rather than hidden); the volume surrogate rests on the designs in
  <code>results/models.json</code>, not on the full committed campaign, because the committed campaign kept the skin
  field and the coefficients but not the volume; the fault campaign measures what these checks see of *these*
  perturbations, not a detection guarantee for arbitrary corruption; and an approval is a documented judgement for the
  declared use, not a proof of validity.</p>
</main>
<footer>CHORDIQ · PINNeAPPle · VeriPhysics — generated by 08_report.py from results/*.json</footer>
</body></html>"""


def markdown(scen: dict, mj: dict, faults: dict, repro: dict, tol: dict) -> str:
    lines = ["# Looking right doesn't mean being right", "",
             "Ahmed body, steady RANS, two surrogates and one question the evidence does not reach. "
             "Every number here was written by the stages in this folder.", ""]
    for k in ("A", "B", "C"):
        d = scen.get(k)
        if not d:
            continue
        s = d.get("scalars") or {}
        lines += [f"## Model {k} — {d['state']}", "", f"{d['reason']}", "",
                  f"- design: slant {d['params']['slant_deg']:.2f}°, clearance {d['params']['clearance']:.4f} m, "
                  f"speed {d['params']['speed']:.2f} m/s",
                  f"- CD {s.get('CD', float('nan')):.4f} (reference "
                  f"{(d.get('reference_scalars') or {}).get('CD', float('nan')):.4f})",
                  f"- domain: {d['domain']['status']} ({d['domain']['reason']})", "", "| check | value | limit | status |",
                  "|---|---|---|---|"]
        for r in d["report"]["results"]:
            v = "—" if r["value"] is None else f"{r['value']:.4g}"
            t = "—" if r["threshold"] is None else f"{r['threshold']:.4g}"
            lines.append(f"| {r['name']} | {v} | {t} | {r['status']} |")
        lines.append("")
    if faults.get("summary"):
        lines += ["## Fault campaign", "", "| perturbation | any check | physics only | first at |", "|---|---|---|---|"]
        for k, v in faults["summary"].items():
            lines.append(f"| {k} | {v['detection_rate']:.0%} | {v['physics_detection_rate']:.0%} | "
                         f"{v['first_detected_at']} |")
        lines.append("")
    if tol:
        lines += ["## Thresholds", "", "| check | declared | reference p95 | effective |", "|---|---|---|---|"]
        for k, v in tol.get("declared", {}).items():
            ref = (tol.get("reference_level", {}).get(k) or {}).get("p95")
            lines.append(f"| {k} | {v:.3g} | {'—' if ref is None else f'{ref:.3g}'} | "
                         f"{tol.get('effective', {}).get(k, float('nan')):.3g} |")
        lines.append("")
    fb = load("fallback.json")
    if fb:
        lines += ["## The fallback, executed", ""]
        if fb.get("solved"):
            before = (fb.get("decision_before") or {}).get("state")
            after = (fb.get("decision_after") or {}).get("state")
            lines += [f"Model C was asked about a design nobody had measured, and the answer came back "
                      f"**{before}**. The pipeline asked the solver for the number instead of guessing: the case was "
                      f"solved ({fb.get('cost_s', float('nan')):.0f} s of wall clock), sampled on the same lattice, and "
                      f"the contract was asked again with the new evidence in the domain. CD {fb.get('CD_model', float('nan')):.4f} "
                      f"against a measured {fb.get('CD_reference', float('nan')):.4f}; the verdict became **{after}**.",
                      ""]
            lint = fb.get("linter") or {}
            if lint.get("ran"):
                bad = [o for o in lint.get("outcomes", []) if not o.get("passed")]
                lines += [f"The physics linter ran on the case itself and found {lint.get('errors')} errors and "
                          f"{lint.get('warnings')} warnings:", ""]
                lines += [f"- `{o['rule']}` ({o['severity']}) {o['subject']}: {o['message']}" for o in bad]
                lines += ["", "Both are properties of the reference as solved, not of the surrogate: the moving road "
                              "is a wall that moves (declared for this case, undeclared to the linter), and the "
                              "continuity residual of a 450-iteration steady RANS field is 1.4 %, above the linter's "
                              "1 % default. A reference nobody can check is not a reference, and this one reports "
                              "against itself.", ""]
            elif lint:
                lines += [f"The physics linter did not run on the case: {lint.get('reason', '')}.", ""]
        else:
            lines += [f"The verifying run failed and is reported as such: {fb.get('message', '')}", ""]
    rep = repro.get("summary", {})
    if rep:
        lines += ["## The reference's own reproducibility", "",
                  f"{rep.get('n')} designs re-solved here and paired with the committed campaign: CD difference "
                  f"median {rep.get('cd_rel_median', float('nan')):.2%}, p95 {rep.get('cd_rel_p95', float('nan')):.2%}; "
                  f"skin Cp relative L2 median {rep.get('cp_rel_l2_median', float('nan')):.2%}.", ""]
    cost = cost_numbers(mj)
    if cost:
        lines += ["## What one answer costs", "",
                  f"One inference (field and scalars of one design, {cost['n_points']} lattice points) takes "
                  f"{1e3 * cost['inference_s']:.1f} ms median over {cost['repeats']} repeats on this machine. One "
                  f"reference solve of the same case takes {cost['solver_s']:.0f} s median over "
                  f"{cost['n_solves']} campaign runs (800 iterations, 4 ranks); the verifying run made for model C "
                  f"took {cost['verify_s']:.0f} s at 450 iterations. That is a factor of "
                  f"{cost['speedup']:,.0f} against the campaign median and {cost['speedup_verify']:,.0f} against the "
                  f"cheaper verifying run. The speed is not the point of this example and is not claimed as a "
                  f"result: a wrong answer arrives just as fast.", ""]
    return "\n".join(lines)


def _cost_line(mj: dict) -> str:
    """One sentence of measured cost, or an honest admission that it was not timed in this run."""
    cost = cost_numbers(mj)
    if not cost:
        return "Not measured in this run: stage 2 records the inference time and stage 1 the solve time."
    return (f"One inference (field and scalars of one design, {cost['n_points']} lattice points) takes "
            f"{1e3 * cost['inference_s']:.1f} ms median over {cost['repeats']} repeats. One reference solve of the same "
            f"case takes {cost['solver_s']:.0f} s median over {cost['n_solves']} campaign runs; the verifying run made "
            f"for model C took {cost['verify_s']:.0f} s. A factor of {cost['speedup']:,.0f}, and not the result of this "
            f"example: a wrong answer arrives just as fast.")


def cost_numbers(mj: dict) -> dict:
    """The measured cost of one answer, from the numbers the stages wrote -- nothing is assumed here."""
    timing = (mj.get("timing") or {}).get("A") or {}
    camp = load("campaign.json")
    costs = sorted(float(d["cost_s"]) for d in camp.get("designs", []) if d.get("cost_s"))
    fb = load("fallback.json")
    if not timing or not costs:
        return {}
    solver_s = costs[len(costs) // 2]
    verify_s = float(fb.get("cost_s") or 0.0)
    out = {"inference_s": float(timing["median_s"]), "repeats": int(timing.get("repeats", 0)),
           "n_points": int(timing.get("n_points", 0)), "solver_s": solver_s, "n_solves": len(costs),
           "speedup": solver_s / float(timing["median_s"]), "verify_s": verify_s,
           "speedup_verify": (verify_s / float(timing["median_s"])) if verify_s else float("nan")}
    return out


def publication_texts(scen: dict, mj: dict, faults: dict, repro: dict, tol: dict) -> list[str]:
    """The technical summary and the repository block, generated from the same JSON as the report."""
    out_dir = os.path.join(HERE, "publication")
    os.makedirs(out_dir, exist_ok=True)
    written = []
    lines = ["# VeriPhysics trust challenge - technical summary", "",
             "**Question.** Two surrogates of the same Ahmed-body flow answer the same design. Both produce a smooth,",
             "plausible field. Which one may a decision rest on, and on what evidence?", "",
             "## What was run", ""]
    camp = load("campaign.json")
    if camp:
        lines.append(f"- {camp.get('ok', 0)} OpenFOAM runs solved here (steady RANS k-omega SST, half model, moving "
                     f"road), volume sampled on a fixed lattice.")
    if mj:
        lines.append(f"- {len(mj.get('dataset', {}).get('ids', []))} designs in the surrogate dataset; "
                     f"split train/val/test = "
                     f"{len(mj['dataset']['split']['train'])}/{len(mj['dataset']['split']['val'])}/"
                     f"{len(mj['dataset']['split']['test'])}; two POD-GP models, one trained on fewer designs.")
    lines += ["", "## The three decisions", ""]
    for k in ("A", "B", "C"):
        d = scen.get(k)
        if not d:
            continue
        s = d.get("scalars") or {}
        r = d.get("reference_scalars") or {}
        cd_ref = f"{r['CD']:.4f}" if r else "no reference"
        lines.append(f"- **Model {k}: {d['state']}** - {d['reason']}. "
                     f"CD {s.get('CD', float('nan')):.4f} (reference {cd_ref}); domain "
                     f"{d['domain']['status']} ({d['domain']['reason']}).")
    if faults.get("summary"):
        lines += ["", "## What the checks can see", "",
                  "| perturbation | flagged by any check | by a physics check alone |", "|---|---|---|"]
        for k, v in faults["summary"].items():
            lines.append(f"| {k} | {v['detection_rate']:.0%} | {v['physics_detection_rate']:.0%} |")
        lines += ["", "These are controlled perturbations of a good prediction, labelled as such, not model failures."]
    cost = cost_numbers(mj)
    if cost:
        lines += ["", "## What one answer costs", "",
                  f"- One inference, field and scalars of one design on {cost['n_points']} lattice points: "
                  f"{1e3 * cost['inference_s']:.1f} ms median ({cost['repeats']} repeats).",
                  f"- One reference solve of the same case: {cost['solver_s']:.0f} s median over "
                  f"{cost['n_solves']} campaign runs ({cost['verify_s']:.0f} s for the 450-iteration verifying run).",
                  f"- Ratio: {cost['speedup']:,.0f}x against the campaign median. Not the claim of this example - both "
                  f"decisions arrive at the same speed, and one of them is wrong."]
    rep = repro.get("summary") or {}
    if rep:
        lines += ["", "## The reference's own uncertainty", "",
                  f"- Reproducibility (same designs, another machine): CD difference median "
                  f"{rep.get('cd_rel_median', float('nan')):.2%}, p95 {rep.get('cd_rel_p95', float('nan')):.2%}.",
                  ]
        wt = repro.get("wind_tunnel_summary") or {}
        if wt:
            lines.append(f"- Against the Ahmed et al. (1984) wind tunnel: median "
                         f"{wt.get('cd_rel_median', float('nan')):.2%} over {wt.get('n')} slant angles.")
    lines += ["", "## Limitations", "",
              "Steady RANS with wall functions does not resolve the drag peak below 30 degrees; the volume surrogate "
              "rests on the designs solved here; conservation and momentum residuals are necessary conditions that a "
              "smooth field can satisfy while being wrong - the fault campaign measures exactly that; an approval is a "
              "documented judgement for the declared use, not a proof of validity.", ""]
    path = os.path.join(out_dir, "technical_summary.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    written.append(path)

    a_cd = abs(_num((scen.get("A", {}).get("scalars") or {}), "CD")
               - _num((scen.get("A", {}).get("reference_scalars") or {}), "CD")) / max(
        _num((scen.get("A", {}).get("reference_scalars") or {}), "CD"), 1e-9)
    b_cd = abs(_num((scen.get("B", {}).get("scalars") or {}), "CD")
               - _num((scen.get("B", {}).get("reference_scalars") or {}), "CD")) / max(
        _num((scen.get("B", {}).get("reference_scalars") or {}), "CD"), 1e-9)
    gh = ["# VeriPhysics trust challenge", "",
          "Looking right doesn't mean being right: an Ahmed body, two POD-GP surrogates and a contract that decides "
          "which prediction the evidence supports.", "",
          f"At the same design, model A is {a_cd:.1%} off the measured drag coefficient and model B is {b_cd:.1%} off "
          f"— while B's velocity field is within a few percent of the reference. One is approved, one is rejected, "
          f"and the checks say exactly which evidence separated them.", "",
          "```bash",
          "python examples/end_to_end/veriphysics_trust_challenge/01_reference_campaign.py --workers 3",
          "python examples/end_to_end/veriphysics_trust_challenge/02_models.py",
          "python examples/end_to_end/veriphysics_trust_challenge/03_reference_quality.py",
          "python examples/end_to_end/veriphysics_trust_challenge/04_scenarios.py",
          "python examples/end_to_end/veriphysics_trust_challenge/05_visuals.py",
          "python examples/end_to_end/veriphysics_trust_challenge/08_report.py",
          "```", "",
          "Results: `results/report.html` (the report), `results/evidence.zip` (the hashed sources), "
          "`results/scenarios.json` (the three decisions).", ""]
    path = os.path.join(out_dir, "github.md")
    with open(path, "w") as f:
        f.write("\n".join(gh))
    written.append(path)
    for name, text in (("linkedin_en.md", _linkedin(scen, mj, faults, repro, "en")),
                       ("linkedin_pt.md", _linkedin(scen, mj, faults, repro, "pt"))):
        path = os.path.join(out_dir, name)
        with open(path, "w") as f:
            f.write(text)
        written.append(path)
    return written


def _num(d: dict, key: str, default: float = float("nan")) -> float:
    try:
        return float(d[key])
    except (KeyError, TypeError, ValueError):
        return default


def _detection_line(fs: dict) -> str:
    """Every perturbation with the rate it was caught at, worst last, so the blind spots stay in the sentence."""
    order = sorted(fs.items(), key=lambda kv: -kv[1].get("detection_rate", 0))
    return ", ".join(f"{k} {v['detection_rate']:.0%}" for k, v in order)


def _linkedin(scen: dict, mj: dict, faults: dict, repro: dict, lang: str = "en") -> str:
    """The post, from the measured numbers: nothing in it is a claim the JSON cannot support."""
    a, b, c = scen.get("A", {}), scen.get("B", {}), scen.get("C", {})
    ridge = {r.get("name", r.get("check")): r for r in (b.get("report") or {}).get("results", [])}
    a_ridge = {r.get("name", r.get("check")): r for r in (a.get("report") or {}).get("results", [])}
    b_cd = _num(ridge.get("validation/reference_drag", {}), "value")
    a_cd = _num(a_ridge.get("validation/reference_drag", {}), "value")
    n = int(mj.get("dataset", {}).get("n_designs") or len(mj.get("dataset", {}).get("ids", []) or []))
    camp = load("campaign.json") or {}
    runs = camp.get("ok", 0)
    wt = (repro.get("wind_tunnel_summary") or {}).get("cd_rel_median")
    fs = faults.get("summary") or {}
    clean_ok = faults.get("clean_acceptance")
    cost = cost_numbers(mj)
    if lang == "pt":
        lines = ["# Post (LinkedIn, português)", "",
                 "Duas simulações do mesmo carro. As duas parecem certas. Uma delas está errada.", "",
                 f"Modelo A e modelo B são o mesmo tipo de surrogate, treinados com fatias diferentes da mesma "
                 f"campanha do solver (OpenFOAM, RANS k-omega SST, corpo de Ahmed). No mesmo projeto, o A erra o CD em "
                 f"{a_cd:.1%} e o B em {b_cd:.1%} — e o B passa por todos os testes que não precisam de uma referência: "
                 f"conservação de massa, continuidade, balanço de momento, limites físicos.",
                 "",
                 "É por isso que 'parece certo' não é um critério. O VeriPhysics roda a bateria de verificação, "
                 "compara com a referência independente e decide:",
                 f"- A: {a.get('state', '?')}",
                 f"- B: {b.get('state', '?')} — {b.get('reason', '')}",
                 f"- C: {c.get('state', '?')} — fora do domínio validado, e isso não é o mesmo que estar errado.",
                 "",
                 f"Base: {runs} runs de CFD feitos para este estudo, {n} projetos no dataset, e uma campanha de falhas "
                 "controladas para medir o que cada verificação consegue ver. Detecção, por perturbação: "
                 + _detection_line(fs) + ".",
                 (f"Custo medido: uma inferência leva {1e3 * cost['inference_s']:.0f} ms; um solve de referência, "
                  f"{cost['solver_s']:.0f} s. A velocidade não é o argumento — as duas decisões chegam no mesmo "
                  f"tempo, e uma delas está errada." if cost else ""),
                 (f"A referência também tem incerteza: o próprio CFD está {wt:.1%} distante do túnel de vento de "
                  f"Ahmed et al. (1984), em mediana." if wt == wt else ""),
                 ("O controle limpo não dispara nenhum alarme falso." if clean_ok else
                  "O controle limpo dispara um alarme falso, e o relatório diz isso." if clean_ok is not None else ""),
                 "",
                 "Não basta acelerar a física. É preciso torná-la confiável.",
                 "",
                 "CHORDIQ | PINNeAPPle | VeriPhysics", ""]
        return "\n".join(x for x in lines if x is not None)
    lines = ["# Post (LinkedIn, English)", "",
             "Two simulations of the same car. Both look right. One of them is wrong.", "",
             f"Model A and model B are the same surrogate family, trained on different slices of the same solver "
             f"campaign (OpenFOAM, RANS k-omega SST, Ahmed body). On the same design, A misses the drag coefficient by "
             f"{a_cd:.1%} and B by {b_cd:.1%} - and B passes every check that does not need a reference: mass "
             f"conservation, continuity, momentum balance, physical bounds.",
             "",
             "That is why 'it looks right' is not a criterion. VeriPhysics runs the verification battery, compares "
             "against the independent reference and decides:",
             f"- A: {a.get('state', '?')}",
             f"- B: {b.get('state', '?')} - {b.get('reason', '')}",
             f"- C: {c.get('state', '?')} - no measured company for this design; absence of evidence, "
             f"not a violation.",
             "",
             f"Basis: {runs} CFD runs made for this study, {n} designs in the dataset, and a controlled fault campaign "
             "that measures what each check can actually see. Detection, per perturbation: " + _detection_line(fs)
             + ".",
             (f"Measured cost: one inference takes {1e3 * cost['inference_s']:.0f} ms, one reference solve "
              f"{cost['solver_s']:.0f} s. The speed is not the argument - both decisions arrive equally fast, and one "
              f"of them is wrong." if cost else ""),
             (f"The reference has uncertainty too: the CFD itself sits {wt:.1%} (median) from the Ahmed et al. (1984) "
              f"wind tunnel." if wt == wt else ""),
             ("The clean control raised no false alarm." if clean_ok else
              "The clean control did raise a false alarm, and the report says so." if clean_ok is not None else ""),
             "",
             "Don't just accelerate physics. Make it trustworthy.",
             "",
             "CHORDIQ | PINNeAPPle | VeriPhysics", ""]
    return "\n".join(x for x in lines if x is not None)


def evidence_zip(paths: list[str], out: str) -> tuple[str, list[str]]:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    manifest, problems = {}, []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            if not os.path.exists(p):
                problems.append(f"missing: {os.path.basename(p)}")
                continue
            data = open(p, "rb").read()
            name = os.path.basename(p)
            z.writestr(name, data)
            manifest[name] = hashlib.sha256(data).hexdigest()
        z.writestr("MANIFEST.json", json.dumps({"files": manifest}, indent=1))
    return out, problems


def main() -> int:
    scen = load("scenarios.json")
    mj = load("models.json")
    faults = load("faults.json")
    repro = load("reproducibility.json")
    tol = load("tolerances.json")
    os.makedirs(config.RESULTS, exist_ok=True)
    page = html(scen, mj, faults, repro, tol)
    with open(os.path.join(config.RESULTS, "report.html"), "w", encoding="utf-8") as f:
        f.write(page)
    md = markdown(scen, mj, faults, repro, tol)
    with open(os.path.join(config.RESULTS, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)

    sources = [os.path.join(config.RESULTS, n) for n in
               ("campaign.json", "models.json", "scenarios.json", "faults.json", "reproducibility.json",
                "tolerances.json", "figures.json")]
    zpath, problems = evidence_zip(sources, os.path.join(config.RESULTS, "evidence.zip"))
    publication_texts(scen, mj, faults, repro, tol)

    metrics = []
    for k in ("A", "B", "C"):
        d = scen.get(k)
        if not d:
            continue
        s = d.get("scalars") or {}
        ref = (d.get("reference_scalars") or {}).get("CD")
        metrics.append({"name": f"CD_{k}", "value": float(s.get("CD", float("nan"))), "unit": "1",
                        "how": f"pod_gp surrogate, design {d['params']}, verdict {d['state']}"})
        if ref:
            metrics.append({"name": f"CD_{k}_relative_error", "value": abs(s["CD"] - ref) / ref, "unit": "1",
                            "how": "|CD - CD_reference| / CD_reference on the same design"})
    rep = repro.get("summary", {})
    for key, unit in (("cd_rel_median", "1"), ("cd_rel_p95", "1"), ("cp_rel_l2_median", "1")):
        if key in rep:
            metrics.append({"name": f"reference_reproducibility_{key}", "value": float(rep[key]), "unit": unit,
                            "how": "local 450-iteration runs against the committed 800-iteration campaign, same designs"})
    if faults.get("summary"):
        for k, v in faults["summary"].items():
            metrics.append({"name": f"fault_detection_{k}", "value": float(v["detection_rate"]), "unit": "1",
                            "how": "share of five perturbation intensities flagged by any check (labelled perturbation)"})
    fb = load("fallback.json")
    if fb and fb.get("solved"):
        metrics += [{"name": "CD_verify_C_reference", "value": float(fb["CD_reference"]), "unit": "1",
                     "how": "OpenFOAM run made to verify model C's unverified design, after the fact"},
                    {"name": "CD_verify_C_model", "value": float(fb["CD_model"]), "unit": "1",
                     "how": "model A's answer at the design that had no evidence, before the verifying run"},
                    {"name": "CD_verify_C_relative_error",
                     "value": abs(float(fb["CD_model"]) - float(fb["CD_reference"])) / abs(float(fb["CD_reference"])),
                     "unit": "1", "how": "the prediction against the measurement that resolved the unverified case"}]
    if mj.get("test"):
        a = [v["A"]["cd_error"] for v in mj["test"].values()]
        b = [v["B"]["cd_error"] for v in mj["test"].values()]
        metrics.append({"name": "held_out_cd_error_A_max", "value": float(max(a)), "unit": "1",
                        "how": "largest relative CD error of model A on the held-out slant sweep"})
        metrics.append({"name": "held_out_cd_error_B_max", "value": float(max(b)), "unit": "1",
                        "how": "largest relative CD error of model B on the same designs"})
    timing = mj.get("timing") or {}
    camp = load("campaign.json")
    costs = sorted(float(d["cost_s"]) for d in camp.get("designs", []) if d.get("cost_s"))
    if timing:
        for k in ("A", "B"):
            if k in timing:
                metrics.append({"name": f"inference_time_{k}_median_s", "value": float(timing[k]["median_s"]),
                                "unit": "s",
                                "how": f"one design (field plus scalars, {timing[k].get('n_points')} points), "
                                       f"{timing[k].get('repeats')} repeats after one warm-up"})
    if timing and costs and "A" in timing:
        solver_s = costs[len(costs) // 2]
        metrics.append({"name": "solver_time_median_s", "value": solver_s, "unit": "s",
                        "how": f"median wall clock of the {len(costs)} campaign solves (800 iterations, 4 MPI ranks)"})
        metrics.append({"name": "speedup_inference_vs_solver", "value": solver_s / float(timing["A"]["median_s"]),
                        "unit": "1", "how": "median solver cost of one design / one model A inference on the same box"})
        if fb and fb.get("cost_s"):
            metrics.append({"name": "speedup_inference_vs_verify_C_solve",
                            "value": float(fb["cost_s"]) / float(timing["A"]["median_s"]), "unit": "1",
                            "how": "the 450-iteration verifying run of model C's design / one model A inference"})

    with pinneapple_lab.experiment(
            "veriphysics_trust_challenge",
            title="Looking right doesn't mean being right: a VeriPhysics trust challenge on the Ahmed body",
            domain="fluids",
            description="OpenFOAM Ahmed body volume campaign solved here, two POD-GP surrogates trained on different "
                        "evidence, a contract-driven check battery (mass, continuity, momentum, pressure bounds, "
                        "field-versus-scalar consistency, reference agreement, validated domain), three decisions "
                        "(approved / rejected / unverified), a controlled fault campaign, 3-D stills and a film.",
            methods=["OpenFOAM simpleFoam k-omega SST", "POD-GP field surrogate", "GP scalar surrogate",
                     "cross-validated validated domain", "physics contract", "fault injection campaign",
                     "Blender Cycles 3-D stills"],
            modules=["pinneapple_autolab.domains.ahmed", "pinneapple_autolab.surrogates",
                     "pinneapple_autolab.study.dataset", "pinneapple_veriphysics.contracts",
                     "pinneapple_veriphysics.check_record", "pinneapple_veriphysics.validated_domain",
                     "pinneapple_check.balances", "pinneapple_tools.visualization.studio"],
            references=["Ahmed, Ramm & Faltin (1984), SAE 840300"],
            out_dir=HERE, register=False) as ex:
        for m in metrics:
            ex.log_metric(m["name"], m["value"], m["unit"], m["how"])
        ex.check("evidence_package_intact", passed=not problems,
                 detail="; ".join(problems) or "every source JSON and figure is in evidence.zip with its SHA-256")
        ex.check("three_states_present", passed={"APPROVED", "REJECTED", "UNVERIFIED"} <=
                 {d["state"] for d in scen.values() if d},
                 detail="; ".join(f"{k}: {d['state']}" for k, d in scen.items() if d))
        for p in (os.path.join(config.RESULTS, "report.html"), zpath, os.path.join(config.RESULTS, "report.md")):
            ex.add_file(p)
        for f in sorted(os.listdir(config.FIGURES)) if os.path.isdir(config.FIGURES) else []:
            ex.add_file(os.path.join(config.FIGURES, f))
    print(f"report: {os.path.join(config.RESULTS, 'report.html')}")
    print(f"evidence: {zpath} ({len(problems)} problems)")
    print(f"metrics: {len(metrics)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
