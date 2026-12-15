"""The page the hull pipeline produces: what ran, what it measured, what the verification layer refused to approve, and
what is left to do -- as one self-contained HTML report with the 3-D scene beside it.

Everything here is the library's own reporting stack (:func:`pinneapple_autolab.study.report.write_report` for the page,
:mod:`pinneapple_autolab.domains.ship_figures` for the pictures, the studio viewer for the 3-D), so the same page comes
out of the example script, out of the Studio app and out of a campaign run: only the case changes.

    out = render_dashboard(hull, speed, ref, out_dir="runs/hull-001", parecer=parecer, doe=doe,
                           db_info=db_info, steps=steps)
    print(out["page"])          # .../dashboard.html, with the figures inline and the scene in an iframe

The honest part is deliberate: the page carries the parecer's status, and a run whose resistance has not settled is
marked as such wherever its number appears -- a dashboard that shows a swinging Rt as a result is worse than no
dashboard.
"""
from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from . import ship_figures as sf
from .ship import VARIABLES, design

__all__ = ["plan_screening_doe", "render_dashboard", "build_sections", "SETTLED_MAX"]

SETTLED_MAX = 0.05          # relative spread of Rt over the last third of the run that counts as settled


def plan_screening_doe(n: int, seed: int = 7, minutes_per_case: float = 6.0) -> list[dict]:
    """A maximin plan of ``n`` screening points over the hull family, with the cost of each one.

    The plan is scaled to the family's bounds and never to the Wigley corner: the validation case is deliberately
    outside the space the surrogate is trained on."""
    from ..study.campaign import plan_doe, space_from_variables

    plan = plan_doe(space_from_variables(VARIABLES), n, "maximin", seed=seed)
    out = []
    for case in plan["cases"]:
        p = {v.name: float(case[v.name]) for v in VARIABLES}
        hull, speed = design(p)
        out.append({**p, "speed_m_s": round(speed, 4), "Re": float(hull.reynolds(speed)), "mesh": "L1",
                    "minutes_estimate": minutes_per_case})
    return out


def render_dashboard(hull, speed: float, ref: Mapping[str, Any], *, out_dir: str,
                     parecer: Mapping[str, Any], doe: Sequence[Mapping[str, Any]],
                     db_info: Mapping[str, Any] | None = None, db_check: Sequence[str] = (),
                     steps: Sequence[Mapping[str, Any]] = (), run_name: str = "", warnings: Sequence[str] = (),
                     title: str | None = None, scene_scale: float = 3.0) -> dict[str, Any]:
    """Write the figures, the 3-D view and the dashboard into ``out_dir``; return what was written.

    ``ref`` is the read-back of a free-surface case (:meth:`ShipResistance._read_all`): ``hull_points``, ``hull_cp``,
    ``hull_cf``, ``wave``/``wave_x``/``wave_y``, ``history`` and the resistance keys. ``parecer`` is a
    :func:`~pinneapple_autolab.domains.ship_verdict.parecer_of_run` result."""
    os.makedirs(out_dir, exist_ok=True)
    fr = float(hull.froude(speed))
    figs = {
        "cp": sf.skin(ref["hull_points"], ref["hull_cp"], os.path.join(out_dir, "hull_cp.png"), hull=hull,
                      label="Cp", title=f"Cp on the hull, Fr {fr:g}, t = {ref['t_last']:g} s"),
        "cf": sf.skin(ref["hull_points"], ref["hull_cf"], os.path.join(out_dir, "hull_cf.png"), hull=hull, label="Cf",
                      diverge=False, title=f"Cf on the hull, Fr {fr:g}, t = {ref['t_last']:g} s"),
        "wave": sf.wave_map(ref["wave_x"], ref["wave_y"], ref["wave"], os.path.join(out_dir, "wave.png"), hull=hull,
                            title=f"free-surface elevation, Fr {fr:g}, t = {ref['t_last']:g} s"),
        "history": sf.history(ref["history"], os.path.join(out_dir, "history.png"), title="resistance history",
                              settled_max=SETTLED_MAX),
        "components": sf.components(ref, os.path.join(out_dir, "components.png")),
    }
    from pinneapple_tools.visualization.studio.web import web_viewer

    scene = sf.scene(ref["hull_points"], ref["hull_cp"], ref["hull_cf"], wave=ref, hull=hull,
                     title=f"Hull, Fr {fr:g}", wave_scale=scene_scale)
    web_viewer(scene, os.path.join(out_dir, "scene"), title=f"Hull, Fr {fr:g}", single_file=True, filename="scene.html")
    three_d = os.path.join("scene", "scene.html")

    sections = build_sections(hull=hull, speed=speed, ref=ref, parecer=parecer, doe=doe, db_info=db_info,
                              db_check=db_check, steps=steps, run_name=run_name, warnings=warnings, figs=figs,
                              threed=three_d)
    from ..study.report import write_report

    page = write_report(title or f"Hull resistance pipeline -- {time.strftime('%Y-%m-%d %H:%M')}", sections,
                        os.path.join(out_dir, "dashboard.html"), base=out_dir)
    return {"page": page, "three_d": os.path.join(out_dir, three_d), "figures": figs,
            "status": parecer.get("status", "unvalidated"), "sections": len(sections)}


def build_sections(*, hull, speed: float, ref: Mapping[str, Any], parecer: Mapping[str, Any],
                   doe: Sequence[Mapping[str, Any]], figs: Mapping[str, str], threed: str,
                   db_info: Mapping[str, Any] | None = None, db_check: Sequence[str] = (),
                   steps: Sequence[Mapping[str, Any]] = (), run_name: str = "",
                   warnings: Sequence[str] = ()) -> list[dict]:
    """The sections of the page, in reading order. ``ref`` and ``parecer`` as in :func:`render_dashboard`."""
    from .ship import CONDITIONS

    fr = float(hull.froude(speed))
    ittc = float(hull.ittc57_cf(hull.reynolds(speed)))
    settled = float(ref.get("Rt_settled", float("nan")))
    status = str(parecer.get("status", "unvalidated")).upper()
    q = 0.5 * 998.2 * speed ** 2
    db_info = db_info or {}
    sections: list[dict] = []

    sections.append({
        "title": "What was claimed, and what of it this page answers",
        "text": ("The reference claim is a surrogate that returns the pressure, the friction and the wave pattern of a "
                 "hull, and its resistance within 1.5%, in under a minute instead of eight hours of CFD. This page is "
                 "the pipeline that would have to be true for that, measured on what is on disk today. The geometry, "
                 "both CFD routes and the verification layer are in place; the reference run has not settled, so there "
                 "is no number to train against yet -- and the verification layer says so rather than approving it."),
        "table": {"columns": ["route", "solver", "what it resolves", "time per case", "status"],
                  "rows": [["reference", "interFoam (VOF)", "pressure, friction, wave pattern, wave resistance",
                            "hours (this run: 30 s of physical time)", "read back, not settled"],
                           ["screening", "simpleFoam (double body)", "pressure, friction, form factor",
                            "minutes", "case written, not run"],
                           ["surrogate", "trained on the screening campaign", "the same fields, in seconds",
                            "seconds", "waiting for the campaign"]]},
        "decision": "REVIEW"})

    if steps:
        sections.append({"title": "Steps that ran",
                         "text": "Each line is a stage of the pipeline that produced something in this folder.",
                         "table": {"columns": ["step", "what it did", "seconds"],
                                   "rows": [[s.get("name", ""), s.get("text", ""), f"{s.get('seconds', 0):g}"]
                                            for s in steps]}})

    sections.append({
        "title": "The hull",
        "text": (f"Four variables (L/B, B/T, Cb, Fr) on a fixed {hull.L:g} m model. This case is the Wigley corner "
                 f"(L/B {hull.L_B:g}, B/T {hull.B_T:g}, Cb {hull.cb:.4f}) -- the one with published resistance, and "
                 f"deliberately outside the design space. Geometry warnings: {list(warnings) or 'none'}. "
                 f"Conditions: {CONDITIONS['turbulence']}, {CONDITIONS['attitude']}."),
        "table": {"columns": ["quantity", "value"],
                  "rows": [["length / beam / draft", f"{hull.L:g} / {hull.B:.3f} / {hull.T:.3f} m"],
                           ["displacement", f"{hull.volume:.4f} m3"],
                           ["wetted area", f"{hull.wetted_area:.4f} m2"],
                           ["waterplane area", f"{hull.waterplane_area:.4f} m2"],
                           ["midship area", f"{hull.midship_area:.4f} m2"]]}})

    sections.append({
        "title": "Reference route: what the VOF case says today",
        "text": (f"Read from {run_name or 'the reference case'}. The pressure integral is taken on the dynamic part: the "
                 f"hydrostatic head integrates to exactly zero along the ship and only adds cancellation noise. The "
                 f"number that matters is the spread of Rt over the last third of the run -- {settled:.0%}. Until that "
                 f"is small, Rt is a sample of a sloshing tank, not a resistance."),
        "table": {"columns": ["quantity", "value", "note"],
                  "rows": [["speed", f"{speed:.3f} m/s", f"Fr {fr:g} on a {hull.L:g} m model"],
                           ["Reynolds", f"{hull.reynolds(speed):.3g}", f"ITTC-57 Cf {ittc:.5f}"],
                           ["Rt", f"{ref.get('Rt', float('nan')):.2f} N", f"Ct {ref.get('Ct', float('nan')):.2e}"],
                           ["pressure / friction", f"{ref.get('R_pressure', float('nan')):.2f} / "
                                                    f"{ref.get('R_viscous', float('nan')):.2f} N",
                            "integrated on the wetted hull"],
                           ["Cf (hull)", f"{ref.get('Cf', float('nan')):.5f}",
                            f"{(ref.get('Cf', float('nan')) / ittc - 1) * 100:+.0f}% against ITTC-57"],
                           ["Rt spread, last third", f"{settled:.0%}", "a run that swings is not a number"],
                           ["wave amplitude", f"{ref.get('wave_amplitude', float('nan')) * 100:.1f} cm",
                            f"on a {hull.L:g} m model"],
                           ["cells", f"{int(ref.get('cells', 0)):,}", "checkMesh OK"],
                           ["hull Cp range", f"[{np.nanmin(ref['hull_cp']):.2f}, {np.nanmax(ref['hull_cp']):.2f}]",
                            "dynamic pressure over 0.5 rho U^2"],
                           ["dynamic head q", f"{q:.0f} Pa", "0.5 rho U^2"]]},
        "figures": [figs["history"], figs["components"]],
        "decision": "REJECT" if settled > SETTLED_MAX else "REVIEW"})

    sections.append({
        "title": "The hull fields (last written time)",
        "text": ("Cp against the hydrostatic head and Cf on the wetted hull, as a towing tank reads them. These are the "
                 "pictures the surrogate has to reproduce; the free-surface elevation beside them is what the double "
                 "body cannot give at all."),
        "figures": [figs["cp"], figs["cf"], figs["wave"]]})

    if db_info:
        box = db_info.get("box", [0, 0, 0, 0, 0, 0])
        sections.append({
            "title": "Screening route: written, ready, not run",
            "text": (f"The double-body case ({db_info.get('cells_per_length', 0):g} cells per length, surface level "
                     f"{db_info.get('surface_level')}, {db_info.get('layers', 0)} prism layers) is written in "
                     f"double-body-case/: steady RANS around the hull mirrored at the waterline -- no free surface, so "
                     f"no wave resistance, but minutes per point instead of hours. Checks before running it said: "
                     f"{list(db_check) or 'nothing'}."),
            "table": {"columns": ["quantity", "value"],
                      "rows": [["reference area", f"{db_info.get('ref_area', float('nan')):.4f} m2"],
                               ["domain", f"{box[1] - box[0]:.2f} x {box[3] - box[2]:.2f} x {box[5] - box[4]:.2f} m"],
                               ["background cell", f"{db_info.get('background_cell', float('nan')):.4f} m"],
                               ["Reynolds", f"{db_info.get('Re', float('nan')):.3g}"],
                               ["layers", f"{db_info.get('layers', 0)}"]]}})

    if doe:
        sections.append({
            "title": "Design of experiments for the surrogate",
            "text": (f"{len(doe)} maximin points over the family, none of them on the Wigley corner: the validation case "
                     f"has to stay outside the space the surrogate is trained on. Each point is one double-body case, "
                     f"about {min(p.get('minutes_estimate', 0) for p in doe):g} minutes each."),
            "table": {"columns": ["L/B", "B/T", "Cb", "Fr", "U [m/s]", "Re", "estimated time"],
                      "rows": [[f"{p['L_B']:.2f}", f"{p['B_T']:.2f}", f"{p['cb']:.3f}", f"{p['Fr']:.3f}",
                                f"{p['speed_m_s']:.3f}", f"{p['Re']:.2e}", f"~{p['minutes_estimate']:g} min"]
                               for p in doe]}})

    checks = parecer.get("checks") or []
    sections.append({
        "title": "The parecer: what the verification layer supports",
        "text": (f"Status: {status}. " + str(parecer.get("render", parecer.get("reason", "")))[:1500]),
        "table": {"columns": ["check", "value", "limit", "verdict", "what it measured"],
                  "rows": [[c.get("check_id", ""), _fmt(c.get("value")), _fmt(c.get("threshold")),
                            {True: "pass", False: "FAIL", None: "not run"}[c.get("passed")], c.get("message", "")]
                           for c in checks]},
        "decision": "APPROVED" if status == "VALIDATED" else ("REVIEW" if status == "REVIEW REQUIRED" else "REJECT")})

    sections.append({
        "title": "The 3-D view",
        "text": ("The studio scene of this run: the hull with Cp and Cf as vertex fields, and the free-surface "
                 "elevation as a surface above it (exaggerated). The same file opens in the browser viewer and in "
                 "Blender."),
        "html": f'<iframe src="{threed}" style="width:100%;height:640px;border:1px solid #e4e3df;border-radius:6px" '
                f'title="3-D view"></iframe>'})

    sections.append({
        "title": "Next steps",
        "text": "In the order that unblocks the most, with the reason each one is needed:",
        "table": {"columns": ["#", "step", "why", "how", "cost"],
                  "rows": [["1", "settle the reference case", "Rt still swings; every number downstream inherits it",
                            "a damping zone at the outlet (ShipResistance(damping=...)) or a tank long enough for the "
                            "seiche to decay, run to 60-100 s of physical time", "2-4 h on 8 cores"],
                           ["2", "run the screening campaign", "it is the training set: minutes per point, and it "
                                                               "gives Cp, Cf and the form factor",
                            "one double-body case per point of the plan above",
                            f"~{sum(p.get('minutes_estimate', 0) for p in doe):.0f} min for {len(doe)} points"],
                           ["3", "train the surrogate and check it", "the 1.5% claim is a statement about an unseen "
                                                                     "hull, which needs a training set and a held-out "
                                                                     "reference point",
                            "campaign + build_dataset + benchmark, then parecer_of_surrogate", "minutes"],
                           ["4", "quote the number only with the parecer", "the verification layer is what turns a plot "
                                                                          "into evidence; it is already wired",
                            "ValidationDossier on the surrogate case", "seconds"]]}})
    return sections


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "pass" if v else "fail"
    if isinstance(v, (int, float)):
        return f"{v:.4g}"
    return "" if v is None else str(v)
