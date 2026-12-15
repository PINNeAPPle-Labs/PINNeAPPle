"""Stage 5: the figures and the 3-D stills, all drawn from the numbers the checks measured.

    python examples/end_to_end/veriphysics_trust_challenge/05_visuals.py [--no-3d]

Two families of picture:

* the **2-D figures** (:mod:`vp_trust.figures`): the design plan, the parity of the two models against the reference,
  the error bars on the held-out sweep, the speed on the symmetry plane with its error map, the vorticity in the wake,
  the continuity residual, the check matrix, the fault-detection curves and the domain map;
* the **3-D stills** (:mod:`vp_trust.render3d`): the body with its predicted skin pressure, the streamlines integrated
  through the predicted velocity and the error section, rendered off screen with VTK from the same camera for every
  model, plus the split-screen the film asks the question with.

``--no-3d`` skips the 3-D pass (the figures are still written), which is what the tests use.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, ROOT]

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from vp_trust import brand, config, figures, models, render3d, volume  # noqa: E402
from vp_trust.checks import continuity_residual  # noqa: E402


def _cases() -> tuple[dict, dict, dict, dict]:
    ds = models.build_dataset()
    with open(os.path.join(config.RESULTS, "models.json")) as f:
        mj = json.load(f)
    with open(os.path.join(config.RESULTS, "scenarios.json")) as f:
        scen = json.load(f)
    with open(os.path.join(config.RESULTS, "faults.json")) as f:
        faults = json.load(f)
    pipeline = {k: models.load_pipeline(k) for k in ("A", "B")}
    cases = {}
    for key in ("A", "B", "C"):
        params = {k: float(v) for k, v in scen[key]["params"].items()}
        cases[key] = pipeline[scen[key].get("evidence_model") or "A"].query(
            params, rid=key, inside=models.body_mask(ds, params))
    ref = models.reference_case(ds, scen["A"]["design_id"])
    return {"ds": ds, "models": mj, "scenarios": scen, "faults": faults}, cases, {"ref": ref}, scen


def _font(size: int, weight: int = 600) -> ImageFont.FreeTypeFont:
    return brand.pil_font(size, weight)


def split_screen(a: str, b: str, out: str, *, label_a: str = "MODEL A", label_b: str = "MODEL B") -> str:
    """Two answers taken with the same camera, above one label each.

    The header is sized for the film, which shows this figure at roughly a third of its pixels: a 30 px label arrived
    at 10 px on screen, where it is not a label but a smudge. The two names are the only words here -- what the
    pictures are is said by the scene around them.
    """
    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    h = min(ia.height, ib.height)
    ia = ia.resize((int(ia.width * h / ia.height), h), Image.LANCZOS)
    ib = ib.resize((int(ib.width * h / ib.height), h), Image.LANCZOS)
    gap = max(4, h // 320)
    head = int(h * 0.072)
    canvas = Image.new("RGB", (ia.width + ib.width + gap, h + head), brand.INK)
    d = ImageDraw.Draw(canvas)
    f = _font(int(head * 0.50), 800)
    base = head - int(head * 0.26)
    d.text((int(ia.width * 0.030), base), label_a, font=f, fill=brand.rgb(brand.TEAL), anchor="ls")
    d.text((ia.width + gap + int(ib.width * 0.030), base), label_b, font=f, fill=brand.rgb(brand.AMBER), anchor="ls")
    d.rectangle((0, head - max(2, h // 700), canvas.width, head), fill=brand.rgb(brand.LINE))
    canvas.paste(ia, (0, head))
    canvas.paste(ib, (ia.width + gap, head))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    canvas.save(out)
    return out


def stacked_pair(a: str, b: str, out: str, *, label_a: str = "MODEL A", label_b: str = "MODEL B",
                 crop: tuple[float, float] = (0.16, 0.80)) -> str:
    """The same two answers as two strips, one above the other, for the film's panel.

    Side by side this pair is 3.3:1, and in a 1080p frame that is a band 320 px tall where the car is 40 px of grey
    -- a comparison nobody can make. Stacked, each strip keeps the full width of the still and the figure fills the
    panel, so A and B are two pictures of the same size, which is the only way the pair says anything.
    """
    rows = []
    for path, label, color in ((a, label_a, brand.TEAL), (b, label_b, brand.AMBER)):
        im = Image.open(path).convert("RGB")
        y0, y1 = int(im.height * crop[0]), int(im.height * crop[1])
        im = im.crop((0, y0, im.width, y1))
        d = ImageDraw.Draw(im)
        d.text((int(im.width * 0.030), int(im.height * 0.040)), label, font=_font(int(im.height * 0.085), 800),
               fill=brand.rgb(color), anchor="la")
        rows.append(im)
    gap = max(3, rows[0].height // 140)
    canvas = Image.new("RGB", (rows[0].width, rows[0].height * 2 + gap), brand.rgb(brand.LINE))
    canvas.paste(rows[0], (0, 0))
    canvas.paste(rows[1], (0, rows[0].height + gap))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    canvas.save(out)
    return out


def main() -> int:
    three_d = "--no-3d" not in sys.argv
    payload, cases, refs, scen = _cases()
    lat = volume.lattice()
    out: dict[str, list[str]] = {"figures": [], "stills": []}

    out["figures"].append(figures.design_plan(payload["models"], {c["id"]: c for c in _designs()}, scen))
    out["figures"].append(figures.parity(payload["models"]))
    out["figures"].append(figures.error_bars(payload["models"]))
    out["figures"].append(figures.field_panels(
        lat, [("Reference (OpenFOAM)", refs["ref"]), ("Model A", cases["A"]), ("Model B", cases["B"])],
        name="speed_midplane.png", unit="m/s",
        title="Speed on the symmetry plane at the same design: reference, model A, model B"))
    out["figures"].append(figures.wake_panels(
        lat, [("Reference", refs["ref"]), ("Model A", cases["A"]), ("Model B", cases["B"])],
        title="Streamwise vorticity a quarter of a length behind the body"))
    rows = [("Reference", continuity_residual(lat, refs["ref"].U, refs["ref"].inside), refs["ref"]),
            ("Model A", continuity_residual(lat, cases["A"].U, cases["A"].inside), cases["A"]),
            ("Model B", continuity_residual(lat, cases["B"].U, cases["B"].inside), cases["B"])]
    out["figures"].append(figures.residual_panels(lat, rows))
    out["figures"].append(figures.checks_heatmap(scen))
    out["figures"].append(figures.checks_matrix_film(scen))   # the same battery, cut for the film: required checks only
    out["figures"].append(figures.domain_film(payload["models"], scen))
    out["figures"].append(figures.fault_curves(payload["faults"]))
    out["figures"].append(figures.domain_map(payload["models"], scen))
    print("figures:", len(out["figures"]))

    if three_d:
        stills = os.path.join(config.RESULTS, "stills")
        os.makedirs(stills, exist_ok=True)
        big = (3000, 1688)                    # rendered above the frame it is shown at, so the zoom stays sharp
        # one colour scale for every answer: two pictures with two different bars are not a comparison. The scale is
        # the reference's own range, fixed once and reused for A, B and C.
        sp_ref = volume.speed(refs["ref"].U)
        u_inf = float(refs["ref"].params["speed"])
        speed_range = (0.55 * u_inf, 1.02 * u_inf)   # the band that carries the wake, not 0 to U_inf
        om_ref = volume.vorticity(lat, refs["ref"].U)
        vort_scale = float(np.nanpercentile(np.abs(np.asarray(om_ref["wx"], float)), 98)) or 1.0
        cp_clim = (-1.3, 0.9)                 # the surface sits near zero: a wide symmetric range makes a white box
        for key, case in (("reference", refs["ref"]), ("A", cases["A"]), ("B", cases["B"]), ("C", cases["C"])):
            paths = [render3d.body(case, os.path.join(stills, f"{key}_cp.png"), size=big, clim=cp_clim),
                     render3d.wake(case, os.path.join(stills, f"{key}_wake.png"), size=big, scale=vort_scale)]
            if key != "C":                      # C has no reference to be right or wrong against
                paths.append(render3d.flow(case, os.path.join(stills, f"{key}_flow.png"), size=big,
                                           speed_range=speed_range))
            out["stills"] += paths
            print("rendered", key, flush=True)
        err_scale = max(float(np.nanpercentile(np.abs(volume.speed(c.U) - sp_ref), 98))
                        for c in (cases["A"], cases["B"])) or 1.0
        for key, case in (("A", cases["A"]), ("B", cases["B"])):
            out["stills"].append(render3d.error_map(case, refs["ref"], os.path.join(stills, f"{key}_error.png"),
                                                    size=big, scale=err_scale))
        out["figures"].append(split_screen(os.path.join(stills, "A_cp.png"), os.path.join(stills, "B_cp.png"),
                                           os.path.join(config.FIGURES, "comparison_AB.png")))
        out["figures"].append(stacked_pair(os.path.join(stills, "A_flow.png"), os.path.join(stills, "B_flow.png"),
                                           os.path.join(config.FIGURES, "comparison_AB_flow.png")))

    with open(os.path.join(config.RESULTS, "figures.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("written to", config.FIGURES)
    return 0


def _designs():
    from vp_trust import campaign
    return campaign.designs()


if __name__ == "__main__":
    raise SystemExit(main())
