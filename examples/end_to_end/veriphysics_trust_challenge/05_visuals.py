"""Stage 5: the figures and the 3-D stills, all drawn from the numbers the checks measured.

    python examples/end_to_end/veriphysics_trust_challenge/05_visuals.py [--no-3d]

Two families of picture:

* the **2-D figures** (:mod:`vp_trust.figures`): the design plan, the parity of the two models against the reference,
  the error bars on the held-out sweep, the speed on the symmetry plane with its error map, the vorticity in the wake,
  the continuity residual, the check matrix, the fault-detection curves and the domain map;
* the **3-D stills** (:mod:`vp_trust.viz3d`): the body with its predicted skin pressure and the streamlines integrated
  through the predicted velocity, rendered with Blender Cycles on the house stage, from the same camera for every
  model, plus the split-screen the film asks the question with.

``--no-3d`` skips Blender (the figures are still written), which is what the tests use.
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
from vp_trust import config, figures, models, render3d, volume  # noqa: E402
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


def _font(size: int) -> ImageFont.FreeTypeFont:
    for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _label(img: Image.Image, text: str, color: tuple[int, int, int], sub: str = "") -> Image.Image:
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 74], fill=(10, 13, 17))
    d.text((28, 20), text, font=_font(30), fill=color)
    if sub:
        d.text((28, 54), sub, font=_font(17), fill=(139, 148, 158))
    return img


def split_screen(a: str, b: str, out: str, *, label_a: str = "MODEL A", label_b: str = "MODEL B",
                 sub: str = "") -> str:
    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    h = min(ia.height, ib.height)
    ia = ia.resize((int(ia.width * h / ia.height), h))
    ib = ib.resize((int(ib.width * h / ib.height), h))
    gap = 6
    canvas = Image.new("RGB", (ia.width + ib.width + gap, h + 74), (10, 13, 17))
    canvas.paste(_label(ia, label_a, (0, 129, 190), sub), (0, 74))
    canvas.paste(_label(ib, label_b, (162, 58, 0), sub), (ia.width + gap, 74))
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
            name = "reference" if key == "reference" else f"model {key}"
            paths = [render3d.body(case, os.path.join(stills, f"{key}_cp.png"), size=big, clim=cp_clim, title=name),
                     render3d.wake(case, os.path.join(stills, f"{key}_wake.png"), size=big, scale=vort_scale,
                                   title=name)]
            if key != "C":                      # C has no reference to be right or wrong against
                paths.append(render3d.flow(case, os.path.join(stills, f"{key}_flow.png"), size=big,
                                           speed_range=speed_range, title=name))
            out["stills"] += paths
            print("rendered", key, flush=True)
        err_scale = max(float(np.nanpercentile(np.abs(volume.speed(c.U) - sp_ref), 98))
                        for c in (cases["A"], cases["B"])) or 1.0
        for key, case in (("A", cases["A"]), ("B", cases["B"])):
            out["stills"].append(render3d.error_map(case, refs["ref"], os.path.join(stills, f"{key}_error.png"),
                                                    size=big, scale=err_scale, title=f"model {key}"))
        out["figures"].append(split_screen(os.path.join(stills, "A_cp.png"), os.path.join(stills, "B_cp.png"),
                                           os.path.join(config.FIGURES, "comparison_AB.png"),
                                           sub="same geometry, same conditions, same camera"))
        out["figures"].append(split_screen(os.path.join(stills, "A_flow.png"), os.path.join(stills, "B_flow.png"),
                                           os.path.join(config.FIGURES, "comparison_AB_flow.png"),
                                           sub="streamlines integrated through each model's own velocity"))

    with open(os.path.join(config.RESULTS, "figures.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("written to", config.FIGURES)
    return 0


def _designs():
    from vp_trust import campaign
    return campaign.designs()


if __name__ == "__main__":
    raise SystemExit(main())
