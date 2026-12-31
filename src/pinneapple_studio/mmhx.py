"""Separate Hannover-inspired study, with no synthetic-to-experimental scoring."""
import json
import os
import re
from pathlib import Path

from fastapi import HTTPException, Query
from fastapi.responses import HTMLResponse

from . import pcv332


def plan(request: dict) -> dict:
    from pinneapple_systems.digital_twin.mmhx import simulate

    text, mode = pcv332.read_request(request)
    try:
        if mode == "local":
            match = re.fullmatch(
                r"\s*(?:aleta|espessura)\s*(?:de\s*)?(0[.,][246])\s*mm\s*[,;]\s*"
                r"h\s*=?\s*(\d+(?:[.,]\d+)?)\s*w/m[²2]k\s*", text.lower())
            if not match:
                raise ValueError("Unknown clause")
            spec = dict(thickness_mm=float(match[1].replace(",", ".")),
                        h=float(match[2].replace(",", ".")))
        else:
            spec = json.loads(pcv332.complete(
                "Return JSON with exactly thickness_mm (0.2,0.4,0.6) and h (10..500 W/m2K). "
                "For missing inputs return {}. " + text))
        if not isinstance(spec, dict) or set(spec) != {"thickness_mm", "h"}:
            raise ValueError("Unexpected keys")
        return simulate(**spec)["inputs"]
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "Exemplo: aleta 0,2 mm, h 100 W/m²K. Use 0,2, 0,4 ou 0,6 mm e h de 10 a 500.") from exc


def replay(thickness_mm: float = Query(.2), h: float = Query(100, ge=10, le=500)) -> HTMLResponse:
    from pinneapple_systems.digital_twin.mmhx import simulate

    if thickness_mm not in (.2, .4, .6):
        raise HTTPException(422, "Espessura fora da grade.")
    payload = dict(selected=thickness_mm, cases=[simulate(t, h) for t in (.2, .4, .6)])
    from pinneapple_systems.digital_twin.mmhx_cht import energy

    folder = os.environ.get("PINNEAPPLE_MMHX_RESULTS")
    if folder:
        file = Path(folder) / "benchmark.json"
        if file.is_file():
            payload["benchmark"] = json.loads(file.read_text(encoding="utf8"))
    # The standalone report needs the slices only; leave cached 3-D fields intact.
    for case in payload["cases"]:
        case["thermal"] = []
        for k in (16, 320):
            result = energy(case["flow"], k)
            result["theta"] = result["theta"].tolist()
            case["thermal"].append(result)
        case["flow"] = {k: v for k, v in case["flow"].items() if k not in ("velocity_xyz", "solid")}
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    return pcv332.study_page(page.replace("__MMHX__", json.dumps(payload, allow_nan=False).replace("<", r"\u003c")))
