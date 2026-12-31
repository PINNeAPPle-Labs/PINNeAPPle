"""Studio equipment catalog. Only registered simulation handlers are exposed."""
import json
import re
from pathlib import Path

from fastapi import HTTPException, Query
from fastapi.responses import HTMLResponse

from . import pcv332


def hx101(hot_c: float = Query(85), cold_c: float = Query(20),
          hot_kg_s: float = Query(1), cold_kg_s: float = Query(1.5),
          loss_pct: float = Query(30)) -> HTMLResponse:
    from pinneapple_systems.digital_twin.hx101 import simulate

    try:
        study = simulate(hot_c=hot_c, cold_c=cold_c, hot_kg_s=hot_kg_s,
                         cold_kg_s=cold_kg_s, loss_pct=loss_pct)
    except ValueError as exc:
        raise HTTPException(422, "Parâmetros térmicos inválidos.") from exc
    page = Path(__file__).with_name("hx101.html").read_text(encoding="utf8")
    return pcv332.study_page(page.replace("__HX__", json.dumps(study, allow_nan=False)))


def _thermal_inputs(text):
    fields = {"quente": ("hot_c", "°c"), "fria": ("cold_c", "°c"),
              "vazão quente": ("hot_kg_s", "kg/s"), "vazão fria": ("cold_kg_s", "kg/s"),
              "perda de ua": ("loss_pct", "%"), "incrustação": ("loss_pct", "%")}
    result = {}
    for part in re.split(r"[,;](?!\d)|\s+e\s+", text.lower().strip().rstrip(".")):
        m = re.fullmatch(r"\s*([a-zçã]+(?: [a-zçã]+)*?)\s*(?: a |:|=)?\s*(\d+(?:[.,]\d+)?)\s*(°c|c|%|kg/s)\s*", part)
        if not m or m[1] not in fields:
            raise ValueError("Unknown clause")
        name, unit = fields[m[1]]
        if name in result or unit.lstrip("°") != m[3].lstrip("°"):
            raise ValueError("Duplicate input or unit mismatch")
        result[name] = float(m[2].replace(",", "."))
    return result


def thermal_plan(request: dict) -> dict:
    from pinneapple_systems.digital_twin.hx101 import simulate

    text, mode = pcv332.read_request(request)
    try:
        if mode == "local":
            params = _thermal_inputs(text)
        else:
            params = json.loads(pcv332.complete(
                "Return a JSON object with only explicit inputs for HX-101. Keys hot_c, cold_c "
                "(degrees C), hot_kg_s, cold_kg_s (kg/s), loss_pct (UA loss percent). " + text
            ))
        if not isinstance(params, dict) or not params:
            raise ValueError("No inputs")
        return simulate(**params)["inputs"]
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "Use entradas de 1 a 95 °C, quente acima da fria, vazões de "
                            "0,1 a 10 kg/s e perda de UA de 0 a 90%. Confira as unidades.") from exc


STUDIES = {
    "pcv332": ("PCV-332 · Separador", "Válvula travada em 52%, gás +18%, líquidos +30%",
               pcv332.replay, pcv332.plan),
    "hx101": ("HX-101 · Trocador", "Quente 85 °C, fria 20 °C, vazão quente 1 kg/s, "
              "vazão fria 1,5 kg/s, perda de UA 30%", hx101, thermal_plan),
}


def catalog() -> dict:
    return {**pcv332.options(), "studies": [
        {"id": key, "name": study[0], "example": study[1]} for key, study in STUDIES.items()
    ]}


def register(router):
    router.add_api_route("/equipment", catalog, methods=["GET"])
    router.add_api_route("/pcv332/options", pcv332.options, methods=["GET"])
    for key, (_, _, replay, plan) in STUDIES.items():
        router.add_api_route("/" + key, replay, methods=["GET"], response_class=HTMLResponse)
        router.add_api_route("/" + key + "/plan", plan, methods=["POST"])
