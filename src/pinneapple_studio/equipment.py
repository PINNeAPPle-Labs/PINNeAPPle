"""Studio equipment catalog. Only registered simulation handlers are exposed."""
import json
from functools import lru_cache
from importlib.util import find_spec
from tempfile import TemporaryDirectory
import re
from pathlib import Path

from fastapi import HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response

from . import mmhx, pcv332


@lru_cache(maxsize=4)
def _geometry(tubes, diameter_mm, length_m, step, material):
    from pinneapple_systems.digital_twin.hx101 import simulate
    from pinneapple_systems.digital_twin.hx101_cad import export_step, mesh

    model = simulate(tubes=tubes, diameter_mm=diameter_mm, length_m=length_m, material=material)
    if not step:
        return mesh(model)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "HX101.step"
        export_step(model, path)
        return path.read_bytes()


def hx101(hot_c: float = Query(85), cold_c: float = Query(20),
          hot_kg_s: float = Query(1), cold_kg_s: float = Query(1.5),
          loss_pct: float = Query(30), tubes: int = Query(19),
          diameter_mm: float = Query(20), length_m: float = Query(3),
          material: str = Query("inox"), step: bool = Query(False), report: bool = Query(False)) -> Response:
    from pinneapple_systems.digital_twin.hx101 import screen, simulate

    try:
        study = simulate(hot_c=hot_c, cold_c=cold_c, hot_kg_s=hot_kg_s,
                         cold_kg_s=cold_kg_s, loss_pct=loss_pct, tubes=tubes,
                         diameter_mm=diameter_mm, length_m=length_m, material=material)
    except ValueError as exc:
        raise HTTPException(422, "Parâmetros térmicos inválidos.") from exc
    if find_spec("cadquery") is not None:
        geometry = _geometry(tubes, diameter_mm, length_m, step, material)
        if step:
            return Response(geometry, media_type="application/step", headers={
                "Content-Disposition": 'attachment; filename="HX101.step"'})
        study["parts"] = geometry
    elif step:
        raise HTTPException(503, "CadQuery indisponível.")
    from pinneapple_systems.digital_twin.hx101_flow import evaluate

    bore = None
    if "parts" in study:
        bores = [item["bore_mm"] for item in study["parts"] if "bore_mm" in item]
        if len(bores) != tubes or max(bores) - min(bores) > 1e-5:
            raise HTTPException(422, "Geometria incompatível com o modelo de tubos iguais.")
        bore = bores[0]
    study["verification"] = evaluate(study, bore)
    if report:
        return JSONResponse(dict(inputs=study["inputs"], correlation=study["flow"],
                                 verification=study["verification"],
                                 evidence="Synthetic straight tube only. No experimental validation.",
                                 excluded_reference="10.5281/zenodo.22141959: different exchanger geometry"),
                            headers={"Content-Disposition": 'attachment; filename="HX101-report.json"'})
    study["grid"] = screen(study)
    page = Path(__file__).with_name("hx101.html").read_text(encoding="utf8")
    return pcv332.study_page(page.replace("__HX__", json.dumps(study, allow_nan=False)))


def _thermal_inputs(text):
    fields = {"comprimento": ("length_m", "m"), "diâmetro": ("diameter_mm", "mm"),
              "tubos": ("tubes", "un"), "quente": ("hot_c", "°c"), "fria": ("cold_c", "°c"),
              "vazão quente": ("hot_kg_s", "kg/s"), "vazão fria": ("cold_kg_s", "kg/s"),
              "perda de ua": ("loss_pct", "%"), "incrustação": ("loss_pct", "%")}
    result = {}
    for part in re.split(r"[,;](?!\d)|\s+e\s+", text.lower().strip().rstrip(".")):
        material = re.fullmatch(r"\s*(?:material |tubos de )?(inox|aço inox|cobre|titânio|titanio)\s*", part)
        if material:
            if "material" in result:
                raise ValueError("Duplicate material")
            result["material"] = material[1].replace("aço ", "").replace("â", "a")
            continue
        part = re.sub(r"^\s*(?:trocador (?:com |de )?)?(\d+) tubos\s*$", r"tubos \1 un", part)
        m = re.fullmatch(r"\s*([a-zçãâ]+(?: [a-zçãâ]+)*?)\s*(?: a |:|=)?\s*(\d+(?:[.,]\d+)?)\s*(°c|c|%|kg/s|mm|m|un)\s*", part)
        if not m or m[1] not in fields:
            raise ValueError("Unknown clause")
        name, unit = fields[m[1]]
        if name in result or unit.lstrip("°") != m[3].lstrip("°"):
            raise ValueError("Duplicate input or unit mismatch")
        result[name] = int(m[2]) if name == "tubes" else float(m[2].replace(",", "."))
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
                "(degrees C), hot_kg_s, cold_kg_s (kg/s), loss_pct (UA loss percent), "
                "tubes (7,19,37), diameter_mm (12..32), length_m (1..6), material (inox,cobre,titanio). " + text
            ))
        if not isinstance(params, dict) or not params:
            raise ValueError("No inputs")
        params.setdefault("material", "inox")
        return simulate(**params)["inputs"]
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "Use entradas de 1 a 95 °C, quente acima da fria, vazões de "
                            "0,1 a 10 kg/s e perda de UA de 0 a 90%. Use 7, 19 ou 37 tubos, diâmetro de 12 a 32 mm e comprimento de 1 a 6 m.") from exc


STUDIES = {
    "pcv332": ("PCV-332 · Separador", "Válvula travada em 52%, gás +18%, líquidos +30%",
               pcv332.replay, pcv332.plan),
    "hx101": ("HX-101 · Trocador", "19 tubos, inox, diâmetro 20 mm, comprimento 3 m, quente 85 °C, fria 20 °C, "
              "vazão fria 1,5 kg/s, perda de UA 30%", hx101, thermal_plan),
    "mmhx": ("MMHX · Hannover (sintético)", "Aleta 0,2 mm, h 100 W/m²K", mmhx.replay, mmhx.plan),
}


def catalog() -> dict:
    return {**pcv332.options(), "studies": [
        {"id": key, "name": study[0], "example": study[1],
         "step": key == "hx101" and find_spec("cadquery") is not None} for key, study in STUDIES.items()
    ]}


def register(router):
    router.add_api_route("/equipment", catalog, methods=["GET"])
    router.add_api_route("/pcv332/options", pcv332.options, methods=["GET"])
    for key, (_, _, replay, plan) in STUDIES.items():
        router.add_api_route("/" + key, replay, methods=["GET"], response_class=HTMLResponse)
        router.add_api_route("/" + key + "/plan", plan, methods=["POST"])
