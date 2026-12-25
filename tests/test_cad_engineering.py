import json
import math
from pathlib import Path

import pytest

from pinneapple_design import cad_engineering as eng
from pinneapple_design.cad_network import component, physics, route, select, validate


def test_plan():
    result = eng.plan(
        "2 vasos, distância de 3,5 m, pressão 200 kPa, vazão 3 m³/h, obstáculo [1000,-20,0,2000,50,2000]"
    )
    assert result["parameters"]["span"] == 3500
    assert result["parameters"]["flow_l_min"] == pytest.approx(50)
    assert result["parameters"]["pressure_bar"] == 2
    assert result["provenance"]["bore"] == "default"
    assert result["parameters"]["obstacles"][0][1] == -20


@pytest.mark.parametrize(
    "text", ["vão 3", "vão 50 m", "vão 3 m, vão 4 m", "vazão -3 L/min", "obstáculo [1,2,3]"]
)
def test_reject(text):
    with pytest.raises(ValueError):
        eng.plan("2 vasos " + text)


def test_no_path():
    with pytest.raises(ValueError):
        route(validate({"obstacles": [[0, -50, 0, 100, 50, 2000]]}))


def test_laminar_oracle():
    p = validate(dict(flow_l_min=1, inlet_c=20))
    m = physics(p, route(p))
    assert m["pressure_loss_pa"] == pytest.approx(128 * 0.001 * 4 / 60000 / (math.pi * 0.05**4))
    assert m["heat_loss_w"] == 0


@pytest.mark.parametrize("provider", ["astra", "opus"])
def test_remote(provider, monkeypatch):
    from pinneapple_design import cad_compare

    monkeypatch.setattr(
        cad_compare,
        "request_json",
        lambda *args: dict(source={}, line={"bore": 36}, sink={"span": 5000}),
    )
    assert eng.plan("2 vessels", provider, "mock")["parameters"]["bore"] == 36


def test_lock():
    chosen, trials = select(validate(dict(bore=60)), True, True)
    assert len(trials) == 1 and chosen["bore"] == 60


@pytest.mark.parametrize("kind", ["reducer", "flange", "plate", "gasket", "pipe", "vessel"])
def test_catalog(kind):
    pytest.importorskip("cadquery")
    part = component(kind, validate({}))
    assert part.isValid() and part.Volume() > 0


def test_document_replay(tmp_path):
    pytest.importorskip("cadquery")
    src = tmp_path / "requirements.md"
    src.write_text("2 vasos, distância 4 m, obstáculo [1500,-200,0,2500,200,2100]", encoding="utf8")
    r = eng.design(source=src, out=tmp_path, optimize=True)
    root = Path(r["directory"])
    assert r["rerouted"] and len(r["trials"]) == 7
    assert r["roundtrip"]["reference"]["solids"] == 8
    assert r["selected"]["metrics"]["length_m"] > 4
    rebuilt = eng.design(
        replay=root / "engineering.json", reference=root / "assembly.step", out=tmp_path
    )
    assert rebuilt["comparison"]["aggregate_match"]
    other = eng.design("loft 40 x 24 x 110 mm @ 35", out=tmp_path, reference=root / "assembly.step")
    assert not other["comparison"]["aggregate_match"]
    assert json.loads((root / "engineering.json").read_text())["units"] == "mm"


@pytest.mark.parametrize("span,bore", [(2000, 25), (4700, 60), (8000, 100)])
def test_independent_annular_volume(span, bore):
    pytest.importorskip("cadquery")
    from pinneapple_design.cad_network import assemble

    p = validate({"span": span, "bore": bore})
    solids = assemble(p, route(p))
    assert solids["line"].Volume() == pytest.approx(
        math.pi * span * ((bore / 2 + 4) ** 2 - (bore / 2) ** 2), rel=1e-6
    )


def test_pdf_empty(tmp_path):
    pdf = pytest.importorskip("pypdf")
    writer = pdf.PdfWriter()
    writer.add_blank_page(width=300, height=300)
    file = tmp_path / "empty.pdf"
    writer.write(file)
    with pytest.raises(ValueError, match="readable"):
        eng.document(file)
