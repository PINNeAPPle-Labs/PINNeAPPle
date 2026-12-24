import json
import zipfile

import pytest

from pinneapple_design import cad_compare, cad_text


@pytest.mark.parametrize("count", [3, 6])
def test_layout(count):
    plan = cad_text.parse_text(
        f"Central flash com {count} módulos em duas fileiras, plataforma de 14 × 6 m elevada a 4,5 m, 15 tubos e 2 tanques de 700 litros"
    )
    assert plan["tank_m3"] == pytest.approx(0.7)
    assert plan["platform"] == [14000, 6000]
    groups, scenes = cad_text.compile_scene(plan)
    positions = [x[1:] for x in scenes["Platform"] if x[0] == "Unit"]
    assert len(set(map(tuple, positions))) == count
    assert all(v[2] == 4500 for v in positions)
    assert len(groups["Bundle0"]["spec"]["components"]) == 15


@pytest.mark.parametrize(
    "prompt",
    [
        "4 módulos em 5 fileiras",
        "flash com 300 tubos",
        "flash sem tanques",
        "4 módulos com plataforma de 1 x 1 m",
        "tubos de fantasia",
    ],
)
def test_invalid(prompt):
    with pytest.raises(ValueError):
        cad_text.compile_scene(cad_text.parse_text(prompt))


@pytest.mark.parametrize("provider", ["astra", "opus"])
def test_provider(provider, monkeypatch):
    def request(task, p, m):
        assert "custom" in task and p == provider and m == "test"
        return cad_text.parse_text("2 tanques")

    def build(path, *args):
        with zipfile.ZipFile(path) as z:
            assert z.read("viewer.html").count(b"__DATA__") == 1
            assert len(json.loads(z.read("project.json"))["scenes"]["Storage"]) == 2
        return {}

    monkeypatch.setattr(cad_text, "request_json", request)
    monkeypatch.setattr(cad_text, "build_project", build)
    assert cad_compare.main(["assemble two tanks", "--provider", provider, "--model", "test"]) == 0


def test_part():
    groups, scenes = cad_text.compile_scene(cad_text.parse_text("Crie um tubo 30 x 24 x 100 mm"))
    assert "Part" in groups and "Model" in scenes
