import json
from unittest.mock import patch

import pytest

from pinneapple_design import cad_studio as studio


def test_parametric_stack():
    spec = studio.local("bloco 10 x 10 x 5 mm")
    spec["components"].append(dict(id="top", body=[5, 5, "height", 3, 4], cuts=[]))
    spec["constraints"] = [
        ["coaxial", "bloco", "top"],
        ["stack", "bloco", "top"],
        ["equal", "width", "length"],
    ]
    spec["parameters"]["height"] = 12
    assert studio.resolve(spec)[1][1][2] == 12
    spec["components"][1]["body"][2] = 7
    with pytest.raises(ValueError, match="Unsatisfied"):
        studio.resolve(spec)


@pytest.mark.parametrize("v", [float("nan"), True, "eval(input())", 1.0e20, -3])
def test_invalid_dimension(v):
    spec = studio.local("tubo 30 x 20 x 100")
    spec["parameters"]["outer"] = v
    with pytest.raises(ValueError):
        studio.resolve(spec)


def test_missing_providers(tmp_path):
    with patch.dict("os.environ", {}, clear=True):
        result = studio.benchmark(tmp_path / "matrix")
    assert result["planned"] == 50 and result["attempted"] == 0


def test_repair(tmp_path, monkeypatch):
    pytest.importorskip("cadquery")
    monkeypatch.setenv("PINNEAPPLE_ASTRA_MODEL", "test")
    bad = studio.local("tubo 10 x 24 x 100")
    good = studio.local("tubo 30 x 24 x 100")
    with patch.object(studio, "request_json", side_effect=[bad, good]) as fake:
        out = studio.generate(
            tmp_path / "trial", "Tube OD 30 ID 24 length 100", "astra", render=False
        )
    assert out["ok"] and len(out["attempts"]) == 2
    assert "Repair:" in fake.call_args.args[0]
    assert json.loads((tmp_path / "trial/revision0/design.json").read_text()) == bad


def test_interference():
    pytest.importorskip("cadquery")
    from pinneapple_design.cad_worker import inspect_parts

    with pytest.raises(ValueError, match="Interference"):
        inspect_parts([("a", [0, 0, 0, 4, 3], []), ("b", [0, 0, 1, 4, 3], [])])


def test_operator(tmp_path):
    pytest.importorskip("scipy")
    from pinneapple_design.cad_channel import optimize

    out = optimize(tmp_path, 0.1, 0.02)
    assert out["pinn_residual"] < 1e-4
    assert out["heldout_relative_l2"] < 1e-4
    assert out["reference_gap_m"] == out["gap_m"]
