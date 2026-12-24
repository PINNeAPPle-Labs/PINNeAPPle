import base64
import gzip
import json
import zipfile
from pathlib import Path

import pytest

from pinneapple_design.cad_project import _read, build_project


def fixture():
    return dict(
        version=1,
        name="Sample",
        color={},
        mtime=0,
        scenes={"Pair": [["Block", 0, 0, 0], ["Block", 5, 0, 0]]},
        parts={
            "Block": dict(
                scale=2,
                spec=dict(
                    parameters={},
                    constraints=[],
                    components=[dict(id="Base1", body=[0, 0, 0, 1, 2, 3], cuts=[])],
                ),
            )
        },
        step={"Pair": [2, 9, 6, 2]},
    )


def encode(tmp_path, cfg):
    path = tmp_path / "input.ppcad"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("project.json", json.dumps(cfg))
        z.writestr("viewer.html", b"__DATA__")
    return path


def test_rebuild(tmp_path):
    pytest.importorskip("cadquery")
    cfg = fixture()
    result = build_project(encode(tmp_path, cfg), tmp_path, usdz=False)
    assert result["identical"] is None
    data = json.loads(gzip.decompress(base64.b64decode(Path(result["viewer"]).read_bytes())))
    assert data["scenes"] == cfg["scenes"]
    with zipfile.ZipFile(result["archive"]) as z:
        assert z.read("GLB/Pair.glb")[:4] == b"glTF"
        assert b"ISO-10303-21" in z.read("STEP/Pair.step")
        assert b"Pair,2,9.0,6.0,2.0,True" in z.read("Conjuntos.csv")


@pytest.mark.parametrize("bad", ["../outside", "/tmp/abs", "a.b", ""])
def test_invalid_name(tmp_path, bad):
    with pytest.raises(ValueError):
        _read(encode(tmp_path, dict(fixture(), name=bad)))


def test_unknown_instance(tmp_path):
    cfg = fixture()
    cfg["scenes"]["Pair"][0][0] = "Unknown"
    with pytest.raises(ValueError, match="placement"):
        _read(encode(tmp_path, cfg))


def test_interference(tmp_path):
    pytest.importorskip("cadquery")
    cfg = fixture()
    cfg["scenes"]["Pair"][1][1] = 3
    cfg["step"]["Pair"][1] = 7
    with pytest.raises(ValueError, match="Interference"):
        build_project(encode(tmp_path, cfg), tmp_path, usdz=False)
