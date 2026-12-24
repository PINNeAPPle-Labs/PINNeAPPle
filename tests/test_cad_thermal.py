import json
import shutil

import pytest

from pinneapple_design.cad_studio import local, resolve


def test_periodic_loft():
    pytest.importorskip("cadquery")
    from pinneapple_design.cad_worker import cq_body

    s = local("loft 40 x 24 x 110 mm @ 35")
    tilted = cq_body(resolve(s)[0][1])
    s["parameters"]["angle"] = 0
    straight = cq_body(resolve(s)[0][1])
    assert tilted.isValid() and straight.isValid()
    assert tilted.Volume() == pytest.approx(straight.Volume(), rel=1.0e-6)
    assert tilted.BoundingBox().xlen > straight.BoundingBox().xlen


def test_bad_profile():
    spec = local("loft 40 x 24 x 110 mm")
    profile = spec["components"][0]["body"]["loft"][0]
    profile[-1] = profile[0]
    with pytest.raises(ValueError, match="Repeated"):
        resolve(spec)


def test_transform():
    pytest.importorskip("cadquery")
    from pinneapple_design.cad_worker import cq_body

    s = local("bloco 10 x 20 x 30 mm")
    s["components"][0]["body"] = {
        "primitive": [0, 0, 0, 30, 10, 20],
        "rotate": [90, 0, 0],
        "translate": [2, 3, 4],
    }
    box = cq_body(resolve(s)[0][1])
    assert box.Volume() == pytest.approx(6000)
    assert box.BoundingBox().ylen == pytest.approx(30)


def test_assembly_rejected(tmp_path):
    cq = pytest.importorskip("cadquery")
    pytest.importorskip("meshio")
    from pinneapple_design.cad_step import conduct

    source = tmp_path / "parts.step"
    cq.exporters.export(
        cq.Compound.makeCompound(
            [cq.Solid.makeBox(2, 2, 2), cq.Solid.makeBox(2, 2, 2, cq.Vector(5, 5, 5))]
        ),
        str(source),
    )
    with pytest.raises(ValueError, match="contacts"):
        conduct(tmp_path / "out", source)
    assert not json.loads((tmp_path / "out/report.json").read_text())["admitted"]


@pytest.mark.skipif(
    not all(shutil.which(c) for c in ("ccx", "gmsh")), reason="Gmsh and ccx required"
)
def test_step_conduction(tmp_path):
    cq = pytest.importorskip("cadquery")
    pytest.importorskip("meshio")
    from pinneapple_design.cad_step import conduct

    source = tmp_path / "bar.step"
    cq.exporters.export(cq.Solid.makeBox(100, 10, 10), str(source))
    result = conduct(tmp_path / "out", source)
    assert result["admitted"]
    assert result["solution"]["heat_W"] == pytest.approx(0.8, rel=0.001)


@pytest.mark.skipif(
    not all(
        shutil.which(c) for c in ("ccx", "blockMesh", "checkMesh", "icoFoam", "scalarTransportFoam")
    ),
    reason="OpenFOAM and ccx required",
)
def test_coupled_energy(tmp_path):
    from pinneapple_design.cad_thermal import coupled

    r = coupled(tmp_path / "case")
    assert r["admitted"] and len(r["history"]) >= 2
    assert r["history"][-1]["energy_error"] < 0.001
