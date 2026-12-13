import pytest
from pinneapple_llm.cad_solid import parse_python, build_step

def test_python_literal():
    assert parse_python("recipe = {'op':'box','size':[1,2,3]}")["op"]=="box"
    with pytest.raises(ValueError):
        parse_python("recipe = open('secret')")
    with pytest.raises(ValueError):
        parse_python("import os")

def test_step(tmp_path):
    pytest.importorskip("cadquery")
    report=build_step({"op":"box","size":[10,20,30]},tmp_path/"box.step")
    assert report["decision"]=="INCOMPLETE"
    assert (tmp_path/"box.step").exists()

def test_planar(tmp_path):
    pytest.importorskip("ezdxf")
    pytest.importorskip("shapely",minversion="2.1")
    from pinneapple_llm.requirements_to_dxf import build_dxf,evaluate
    p=tmp_path/"plate.dxf"
    build_dxf({"units":"mm","entities":[{"type":"LWPOLYLINE","points":[[0,0],[10,0],[10,20],[0,20]],"closed":True}]}).saveas(p)
    r=evaluate(p,(10,20),reference=p,constraints={"area":(199,201)})
    assert r["decision"]=="PASS"
    assert p.with_suffix(".mesh.json").exists()
    assert evaluate(p,(10,20),reference=p,constraints={"area":(0,1)})["decision"]=="REJECT"

def test_open_profile(tmp_path):
    pytest.importorskip("ezdxf")
    pytest.importorskip("shapely",minversion="2.1")
    from pinneapple_llm.requirements_to_dxf import build_dxf,evaluate
    p=tmp_path/"open.dxf"
    build_dxf({"units":"mm","entities":[{"type":"LINE","start":[0,0],"end":[10,0]}]}).saveas(p)
    assert evaluate(p)["decision"]=="REJECT"
