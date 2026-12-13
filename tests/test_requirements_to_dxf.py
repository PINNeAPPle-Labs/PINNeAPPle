import json
import pytest
from pinneapple_llm.requirements_to_dxf import generate_dxf, parse_output, sample_ranges

def test_sampling():
    a = sample_ranges({"width":[10,20]},10,42)
    assert a == sample_ranges({"width":[10,20]},10,42)
    assert len({int(x["width"]) for x in a}) == 10

def test_parser():
    assert parse_output('```json\n{"units":"mm"}\n```') == {"units":"mm"}
    with pytest.raises(ValueError):
        parse_output("import os")

def test_pipeline(tmp_path):
    pytest.importorskip("ezdxf")
    def fake(prompt, **kwargs):
        w = json.loads(prompt)["parameters_mm_or_declared"]["width"]
        return json.dumps({"units":"mm","entities":[{"type":"LWPOLYLINE",
            "points":[[0,0],[w,0],[w,5],[0,5]],"closed":True}]})
    rows = generate_dxf(requirements="rectangle",api_key="fake",base_url="https://example.invalid",
        model="mock",ranges={"width":[10,20]},n_geometries=3,output_dir=tmp_path,
        expected_bbox=lambda p:(p["width"],5),transport=fake)
    assert len(rows)==3
    assert all(r["quality"]["decision"]=="INCOMPLETE" for r in rows)
    assert all(r["quality"]["coverage"]<1 for r in rows)

def test_bad_output(tmp_path):
    pytest.importorskip("ezdxf")
    rows = generate_dxf(requirements="test",api_key="fake",base_url="https://example.invalid",
        model="mock",output_dir=tmp_path,transport=lambda *a,**k:"not JSON")
    assert rows[0]["decision"]=="ERROR"
