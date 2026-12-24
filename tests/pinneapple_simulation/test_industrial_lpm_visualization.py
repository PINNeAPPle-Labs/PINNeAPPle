"""Render from exact archived evidence, without running or loading a model."""
import hashlib
import json

import numpy as np
import pytest

from examples.industrial_lpm.visualization import load_scene, render_saved_run


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root):
    label = "custom-0000000"
    query = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [0.,0.,1.]])
    target = np.arange(8.).reshape(4,2)
    scales = np.array([10.,2.])
    geometry = {"width": 1.}
    op = {"force": 2.}
    dataset = root/"dataset/designs/data.npz"
    dataset.parent.mkdir(parents=True)
    np.savez_compressed(dataset, query=query, points=query, target=target)
    put(root/"dataset/manifest.json", {"family":{"name":"synthetic", "title":"Test only", "field_names":["a","b"],
        "field_units":["Pa","m"],"field_scale":scales.tolist(),"characteristic_length_m":1.},
        "designs":[{"label":label,"geometry_id":0,"geometry":geometry,"operating":op,"file":"designs/data.npz","sha256":sha(dataset)}]})
    put(root/"model/view.json",{"designs":[{"label":label,"split":"locked"}]})
    put(root/"native_manifest.json",{"cases":{label:{"files":{},"native_dir":"native/"+label}}})
    path=root/"locked_predictions"/(label+".npz")
    path.parent.mkdir()
    np.savez_compressed(path,query_m=query,target=target*scales,prediction=target*scales+np.array([1.,-1.]))
    report=root/"locked_veriphysics.json"
    put(report,{"verdict":"REJECT","locked_case_reports":[{"label":label,"prediction_sha256":sha(path),"checks":[{"status":"failed"}]}]})
    put(root/"model/industrial_veriphysics.json",{"sha256":sha(report),"verdict":"REJECT"})
    return label,query,path


def test_render_exact_fields_and_no_topology(tmp_path):
    label,query,_=fixture(tmp_path)
    scene=load_scene(tmp_path)
    assert scene["query"] == query.tolist()
    assert scene["fields"][0]["error"] == [1.]*4
    assert scene["fields"][1]["error"] == [-1.]*4
    assert scene["mesh_context"]["representation"].startswith("native surface samples")
    report=render_saved_run(tmp_path)
    assert report["label"] == label
    assert report["veriphysics"] == "REJECT" and report["production_approved"] is False
    for name,entry in report["files"].items():
        assert sha(tmp_path/"visualization"/name)==entry["sha256"]
    doc=(tmp_path/"visualization/interactive.html").read_text()
    assert '<script src=' not in doc
    assert 'https://' not in doc
    assert '"error":[-1.0,-1.0,-1.0,-1.0]' in doc


def test_refuses_nonlocked_and_tampering(tmp_path):
    _,_,path=fixture(tmp_path)
    with pytest.raises(ValueError, match="Only locked"):
        load_scene(tmp_path, "not-locked")
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="hash-mismatched"):
        render_saved_run(tmp_path)
    assert json.loads((tmp_path/"visualization/render_status.json").read_text())["state"]=="failed"
