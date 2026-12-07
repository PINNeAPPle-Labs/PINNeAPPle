import json
import pytest
from pinneapple_data.digital_thread import DigitalThread, ThreadNode


def test_lineage(tmp_path):
    graph = DigitalThread()
    artifact = tmp_path / "artifact"
    artifact.write_bytes(b"geometry")
    root = graph.record_file("geometry", "cad", artifact)
    mesh = graph.record_file("mesh", "mesh", artifact, parents=[root])
    run = graph.record_file("simulation", "run", artifact, parents=[mesh])
    assert set(graph.ancestors(run)) == {root, mesh}
    assert set(graph.descendants(root)) == {mesh, run}
    path = tmp_path / "thread.json"
    graph.save(path)
    restored = DigitalThread.load(path)
    assert restored.ancestors(run) == graph.ancestors(run)
    assert restored.verify_file(root, artifact)
    artifact.write_bytes(b"changed")
    assert not restored.verify_file(root, artifact)
    raw = json.loads(path.read_text())
    raw["nodes"][0]["node"]["name"] = "tampered"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        DigitalThread.load(path)


def test_unknown_parent():
    graph = DigitalThread()
    with pytest.raises(ValueError, match="unknown parent"):
        graph.add(ThreadNode(stage="dataset", name="data",
                             artifact_hash="sha256:" + "a"*64, parents=("missing",)))
