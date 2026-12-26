"""Atomic persistence of report metadata without running a campaign."""
import io
import json
import os
from pathlib import Path

import pytest

from pinneapple_neural.auto_surrogate import Result


@pytest.mark.parametrize("existing", [False, True])
def test_interrupted_write_preserves_last_report(tmp_path, monkeypatch, existing):
    path = tmp_path / "report.json"
    old = b'{"previous": true}\n'
    if existing:
        path.write_bytes(old)
    original_open = io.open

    class InterruptedWriter:
        def __init__(self, stream):
            self.stream = stream

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def write(self, text):
            self.stream.write(text[:1])
            self.stream.flush()
            raise OSError("simulated interrupted write")

    def interrupted_open(file, mode="r", *args, **kwargs):
        stream = original_open(file, mode, *args, **kwargs)
        return InterruptedWriter(stream) if mode.startswith("w") else stream

    with monkeypatch.context() as patch:
        patch.setattr(io, "open", interrupted_open)
        with pytest.raises(OSError, match="interrupted write"):
            Result(metadata={"dummy": 1}).save_report(path)
    if existing:
        assert path.read_bytes() == old
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert not path.exists()
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("existing", [False, True])
def test_failed_replace_preserves_last_report(tmp_path, monkeypatch, existing):
    path = tmp_path / "report.json"
    old = b'{"previous": true}\n'
    if existing:
        path.write_bytes(old)

    def fail_replace(source, destination):
        assert Path(source).parent == path.parent
        assert Path(source) != path
        assert Path(destination) == path
        assert json.loads(Path(source).read_text(encoding="utf-8"))["metadata"] == {"dummy": 2}
        if existing:
            assert path.read_bytes() == old
        else:
            assert not path.exists()
        raise OSError("simulated replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="replace failure"):
            Result(metadata={"dummy": 2}).save_report(path)
    if existing:
        assert path.read_bytes() == old
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert not path.exists()
        assert not list(tmp_path.iterdir())


def test_serialization_error_preserves_last_report(tmp_path):
    path = tmp_path / "report.json"
    old = b'{"previous": true}\n'
    path.write_bytes(old)
    with pytest.raises(TypeError):
        Result(metadata={("invalid", "key"): 1}).save_report(path)
    assert path.read_bytes() == old
    assert list(tmp_path.iterdir()) == [path]


def test_new_report_then_overwrite_preserves_schema(tmp_path):
    path = tmp_path / "nested" / "report.json"
    result = Result(metadata={"dummy": (1, float("nan"), "é")})
    assert result.save_report(path) == path
    first = json.loads(path.read_text(encoding="utf-8"))
    assert first["metadata"] == {"dummy": [1, None, "é"]}
    assert first["best"] is None
    assert first["trials"] == []
    assert "claim" in first and "budget" in first
    assert "frozen_winner_evaluation" not in first
    evaluation = {"score": 2.0}
    assert result.save_report(path, evaluation=evaluation) == path
    assert json.loads(path.read_text(encoding="utf-8")) == {
        **first, "frozen_winner_evaluation": evaluation,
    }
    assert path.read_bytes().endswith(b"\n")
    assert list(path.parent.iterdir()) == [path]

def test_explicit_evaluation_uses_report_persistence(tmp_path):
    class Dummy:
        def evaluate(self, data):
            return {"score": float(data)}

    path = tmp_path / "evaluation.json"
    result = Result(best_model=Dummy())
    result.save_report(path)
    assert result.evaluate(0.75, report_path=path) == {"score": 0.75}
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["frozen_winner_evaluation"] == {"score": 0.75}
    assert list(tmp_path.iterdir()) == [path]
