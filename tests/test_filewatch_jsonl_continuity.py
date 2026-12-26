"""JSONL file-tail continuity using only opaque record identities."""
from __future__ import annotations

import pytest

from pinneapple_systems.digital_twin.io.stream import FileWatchStream


def _filewatch(path, monkeypatch):
    stream = FileWatchStream(str(path), "opaque", [])
    received = []
    monkeypatch.setattr(stream, "_emit_row", received.append)
    return stream, received


def _append(path, data):
    with path.open("ab") as output:
        output.write(data)


def test_completed_partial_record_is_retried_once(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    first = b'{"id":"complete"}\n'
    path.write_bytes(first + b'{"id":"part')
    stream, received = _filewatch(path, monkeypatch)

    stream._poll_jsonl()
    assert received == [{"id": "complete"}]
    assert stream._last_pos == len(first)
    stream._poll_jsonl()
    assert received == [{"id": "complete"}]

    _append(path, b'ial"}\n{"id":"following"}\n')
    stream._poll_jsonl()
    assert received == [{"id": "complete"}, {"id": "partial"}, {"id": "following"}]
    assert stream._last_pos == path.stat().st_size
    stream._poll_jsonl()
    assert len(received) == 3


def test_split_utf8_and_crlf_preserve_byte_offsets(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    first = '{"id":"é"}\r\n'.encode()
    path.write_bytes(first + b'{"id":"caf\xc3')
    stream, received = _filewatch(path, monkeypatch)

    stream._poll_jsonl()
    assert received == [{"id": "é"}]
    assert stream._last_pos == len(first)
    _append(path, b'\xa9"}\r\n{"id":"next"}\r\n')
    stream._poll_jsonl()
    assert received == [{"id": "é"}, {"id": "café"}, {"id": "next"}]
    assert stream._last_pos == path.stat().st_size


def test_complete_malformed_and_valid_unterminated_rows_keep_prior_behavior(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"id":"first"}\r\nnot JSON\r\n\r\n{"id":"last"}')
    stream, received = _filewatch(path, monkeypatch)

    stream._poll_jsonl()
    assert received == [{"id": "first"}, {"id": "last"}]
    assert stream._last_pos == path.stat().st_size
    _append(path, b'\r\n{"id":"later"}\r\n')
    stream._poll_jsonl()
    assert received == [{"id": "first"}, {"id": "last"}, {"id": "later"}]


def test_complete_invalid_utf8_is_not_silently_skipped(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    first = b'{"id":"first"}\n'
    path.write_bytes(first + b'{"id":"\xff"}\n')
    stream, received = _filewatch(path, monkeypatch)

    with pytest.raises(UnicodeDecodeError):
        stream._poll_jsonl()
    assert received == [{"id": "first"}]
    assert stream._last_pos == len(first)
    with pytest.raises(UnicodeDecodeError):
        stream._poll_jsonl()
    assert received == [{"id": "first"}]



def test_lone_cr_records_and_split_crlf_keep_prior_behavior(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"id":"one"}\r{"id":"two"}\r')
    stream, received = _filewatch(path, monkeypatch)
    stream._poll_jsonl()
    assert received == [{"id": "one"}, {"id": "two"}]
    assert stream._last_pos == path.stat().st_size
    _append(path, b'\n{"id":"three"}\r\n')
    stream._poll_jsonl()
    assert received == [{"id": "one"}, {"id": "two"}, {"id": "three"}]
    assert stream._last_pos == path.stat().st_size
