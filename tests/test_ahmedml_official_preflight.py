"""Unit checks only: tiny fixture partitions do not represent benchmark data."""

import hashlib

import pytest

from pinneapple_arena.fieldbench.ahmedml_auxiliary import _table
from pinneapple_arena.fieldbench.ahmedml_preflight import (
    _file_status,
    git_blob_sha,
    normalize_case_id,
    read_bound_json,
    validate_source_split,
)


def test_metadata_hash_bound_and_tamper(tmp_path):
    p = tmp_path / "manifest.json"
    payload = b'{"fixture": 1}\n'
    p.write_bytes(payload)
    assert git_blob_sha(payload) == hashlib.sha1(b"blob 15\0" + payload).hexdigest()
    assert read_bound_json(tmp_path, "manifest.json", git_blob_sha(payload)) == {"fixture": 1}
    p.write_text('{"fixture": 2}\n')
    with pytest.raises(ValueError, match="digest mismatch"):
        read_bound_json(tmp_path, "manifest.json", git_blob_sha(payload))


def test_split_order_overlap_and_case_id():
    contract = {
        "split_id": "full",
        "train_count": 2,
        "validation_count": 1,
        "case_count": 2,
        "case_ids": ["run_4", "run_5"],
    }
    source = {
        "full_train": ["run_1", "run_2"],
        "full_val": ["run_3"],
        "full_test": ["run_4", "run_5"],
    }
    assert validate_source_split(source, contract)["test"] == contract["case_ids"]
    with pytest.raises(ValueError, match="overlap"):
        validate_source_split(source | {"full_train": ["run_1", "run_3"]}, contract)
    with pytest.raises(ValueError, match="ordering"):
        validate_source_split(source | {"full_test": ["run_5", "run_4"]}, contract)
    with pytest.raises(ValueError):
        normalize_case_id("../run_4")


def test_deep_source_file_hash_and_size(tmp_path):
    p = tmp_path / "a.dat"
    raw = b"actual unit-test fixture"
    item = {"path": "a.dat", "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    assert _file_status(tmp_path, item, True) == "missing"
    p.write_bytes(raw)
    assert _file_status(tmp_path, item, False) == "present_unverified"
    assert _file_status(tmp_path, item, True) == "verified"
    p.write_bytes(b"x" * len(raw))
    assert _file_status(tmp_path, item, True) == "hash_mismatch"
    p.write_bytes(b"x")
    assert _file_status(tmp_path, item, True) == "size_mismatch"


def test_auxiliary_parser_rejects_duplicate_and_nonfinite(tmp_path):
    p = tmp_path / "fixture.csv"
    p.write_text("run, cd, cl\n1,0.2,0.1\n1,0.3,0.2\n")
    with pytest.raises(ValueError, match="duplicate"):
        _table(p, ("cd", "cl"))
    p.write_text("run, cd, cl\n1,nan,0.1\n")
    with pytest.raises(ValueError, match="nonfinite"):
        _table(p, ("cd", "cl"))
