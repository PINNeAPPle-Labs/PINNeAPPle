import hashlib
import json

import numpy as np
import pytest

from pinneapple_arena.fieldbench.drivaerml_scalar_audit import (
    FEATURES,
    SPLITS,
    TARGETS,
    audit_splits,
    normalize_train,
    read_table,
    scalar_metrics,
)


def test_csv_uses_explicit_allowlist_and_rejects_bad_rows():
    x = read_table(b"Run, first, target_excluded\n1,2.5,99\n2,3.5,88\n", "Run", ("first",))
    assert set(x) == {"run_1", "run_2"}
    np.testing.assert_array_equal(x["run_1"], [2.5])
    with pytest.raises(ValueError, match="Duplicate source"):
        read_table(b"Run,first\n1,2\n1,3\n", "Run", ("first",))
    with pytest.raises(ValueError, match="Nonfinite"):
        read_table(b"Run,first\n2,nan\n", "Run", ("first",))


def test_training_normalization_only():
    x = np.array([[1.0, 3.0], [3.0, 7.0], [100.0, -100.0]])
    y = np.array([[1.0, -1.0], [3.0, 1.0], [1e6, 1e6]])
    mean, std, ym, ys = normalize_train(x, y, np.array([0, 1]))
    np.testing.assert_array_equal(mean, [2.0, 5.0])
    np.testing.assert_array_equal(std, [1.0, 2.0])
    np.testing.assert_array_equal(ym, [2.0, 0.0])
    np.testing.assert_array_equal(ys, [1.0, 1.0])
    y[2] = -1e10
    r = normalize_train(x, y, np.array([0, 1]))
    for a, b in zip(r, (mean, std, ym, ys), strict=True):
        np.testing.assert_array_equal(a, b)


def fixture(tmp_path):
    ids = [f"run_{i}" for i in range(1, 485)]
    full = (ids[:400], ids[400:434], ids[434:])
    other = (ids[:339], ids[339:387], ids[387:])
    manifest = {}
    entries = []
    for s in SPLITS:
        train, val, test = full if s in ("full", "medium", "scarce", "super_scarce") else other
        if s in ("medium", "scarce", "super_scarce"):
            train = train[: {"medium": 133, "scarce": 67, "super_scarce": 11}[s]]
        for k, v in zip(("train", "val", "test"), (train, val, test), strict=True):
            manifest[f"{s}_{k}"] = list(v)
        data = json.dumps({"case_ids": test}).encode()
        path = tmp_path / f"{s}.json"
        path.write_bytes(data)
        entries.append(
            {
                "id": s,
                "index_file": path.name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "case_count": len(test),
                "case_id_status": "official",
            }
        )
    return manifest, {"dataset_id": "drivaerml", "splits": entries}, set(ids)


def test_split_identity_and_leakage_fail_closed(tmp_path):
    m, s, ids = fixture(tmp_path)
    _, count = audit_splits(m, s, tmp_path, ids)
    assert count["full"]["locked"] == 50 and count["full"]["train"] == 400
    m["full_train"].append(m["full_test"][0])
    with pytest.raises(ValueError, match="leakage"):
        audit_splits(m, s, tmp_path, ids)


def test_official_index_hash_mismatch(tmp_path):
    m, s, ids = fixture(tmp_path)
    (tmp_path / "full.json").write_text('{"case_ids":["run_1"]}')
    with pytest.raises(ValueError, match="digest mismatch"):
        audit_splits(m, s, tmp_path, ids)


def test_no_target_or_case_identifier_in_geometry_features():
    assert len(FEATURES) == 16 and len(set(FEATURES)) == 16
    assert not set(TARGETS) & set(FEATURES)
    y = np.array([[0.2, 0.03], [0.3, -0.02]])
    d = scalar_metrics(y, y)
    assert all(x["rmse"] == 0 and x["r2"] == 1 for x in d.values())
