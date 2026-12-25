import hashlib
import json

import pytest

from pinneapple_arena.fieldbench.airfrans_metadata import (
    MetadataError,
    inspect_metadata,
    inspect_original_manifest,
)


def put(root, relative, obj):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, separators=(",", ":")).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def fixture(root, *, published=False):
    a = put(root, "splits/full.json", {"case_ids": ["opaque-a", "opaque-b"]})
    b = put(root, "splits/scarce.json", {"case_ids": ["opaque-b", "opaque-a"]})
    c = put(root, "support/manifest.json", {"release_id": "fixture-only"})
    spec = put(
        root,
        "submission-spec.json",
        {
            "dataset_id": "airfrans",
            "dataset_version": "fixture",
            "evaluation_reference_version": "fixture",
            "splits": [
                {
                    "id": "full",
                    "case_count": 2,
                    "case_id_status": "official",
                    "index_file": "splits/full.json",
                    "sha256": a,
                },
                {
                    "id": "scarce",
                    "case_count": 2,
                    "case_id_status": "official",
                    "index_file": "splits/scarce.json",
                    "sha256": b,
                },
            ],
            "scoring_support": {
                "submissions_open": True,
                "release_id": "fixture",
                "manifest_file": "support/manifest.json",
                "manifest_sha256": c,
            },
        },
    )
    binding = put(
        root,
        "official-release-binding.json",
        {
            "status": "fixture",
            "publicly_published": published,
            "submissions_opened": published,
        },
    )
    return {"revision": "a" * 40, "spec_sha256": spec, "binding_sha256": binding}


def test_conflicting_metadata_is_not_score(tmp_path):
    pins = fixture(tmp_path)
    x = inspect_metadata(tmp_path, **pins)
    assert x["status"] == "METADATA_ONLY_INCOMPLETE"
    assert x["fluidsbench"]["metadata_conflict"]
    assert x["fluidsbench"]["split_metadata"]["full"]["count"] == 2
    assert not x["fluidsbench"]["submission_eligibility_verified"]
    assert (
        x["official_score"] is None
        and not x["model_trained"]
        and not x["physics_verified"]
    )
    assert x["original_airfrans"]["state"] == "source_manifest_missing"
    assert not x["ai_physics"]["cross_provider_case_mapping_verified"]
    assert "opaque-a" not in json.dumps(x)


def test_honest_nonconflicting_still_not_approved(tmp_path):
    pins = fixture(tmp_path, published=True)
    x = inspect_metadata(tmp_path, **pins)
    assert not x["fluidsbench"]["metadata_conflict"]
    assert not x["production_approved"] and x["official_score"] is None


def test_tampered_split_or_spec_is_refused(tmp_path):
    pins = fixture(tmp_path)
    put(tmp_path, "splits/full.json", {"case_ids": ["opaque-a", "opaque-a"]})
    with pytest.raises(MetadataError, match="digest mismatch"):
        inspect_metadata(tmp_path, **pins)
    pins = fixture(tmp_path)
    put(tmp_path, "submission-spec.json", {"dataset_id": "other"})
    with pytest.raises(MetadataError, match="digest mismatch"):
        inspect_metadata(tmp_path, **pins)


def test_duplicate_ids_even_if_digest_agrees(tmp_path):
    pins = fixture(tmp_path)
    dup = put(tmp_path, "splits/full.json", {"case_ids": ["opaque-a", "opaque-a"]})
    spec = json.loads((tmp_path / "submission-spec.json").read_text())
    spec["splits"][0]["sha256"] = dup
    pins["spec_sha256"] = put(tmp_path, "submission-spec.json", spec)
    with pytest.raises(MetadataError, match="Duplicate case"):
        inspect_metadata(tmp_path, **pins)


def test_path_traversal_and_symlink_refused(tmp_path):
    pins = fixture(tmp_path)
    spec = json.loads((tmp_path / "submission-spec.json").read_text())
    spec["splits"][0]["index_file"] = "../outside.json"
    pins["spec_sha256"] = put(tmp_path, "submission-spec.json", spec)
    with pytest.raises(MetadataError, match="contained"):
        inspect_metadata(tmp_path, **pins)
    pins = fixture(tmp_path)
    p = tmp_path / "splits/full.json"
    p.rename(tmp_path / "other.json")
    p.symlink_to(tmp_path / "other.json")
    with pytest.raises(MetadataError, match="symlink"):
        inspect_metadata(tmp_path, **pins)


def test_original_mock_metadata_does_not_claim_published_pin():
    ids = [f"opaque-{i}" for i in range(1000)]
    x = {
        "full_train": ids[:800],
        "full_test": ids[800:],
        "scarce_train": ids[:200],
        "aoa_train": ids[:700],
        "aoa_test": ids[700:],
        "reynolds_train": ids[:500],
        "reynolds_test": ids[500:],
    }
    b = json.dumps(x).encode()
    pin = hashlib.sha256(b).hexdigest()
    r = inspect_original_manifest(b, expected_sha256=pin)
    assert r["source_case_count"] == 1000 and r["counts"]["scarce_test"] == 200
    assert not r["source_published_pin"]
    x["aoa_test"].append(ids[0])
    b = json.dumps(x).encode()
    with pytest.raises(MetadataError, match="disjoint"):
        inspect_original_manifest(b, expected_sha256=hashlib.sha256(b).hexdigest())
