"""Factory manifest checksum syntax; opaque metadata and dummy files only."""

import hashlib

import pytest

from pinneapple_data.factory.manifest import MANIFEST_SCHEMA, Entry, Manifest, ManifestError


def raw_manifest(digest):
    return {
        "schema": MANIFEST_SCHEMA,
        "factory": "opaque-export",
        "entries": [{"path": "opaque.txt", "sha256": digest, "bytes": 0, "kind": "output"}],
    }


@pytest.mark.parametrize(
    "digest", ["g" * 64, " " * 64, "\uff41" * 64, "a" * 63, "a" * 65, ["a"] * 64, None]
)
def test_direct_entry_rejects_malformed_hash(digest):
    with pytest.raises(ManifestError, match="SHA-256"):
        Entry(path="opaque.txt", sha256=digest)


@pytest.mark.parametrize(
    "digest", ["g" * 64, " " * 64, "\uff41" * 64, "a" * 63, "a" * 65, ["a"] * 64, None]
)
def test_manifest_parser_rejects_malformed_hash(digest):
    with pytest.raises(ManifestError, match="SHA-256"):
        Manifest.from_dict(raw_manifest(digest))


@pytest.mark.parametrize("digest", ["a" * 64, "A" * 64, "0123456789aBcDeF" * 4])
def test_valid_ascii_hex_keeps_exact_case(digest):
    assert Entry(path="opaque.txt", sha256=digest).sha256 == digest
    parsed = Manifest.from_dict(raw_manifest(digest))
    assert parsed.to_dict()["entries"][0]["sha256"] == digest


def test_tiny_file_roundtrip_and_verification_are_unchanged(tmp_path):
    payload = tmp_path / "opaque.txt"
    content = b"opaque fixture"
    payload.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()
    original = Manifest(factory="opaque-export", root=tmp_path)
    entry = original.add_path("opaque.txt")
    assert entry.sha256 == expected
    loaded = Manifest.read(original.write())
    assert loaded.verify() == []
    # An uppercase representation stays uppercase; comparison semantics are not changed here.
    uppercase = Entry(path="opaque.txt", sha256=expected.upper(), bytes=len(content))
    assert uppercase.sha256 == expected.upper()
    assert uppercase.verify(tmp_path) == [
        "opaque.txt: the SHA-256 changed since the manifest was written"
    ]
    payload.write_bytes(b"changed bytes!")
    assert any("SHA-256 changed" in issue for issue in loaded.verify())
