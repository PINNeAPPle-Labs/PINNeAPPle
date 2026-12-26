"""Cache identity with opaque synthetic view payloads (#581)."""
from __future__ import annotations

import hashlib
import json

import pytest

from pinneapple_tools.visualization.studio.view_cache import cached_view, view_paths


class _View:
    def __init__(self, tag: str):
        self.tag = tag

    def glb(self) -> bytes:
        return self.tag.encode("utf-8")


def _builder(calls: list[str], tag: str):
    def build():
        calls.append(tag)
        return _View(tag), {"tag": tag}

    return build


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("alpha/beta", "alpha_beta"),
        ("alpha?beta", "alpha_beta"),
        ("caf\u00e9", "caf_"),
        ("Key", "key"),
    ],
)
def test_distinct_raw_keys_do_not_share_a_cache_entry(tmp_path, first, second):
    calls: list[str] = []
    a, a_path = cached_view(tmp_path, first, _builder(calls, "first"))
    again, again_path = cached_view(tmp_path, first, _builder(calls, "unexpected"))
    b, b_path = cached_view(tmp_path, second, _builder(calls, "second"))
    assert calls == ["first", "second"]
    assert a == again == {"tag": "first"}
    assert b == {"tag": "second"}
    assert a_path == again_path != b_path
    assert a_path.read_bytes() == b"first"
    assert b_path.read_bytes() == b"second"


def test_exact_key_has_stable_versioned_digest_in_directory(tmp_path):
    key = "../demo/\u03b1"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    js, glb = view_paths(tmp_path, key)
    assert (js, glb) == view_paths(tmp_path, key)
    assert js.parent == glb.parent == tmp_path
    assert js.name == f"sha256-v1~{digest}.json"
    assert glb.name == f"sha256-v1~{digest}.glb"


@pytest.mark.parametrize("key", ["", ".", "..", "..."])
def test_empty_and_dot_only_keys_remain_invalid(tmp_path, key):
    with pytest.raises(ValueError, match="view key"):
        view_paths(tmp_path, key)


def test_legacy_cache_files_are_not_reused_or_changed(tmp_path):
    old_js = tmp_path / "alpha_beta.json"
    old_glb = tmp_path / "alpha_beta.glb"
    old_payload = json.dumps({"tag": "legacy"})
    old_js.write_text(old_payload, encoding="utf-8")
    old_glb.write_bytes(b"legacy")
    calls: list[str] = []
    meta, path = cached_view(tmp_path, "alpha/beta", _builder(calls, "new"))
    assert calls == ["new"]
    assert meta == {"tag": "new"} and path.read_bytes() == b"new"
    assert path != old_glb
    assert old_js.read_text(encoding="utf-8") == old_payload
    assert old_glb.read_bytes() == b"legacy"
