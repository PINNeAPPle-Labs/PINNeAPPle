"""Archive metadata regression: opaque bytes only, never a solver or a field."""

from __future__ import annotations

import io
import zipfile

import pytest

from pinneapple_data import simulation_metadata as metadata


def _zip(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for path, payload in files.items():
            archive.writestr(path, payload)
    return [("case.zip", stream.getvalue())]


@pytest.mark.parametrize("token", ["1e-05", "1E+2", "+1e-2", "-1e-2"])
def test_scientific_time_directory_keeps_presence_not_payload(token):
    files = metadata.read_upload(
        _zip(
            {
                "case/system/controlDict": b"opaque",
                "case/0/dummy": b"initial",
                "case/0.00001/dummy": b"decimal",
                f"case/{token}/dummy": b"snapshot",
            }
        )
    )
    assert files["0/dummy"] == b"initial"
    assert files["0.00001/dummy"] == b""
    assert files[f"{token}/dummy"] == b""


@pytest.mark.parametrize("token", ["0e-05", "-0E+2", "1e", "1e+abc", "1e999", "1e-999"])
def test_zero_or_malformed_or_unrepresentable_token_keeps_payload(token):
    files = metadata.read_upload(
        _zip(
            {
                "case/system/controlDict": b"opaque",
                f"case/{token}/dummy": b"unchanged",
                "case/0.orig/dummy": b"initial",
            }
        )
    )
    assert files[f"{token}/dummy"] == b"unchanged"
    assert files["0.orig/dummy"] == b"initial"


def test_unrelated_nested_scientific_name_is_not_skipped():
    files = metadata.read_upload(
        _zip(
            {
                "case/system/controlDict": b"opaque",
                "case/notes/1e-05/dummy": b"unrelated",
                "case/1e-05/details/dummy": b"nested",
            }
        )
    )
    assert files["notes/1e-05/dummy"] == b"unrelated"
    assert files["1e-05/details/dummy"] == b"nested"


def test_no_case_root_means_no_new_skipping():
    files = metadata.read_upload(
        _zip(
            {
                "project/notes": b"unrelated",
                "project/1e-05/dummy": b"unrelated",
            }
        )
    )
    assert files["1e-05/dummy"] == b"unrelated"


def test_file_limit_still_counts_all_entries(monkeypatch):
    monkeypatch.setattr(metadata, "MAX_FILES", 1)
    with pytest.raises(ValueError, match="archive has 2 files"):
        metadata.read_upload(
            _zip(
                {
                    "case/system/controlDict": b"opaque",
                    "case/1e-05/dummy": b"snapshot",
                }
            )
        )


@pytest.mark.parametrize("name", ["0/dummy", "notes/1e-05/dummy", "1e999/dummy"])
def test_payload_limit_still_applies_to_non_snapshot_content(monkeypatch, name):
    monkeypatch.setattr(metadata, "MAX_UNZIPPED", 8)
    with pytest.raises(ValueError, match="archive expands"):
        metadata.read_upload(
            _zip(
                {
                    "case/system/controlDict": b"opaque",
                    f"case/{name}": b"payload",
                }
            )
        )


def test_large_snapshot_payload_remains_a_path_placeholder(monkeypatch):
    monkeypatch.setattr(metadata, "MAX_UNZIPPED", 8)
    files = metadata.read_upload(
        _zip(
            {
                "case/system/controlDict": b"opaque",
                "case/1e-05/dummy": b"snapshot",
            }
        )
    )
    assert files["1e-05/dummy"] == b""


def test_case_at_archive_root_and_backslash_names_are_supported():
    files = metadata.read_upload(
        _zip(
            {
                "system/controlDict": b"opaque",
                "1e-05/dummy": b"snapshot",
                "0/dummy": b"initial",
            }
        )
    )
    assert files["1e-05/dummy"] == b""
    assert files["0/dummy"] == b"initial"
    files = metadata.read_upload(
        _zip(
            {
                r"outer\case\system\controlDict": b"opaque",
                r"outer\case\1e-05\dummy": b"snapshot",
            }
        )
    )
    assert files["case/1e-05/dummy"] == b""


def test_snapshot_member_is_not_read_and_loose_payload_is_unchanged(monkeypatch):
    fixture = _zip(
        {
            "case/system/controlDict": b"opaque",
            "case/1e-05/dummy": b"snapshot",
            "case/0/dummy": b"initial",
        }
    )
    observed = []
    original_read = zipfile.ZipFile.read

    def read(self, member, *args, **kwargs):
        observed.append(member.filename)
        return original_read(self, member, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "read", read)
    assert metadata.read_upload(fixture)["1e-05/dummy"] == b""
    assert observed == ["case/system/controlDict", "case/0/dummy"]
    assert metadata.read_upload([("1e-05/dummy", b"loose")])["dummy"] == b"loose"
