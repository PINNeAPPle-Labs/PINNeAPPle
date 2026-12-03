"""The release check: current version is consistent, and a mismatch is caught."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_dist as dist  # noqa: E402
import check_release_version as crv  # noqa: E402


def _current():
    return re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)


def test_all_version_sources_agree_with_the_current_version():
    found = crv.versions("v" + _current())
    assert len(set(found.values())) == 1, found


def test_changelog_has_a_dated_heading_for_the_current_version():
    assert crv.check("v" + _current()) == []


def test_a_wrong_tag_is_reported():
    problems = crv.check("v9.9.9")
    assert any("version mismatch" in p for p in problems) and any("CHANGELOG" in p for p in problems)


def test_every_wheel_package_is_declared_in_the_sdist():
    assert dist.check_manifest() == []


def test_declared_wheel_package_missing_from_sdist_is_reported(tmp_path):
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text(
        '[tool.hatch.build.targets.wheel]\npackages = ["pinneapple", "pinneapple_example"]\n'
        '[tool.hatch.build.targets.sdist]\ninclude = ["pinneapple/**"]\n',
        encoding="utf-8",
    )
    assert dist.check_manifest(manifest) == [
        "sdist include list is missing pinneapple_example/** (declared in wheel packages)"
    ]


def test_multiple_artifacts_are_rejected(tmp_path):
    for version in ("0.8.0", "1.0.0rc1"):
        (tmp_path / f"pinneapple-{version}.tar.gz").touch()
    with pytest.raises(SystemExit, match="use a fresh dist directory"):
        dist._one(str(tmp_path), "*.tar.gz")
