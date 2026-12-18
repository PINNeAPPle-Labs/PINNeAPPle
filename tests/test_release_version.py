"""The release check: current version is consistent, and a mismatch is caught."""
import re
import sys
import tarfile
import zipfile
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
        '[tool.hatch.build.targets.wheel]\npackages = ["src/pinneapple", "src/pinneapple_example"]\n'
        '[tool.hatch.build.targets.sdist]\ninclude = ["src/pinneapple/**"]\n',
        encoding="utf-8",
    )
    assert dist.check_manifest(manifest) == [
        "sdist include list is missing src/pinneapple_example/** (declared in wheel packages)"
    ]


def test_multiple_artifacts_are_rejected(tmp_path):
    for version in ("0.8.0", "1.0.0rc1"):
        (tmp_path / f"pinneapple-{version}.tar.gz").touch()
    with pytest.raises(SystemExit, match="use a fresh dist directory"):
        dist._one(str(tmp_path), "*.tar.gz")


def test_a_virtual_environment_in_the_sdist_is_reported(tmp_path):
    """The 1.0.0 and 1.0.1 sdists shipped .venv-repro; the check has to see it."""
    cfg = tmp_path / "pyvenv.cfg"
    cfg.write_text("home = /usr/bin\n", encoding="utf-8")
    with tarfile.open(tmp_path / "pinneapple-1.0.2.tar.gz", "w:gz") as t:
        t.add(cfg, arcname="pinneapple-1.0.2/.venv-repro/pyvenv.cfg")
    with zipfile.ZipFile(tmp_path / "pinneapple-1.0.2-py3-none-any.whl", "w") as z:
        z.writestr("pinneapple/__init__.py", "")
    problems = dist.check_contents(str(tmp_path), ["pinneapple"])
    assert any(".venv-repro" in p for p in problems), problems


def test_a_clean_archive_pair_is_accepted(tmp_path):
    cfg = tmp_path / "init.py"
    cfg.write_text("", encoding="utf-8")
    with tarfile.open(tmp_path / "pinneapple-1.0.2.tar.gz", "w:gz") as t:
        t.add(cfg, arcname="pinneapple-1.0.2/pinneapple/__init__.py")
    with zipfile.ZipFile(tmp_path / "pinneapple-1.0.2-py3-none-any.whl", "w") as z:
        z.writestr("pinneapple/__init__.py", "")
    assert [p for p in dist.check_contents(str(tmp_path), ["pinneapple"]) if "virtual environment" in p] == []

def test_pypi_metadata_rejects_direct_dependencies_in_optional_extras(tmp_path):
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text(
        '[project]\nname = "example"\ndependencies = ["numpy>=1"]\n'
        '[project.optional-dependencies]\nresearch = ["solver @ git+https://example.org/repo.git@abcdef"]\n',
        encoding="utf-8",
    )
    assert crv.check_pypi_dependencies(manifest) == [
        "PyPI does not accept direct URL dependency in research: solver @ git+https://example.org/repo.git@abcdef"
    ]
    assert crv.check_pypi_dependencies(ROOT / "pyproject.toml") == []
