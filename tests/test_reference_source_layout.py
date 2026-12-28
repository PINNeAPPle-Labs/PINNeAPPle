"""Exercise the static reference builder against an invented source-layout package."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "fixture_reference_builder", REPO / "scripts/reference/build.py"
)
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


@pytest.fixture
def fixture_repo(tmp_path, monkeypatch):
    source = tmp_path / "src" / "pinneapple_fixture"
    nested = source / "nested"
    nested.mkdir(parents=True)
    # An import would fail, but parsing these declarations as plain text is safe.
    (source / "__init__.py").write_text(
        '"""Fixture package."""\nraise RuntimeError("must not import")\n', encoding="utf-8"
    )
    (source / "alpha.py").write_text(
        "def public(value: int) -> int:\n    return value\n", encoding="utf-8"
    )
    (nested / "__init__.py").write_text('"""Fixture nested package."""\n', encoding="utf-8")
    (nested / "leaf.py").write_text("class Public:\n    pass\n", encoding="utf-8")
    # A stale root-level name must never shadow the installed source layout.
    shadow = tmp_path / "pinneapple_fixture"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("class Wrong:\n    pass\n", encoding="utf-8")
    out = tmp_path / "docs" / "org" / "reference"
    monkeypatch.setattr(build, "ROOT", str(tmp_path))
    monkeypatch.setattr(build, "OUT", str(out))
    monkeypatch.setattr(
        build,
        "PACKAGES",
        [{"name": "pinneapple_fixture", "group": "foundations", "title": "Fixture"}],
    )
    return source, out


def _outputs(out):
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}


def test_build_discovers_src_package_and_nested_repo_relative_paths(fixture_repo):
    _, out = fixture_repo
    build._build()
    tree = json.loads((out / "data" / "pinneapple_fixture.json").read_text(encoding="utf-8"))
    assert tree["path"] == "src/pinneapple_fixture"
    assert tree["classes"] == []
    alpha, nested = tree["children"]
    assert alpha["path"] == "src/pinneapple_fixture/alpha.py"
    assert alpha["name"] == "pinneapple_fixture.alpha"
    assert [f["name"] for f in alpha["functions"]] == ["public"]
    assert nested["path"] == "src/pinneapple_fixture/nested"
    assert nested["children"][0]["path"] == "src/pinneapple_fixture/nested/leaf.py"
    assert [c["name"] for c in nested["children"][0]["classes"]] == ["Public"]
    html = (out / "index.html").read_text(encoding="utf-8")
    assert '"modules":4' in html
    assert '"symbols":2' in html
    assert "tree/main/src/${p.name}" in html
    assert "tree/main/${p.name}" not in html


def test_built_output_is_deterministic_and_check_detects_new_symbol(fixture_repo, monkeypatch):
    source, out = fixture_repo
    build._build()
    first = _outputs(out)
    build._build()
    assert _outputs(out) == first
    monkeypatch.setattr(sys, "argv", ["build.py", "--check"])
    build.main()
    assert _outputs(out) == first
    (source / "alpha.py").write_text("def another() -> None:\n    pass\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="out of date") as exc:
        build.main()
    assert "data/pinneapple_fixture.json" in str(exc.value)
    assert "index.html" in str(exc.value)
    assert _outputs(out) == first


def test_missing_src_package_does_not_fall_back_to_shadow(fixture_repo, monkeypatch):
    source, out = fixture_repo
    build._build()
    first = _outputs(out)
    shutil.rmtree(source)
    monkeypatch.setattr(sys, "argv", ["build.py", "--check"])
    with pytest.raises(SystemExit, match="out of date") as exc:
        build.main()
    assert "data/pinneapple_fixture.json" in str(exc.value)
    assert _outputs(out) == first


def test_unrecorded_example_remains_a_hard_error(fixture_repo, monkeypatch):
    _, out = fixture_repo
    monkeypatch.setattr(
        build,
        "PACKAGES",
        [
            {
                "name": "pinneapple_fixture",
                "examples": [{"title": "Fixture", "code": 'raise RuntimeError("must not run")'}],
            }
        ],
    )
    with pytest.raises(SystemExit, match="no fresh successful run"):
        build._build()
    assert not (out / "index.html").exists()
