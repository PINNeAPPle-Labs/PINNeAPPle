"""The the imported operator framework bridge is pinned to a version that was read, and the licence record is dated (#1436).

The bridge wraps a framework under a non-production licence, so two things have to be true at every release: the
version the optional extra installs is the version whose import paths and config class names the bridge was written
against, and the licence text the guard quotes is the licence that is actually there, read on a date someone can
check. Neither is a comment: both are asserted here, so a bump that skips the reading fails the suite.

The last test needs ``emmiai-noether`` installed (Python ``>=3.12`` only, which is why it skips on the default test
environment); it is the one that turns "pinned" into "tested".
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest
import tomllib

from pinneapple_neural._licencas import NOETHER_LICENCE, NOETHER_NOTICE

ROOT = Path(__file__).resolve().parent.parent


def _extra() -> str:
    """The version specifier the ``noether`` extra declares, without the package name."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    noether = data["project"]["optional-dependencies"]["noether"]
    hits = [spec for spec in noether if spec.split(">=")[0].split("==")[0].split("<")[0] == "emmiai-noether"]
    assert len(hits) == 1, f"the noether extra declares {hits!r}, expected exactly one emmiai-noether specifier"
    return hits[0][len("emmiai-noether"):]


def test_the_extra_the_record_and_the_bridge_name_the_same_version():
    from pinneapple_neural.architectures.neural_operators.noether_bridge import (
        PINNED_NOETHER_VERSION,
    )
    from pinneapple_plugins import satisfies

    spec = _extra()
    assert PINNED_NOETHER_VERSION == NOETHER_LICENCE["version"], "the licence record and the bridge disagree"
    assert satisfies(PINNED_NOETHER_VERSION, spec), f"{spec} does not admit the version the bridge was read against"
    assert not satisfies("2026.5.0", spec), (
        f"{spec} lets a later minor in: the next release is a re-check point, and the licence, the import paths and "
        "the config class names have to be read again before it is admitted")

    floors = json.loads((ROOT / "docs/dev/dependency_floors.json").read_text(encoding="utf-8"))
    assert floors["extras"]["emmiai-noether"] == PINNED_NOETHER_VERSION, (
        "docs/dev/dependency_floors.json records a different floor than the version the bridge was read against")


def test_the_licence_record_says_where_each_licence_was_read():
    for field in ("licence", "spdx", "licence_url", "weights_licence", "weights_url", "restriction", "checked_at"):
        assert NOETHER_LICENCE[field].strip(), f"NOETHER_LICENCE[{field!r}] is empty"
    for field in ("licence_url", "weights_url"):
        assert NOETHER_LICENCE[field].startswith("https://"), f"{field} has to point at the page that was read"
    assert "Non-Production License" in NOETHER_LICENCE["licence"]
    assert NOETHER_LICENCE["spdx"] == "LicenseRef-ENPL", "the wheel declares License-Expression: LicenseRef-ENPL"


def test_the_notice_quotes_the_record_instead_of_drifting_from_it():
    """The sentence every instantiation prints has to come from the record, not from an older reading."""
    normalise = lambda text: " ".join(text.lower().replace("-", " ").split())     # noqa: E731 - one expression
    assert NOETHER_LICENCE["licence"] in NOETHER_NOTICE
    assert normalise(NOETHER_LICENCE["weights_licence"]) in normalise(NOETHER_NOTICE)
    assert NOETHER_LICENCE["checked_at"] in NOETHER_NOTICE
    assert "RESEARCH ONLY" in NOETHER_NOTICE


def test_the_licence_was_re_read_within_the_year():
    checked = datetime.date.fromisoformat(NOETHER_LICENCE["checked_at"])
    assert checked <= datetime.date.today(), "a licence cannot be read in the future"
    age = (datetime.date.today() - checked).days
    assert age < 365, (
        f"the Noether licences were last read on {checked.isoformat()}, {age} days ago. Re-read "
        f"{NOETHER_LICENCE['licence_url']} and {NOETHER_LICENCE['weights_url']}, update NOETHER_LICENCE and the "
        "notice, and move checked_at — the licence is what the guard is built on")


def test_the_bridge_resolves_every_config_class_the_pinned_version_ships():
    """Skipped unless the pinned version is installed: this is the check that makes the pin a tested pin."""
    pytest.importorskip("noether", reason="emmiai-noether is optional and only installable on Python >=3.12")
    import noether

    from pinneapple_neural.architectures.neural_operators.noether_bridge import (
        _CONFIG_CLASSES,
        _get_noether_cfg_cls,
        _get_noether_cls,
    )

    assert noether.__name__ == "noether"
    for key in _CONFIG_CLASSES:
        assert _get_noether_cls(key) is not None, f"noether.modeling.models has no class for {key!r}"
        assert _get_noether_cfg_cls(key) is not None, (
            f"no config class named {_CONFIG_CLASSES[key]!r} is reachable for {key!r}: the pinned version moved it, "
            "or renamed it")
