"""Licence report classification for inert provenance records."""
from types import SimpleNamespace

import pytest

from pinneapple_physics.pretrained import licence_report


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"verified": None},
        {"verified": ""},
        {"verified": " "},
        {"verified": "\t\n"},
        {"verified": "\u00a0\u2003\u2028"},
        {"verified": True},
        {"verified": 17},
        {"verified": ["source"]},
        {"verified": {"source": "record"}},
    ],
)
def test_licence_report_requires_nonblank_source_text(record):
    provenance = {"licence": {**record, "commercial_use": False}}
    expert = SimpleNamespace(name="opaque", provenance=provenance)

    report = licence_report([expert])

    assert report == {
        "licences": {"opaque": provenance["licence"]},
        "unverified": ["opaque"],
        "non_commercial": ["opaque"],
    }
    assert report["licences"]["opaque"] is provenance["licence"]
    assert provenance["licence"] == {**record, "commercial_use": False}


def test_licence_report_preserves_source_text_names_and_missing_records():
    record = {"verified": "  source note\n", "commercial_use": True}
    expert = SimpleNamespace(name="source", provenance={"licence": record})
    missing = SimpleNamespace(name="missing", provenance={})
    absent = SimpleNamespace(name="absent", provenance=None)
    ensemble = SimpleNamespace(experts=[expert, missing, absent])

    report = licence_report(ensemble)

    assert report == {
        "licences": {"source": record},
        "unverified": [],
        "non_commercial": [],
    }
    assert report["licences"]["source"] is record
    assert record == {"verified": "  source note\n", "commercial_use": True}
