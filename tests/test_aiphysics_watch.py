"""The page watcher: what it extracts, what it calls drift, and that the committed snapshot agrees with the registry.

The network is never touched here. A reader is a function, so every case -- a page that agrees, one that gained an id,
one that lost one, one that changed without changing ids, one that will not load -- is a string in the test.
"""
from __future__ import annotations

import json

from pinneapple_arena.aiphysics.problems import ARCHITECTURES, BENCHMARKS, REJECTED
from pinneapple_arena.aiphysics.watch import (
    SNAPSHOT_PATH,
    check,
    extract_ids,
    load_snapshot,
    record,
)

INSTRUCTION_PAGE = (
    "Accepted ids: " + ", ".join(BENCHMARKS) + ". Not accepted: plate-with-hole, airfoil-2d, airfrans-full, "
    "drivaerml-decimated. Architectures: TwoStreamTransformer, DoMINO, MeshGraphNet, Transolver, GeoTransolver. "
    "Archive openradioss-car-train-v1.tar.gz, limit 1 GB."
)


def test_extract_ids_keeps_the_accepted_ids_and_drops_the_refused_slugs_and_file_names():
    ids = extract_ids(INSTRUCTION_PAGE)
    assert "nafems-d6" in ids and "mixingtank-scenario-holdout" in ids
    assert "openradioss-car" in ids and "openradioss-car-neon-full" in ids
    assert "openradioss-car-train" not in ids, "the -train-v1 suffix belongs to the archive, not to an id"
    for slug in REJECTED:
        assert slug not in ids
    assert "sg" not in ids and "" not in ids


def _reader(pages: dict[str, str]):
    def read(url: str) -> str:
        if url not in pages:
            raise OSError(f"404 for {url}")
        return pages[url]
    return read


def _pages(**overrides: str) -> dict[str, str]:
    from pinneapple_arena.aiphysics.watch import PAGES
    base = {url: INSTRUCTION_PAGE for url in PAGES}
    base.update(overrides)
    return base


def test_check_agrees_when_the_pages_and_the_registry_and_the_snapshot_agree(tmp_path):
    snapshot = tmp_path / "snap.json"
    record(reader=_reader(_pages()), snapshot=snapshot, contract_date="2026-12-14")
    report = check(reader=_reader(_pages()), snapshot=snapshot)
    assert report.ok and not report.drift and not report.changed
    assert set(report.ids_on_pages) >= set(BENCHMARKS)
    assert report.architectures_missing == ()
    assert "registry agrees with the pages" in str(report)


def test_an_id_the_page_gained_that_the_registry_lacks_is_drift(tmp_path):
    snapshot = tmp_path / "snap.json"
    record(reader=_reader(_pages()), snapshot=snapshot, contract_date="2026-12-14")
    page = INSTRUCTION_PAGE.replace("rotor37-train-500,", "rotor37-train-500, rotor37-train-1000,")
    report = check(reader=_reader(_pages(**{"https://aiphysics.org/llm/aiphysics-submission.md": page})),
                   snapshot=snapshot)
    assert report.drift and "rotor37-train-1000" in report.ids_missing_from_registry
    assert not report.ok


def test_an_id_the_registry_has_that_the_pages_no_longer_list_is_drift(tmp_path):
    snapshot = tmp_path / "snap.json"
    record(reader=_reader(_pages()), snapshot=snapshot, contract_date="2026-12-14")
    from pinneapple_arena.aiphysics.watch import PAGES
    retired = INSTRUCTION_PAGE.replace("vki-ls59-train-8, ", "")
    report = check(reader=_reader({url: retired for url in PAGES}), snapshot=snapshot)
    assert report.drift, "an id the registry still accepts but no page lists any more has to be a failure"
    assert "vki-ls59-train-8" in report.ids_no_longer_published


def test_a_page_that_changed_without_changing_ids_is_reported_as_a_change_not_a_failure(tmp_path):
    snapshot = tmp_path / "snap.json"
    record(reader=_reader(_pages()), snapshot=snapshot, contract_date="2026-12-14")
    edited = INSTRUCTION_PAGE + " The archive limit is now 2 GB."
    report = check(reader=_reader(_pages(**{"https://aiphysics.org/docs/faq": edited})), snapshot=snapshot)
    assert report.changed and not report.drift and report.ok
    assert "https://aiphysics.org/docs/faq" in report.changed_pages
    assert "pages changed; read them" in str(report)


def test_a_page_that_cannot_be_read_fails_the_check_without_raising(tmp_path):
    snapshot = tmp_path / "snap.json"
    record(reader=_reader(_pages()), snapshot=snapshot, contract_date="2026-12-14")
    report = check(reader=_reader({}), snapshot=snapshot)
    assert report.unreadable and not report.ok
    assert "unreadable" in str(report)


def test_the_committed_snapshot_is_the_registry_it_was_recorded_with():
    snapshot = load_snapshot(SNAPSHOT_PATH)
    if not snapshot:
        return  # the file is optional in a source tree that has never recorded one
    assert snapshot["schema"] == "pinneapple-aiphysics-contract-snapshot/v1"
    assert set(snapshot["registry_ids"]) == set(BENCHMARKS)
    assert tuple(snapshot["architectures"]) == ARCHITECTURES
    assert snapshot["contract_date"], "a snapshot without its date cannot be reasoned about"
    assert len(snapshot["pages"]) == 6
    for page in snapshot["pages"]:
        assert len(page["sha256"]) == 64 and page["bytes"] > 0


def test_record_writes_the_snapshot_the_check_reads(tmp_path):
    path = tmp_path / "snap.json"
    record(reader=_reader(_pages()), snapshot=path, contract_date="2026-12-14")
    data = json.loads(path.read_text())
    assert data["contract_date"] == "2026-12-14"
    assert set(data["registry_ids"]) == set(BENCHMARKS)
    assert {page["url"] for page in data["pages"]} >= {"https://aiphysics.org/llm/aiphysics-submission.md"}
