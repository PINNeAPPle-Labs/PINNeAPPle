"""Watch the platform's published pages and say what moved, so the registry cannot go stale silently.

The registry in :mod:`pinneapple_arena.aiphysics.problems` is a transcription of four pages read on ``CONTRACT_DATE``.
Those pages change -- an id is added, an architecture name is retired, the archive limit moves -- and a stale
transcription fails in a way that looks like a model bug: an archive refused for a reason the registry does not mention,
or a submission accepted for a benchmark the registry never lists.

This module reads the pages, extracts what the registry actually encodes from them (the accepted ids and the
architecture names), and compares against both the registry and a recorded snapshot of the page digests:

    from pinneapple_arena.aiphysics.watch import check, record

    report = check()                  # live pages vs registry vs the recorded snapshot
    print(report)                     # every id the pages list that the registry does not, and the reverse
    report.ok                         # False when a page changed or an id appeared without a registry entry

Command line (this is what a scheduled job runs)::

    python -m pinneapple_arena.aiphysics.watch --check         # exit 1 on drift
    python -m pinneapple_arena.aiphysics.watch --record        # rewrite the snapshot after a page change is handled

The extraction is deliberately narrow. It looks for ids within the families the platform publishes (``nafems-dN``,
``airfrans-*``, ``vki-ls59-*``, ``rotor37-*``, ``ahmedml-*``, ``windsorml-*``, ``blendednet-*``,
``openradioss-car*``, ``mixingtank-*``, ``drivaerml``, ``hiliftaeroml``) and for the architecture names, because those
are the two things a refusal or a silent mis-score hangs on; it does not try to re-derive field names from prose, which
no regular expression can do honestly. A whole new problem family therefore shows up as a changed page rather than as a
named id -- the digest moves and the page is reported to read, which is what the check is for. A page whose digest moved but whose ids
and architectures did not is reported as a change to read, not as a failure -- ``unread`` rather than ``drift``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .problems import ARCHITECTURES, BENCHMARKS, REJECTED, SOURCES

__all__ = ["SNAPSHOT_PATH", "PageRead", "WatchReport", "fetch", "read_pages", "check", "record", "extract_ids",
           "PAGES"]

#: The snapshot lives with the code that depends on it, so a registry edit and its evidence travel in one commit.
SNAPSHOT_PATH = Path(__file__).with_name("contract_snapshot.json")

#: The four pages whose content the registry encodes (governance and contact are advisory, and are read too).
PAGES = SOURCES

#: A download's file name carries the id plus ``-train-v1`` (``openradioss-car-train-v1.tar.gz``); that suffix is the
#: archive's, not part of any id, and is trimmed before the comparison.
_FILE_SUFFIX = re.compile(r"-train(-v\d+)?$")

#: An id as the instruction file writes it: lower-case, hyphen or digit separated, no spaces.
_ID = re.compile(r"\b((?:nafems-d[1-6])|(?:airfrans-[a-z0-9-]+)|(?:vki-ls59-[a-z0-9-]+)|(?:rotor37-[a-z0-9-]+)"
                 r"|(?:ahmedml-[a-z0-9-]+)|(?:windsorml-[a-z0-9-]+)|(?:blendednet-[a-z0-9-]+)"
                 r"|(?:openradioss-car[a-z0-9-]*)|(?:drivaerml)|(?:hiliftaeroml)|(?:mixingtank-[a-z0-9-]+))\b")


@dataclass(frozen=True)
class PageRead:
    """One page: its digest, and the ids and architectures the extraction found on it."""
    url: str
    digest: str
    bytes: int
    ids: tuple[str, ...] = ()
    architectures: tuple[str, ...] = ()
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"url": self.url, "sha256": self.digest, "bytes": self.bytes, "ids": list(self.ids),
                "architectures": list(self.architectures), "error": self.error}


@dataclass
class WatchReport:
    """Live pages against the registry and against the snapshot recorded at ``CONTRACT_DATE``."""
    pages: list[PageRead] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    ids_on_pages: tuple[str, ...] = ()
    ids_missing_from_registry: tuple[str, ...] = ()
    ids_no_longer_published: tuple[str, ...] = ()
    architectures_missing: tuple[str, ...] = ()
    changed_pages: tuple[str, ...] = ()
    snapshot_date: str = ""

    @property
    def drift(self) -> bool:
        """Something the registry encodes has changed: this is the part a scheduled job fails on."""
        return bool(self.ids_missing_from_registry or self.ids_no_longer_published or self.architectures_missing)

    @property
    def changed(self) -> bool:
        """A page changed, whether or not the ids did. Worth reading; not by itself a failure."""
        return bool(self.changed_pages)

    @property
    def ok(self) -> bool:
        return not self.drift and not self.unreadable

    def as_dict(self) -> dict[str, Any]:
        return {"schema": "pinneapple-aiphysics-watch/v1", "snapshot_date": self.snapshot_date,
                "pages": [p.as_dict() for p in self.pages], "unreadable": list(self.unreadable),
                "ids_on_pages": list(self.ids_on_pages),
                "ids_missing_from_registry": list(self.ids_missing_from_registry),
                "ids_no_longer_published": list(self.ids_no_longer_published),
                "architectures_missing": list(self.architectures_missing),
                "changed_pages": list(self.changed_pages), "drift": self.drift, "ok": self.ok}

    def __str__(self) -> str:
        lines = [f"aiphysics.org contract, snapshot of {self.snapshot_date or 'unknown date'}"]
        if self.unreadable:
            lines.append("  unreadable: " + ", ".join(self.unreadable))
        lines.append(f"  {len(self.pages)} pages read; {len(self.ids_on_pages)} ids found on them; "
                     f"registry has {len(BENCHMARKS)}")
        for name, values in (("id published but not in the registry", self.ids_missing_from_registry),
                             ("id in the registry but no longer published", self.ids_no_longer_published),
                             ("architecture the page no longer names", self.architectures_missing),
                             ("page changed since the snapshot", self.changed_pages)):
            if values:
                lines.append(f"  {name}: {', '.join(values)}")
        lines.append("  registry agrees with the pages" if not (self.drift or self.changed)
                     else ("  DRIFT: the registry needs an edit" if self.drift else "  pages changed; read them"))
        return "\n".join(lines)


def fetch(url: str, *, timeout: float = 30.0) -> str:
    """The page's text, following the site's redirect to ``www`` (the bare host answers 302)."""
    request = urllib.request.Request(url, headers={"User-Agent": "pinneapple-arena-aiphysics-watch/1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - a fixed, published https URL
        return response.read().decode("utf-8", "replace")


def extract_ids(text: str) -> tuple[str, ...]:
    """The benchmark ids a page lists, in the registry's spelling, without the slugs the platform refuses."""
    found = {match for match in _ID.findall(text)}
    rejected = set(REJECTED)
    cleaned = {_FILE_SUFFIX.sub("", name).rstrip("-") for name in found}
    return tuple(sorted(cleaned - rejected))


def _read(url: str, reader: Any = fetch) -> PageRead:
    try:
        text = reader(url)
    except Exception as error:  # network, 404, TLS: a page that cannot be read is reported, not raised
        return PageRead(url=url, digest="", bytes=0, error=f"{type(error).__name__}: {error}")
    return PageRead(url=url, digest=hashlib.sha256(text.encode("utf-8", "replace")).hexdigest(),
                    bytes=len(text), ids=extract_ids(text),
                    architectures=tuple(name for name in ARCHITECTURES if name in text))


def read_pages(reader: Any = fetch, pages: Iterable[str] = PAGES) -> list[PageRead]:
    return [_read(url, reader) for url in pages]


def load_snapshot(path: str | Path = SNAPSHOT_PATH) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


def check(*, reader: Any = fetch, snapshot: str | Path = SNAPSHOT_PATH, pages: Iterable[str] = PAGES
          ) -> WatchReport:
    """Read the live pages and say what disagrees with the registry and with the recorded snapshot."""
    recorded = load_snapshot(snapshot)
    recorded_pages = {page["url"]: page for page in recorded.get("pages", [])}
    reads = read_pages(reader, pages)
    report = WatchReport(pages=reads, snapshot_date=recorded.get("contract_date", ""))
    report.unreadable = [piece.url for piece in reads if piece.error]
    ids: set[str] = set()
    for piece in reads:
        ids |= set(piece.ids)
    report.ids_on_pages = tuple(sorted(ids))
    report.ids_missing_from_registry = tuple(sorted(ids - set(BENCHMARKS)))
    report.ids_no_longer_published = tuple(sorted(set(BENCHMARKS) - ids)) if ids else ()
    report.architectures_missing = tuple(sorted(
        name for name in ARCHITECTURES
        if not any(name in piece.architectures for piece in reads if not piece.error)))
    report.changed_pages = tuple(piece.url for piece in reads
                                 if not piece.error and recorded_pages.get(piece.url, {}).get("sha256")
                                 not in (None, piece.digest))
    return report


def record(*, reader: Any = fetch, snapshot: str | Path = SNAPSHOT_PATH, contract_date: str | None = None,
           pages: Iterable[str] = PAGES) -> Path:
    """Write the snapshot the check compares against, after a page change has been read and handled."""
    from datetime import date  # noqa: PLC0415 - only record() needs a clock

    reads = read_pages(reader, pages)
    payload = {"schema": "pinneapple-aiphysics-contract-snapshot/v1",
               "contract_date": contract_date or date.today().isoformat(),
               "registry_ids": list(BENCHMARKS), "architectures": list(ARCHITECTURES),
               "pages": [piece.as_dict() for piece in reads]}
    target = Path(snapshot)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pinneapple_arena.aiphysics.watch",
                                     description="Watch the aiphysics.org pages against the registry.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="compare the live pages; exit 1 on drift")
    group.add_argument("--record", action="store_true", help="write the snapshot the check compares against")
    group.add_argument("--json", action="store_true", help="print the check's report as JSON")
    parser.add_argument("--snapshot", default=str(SNAPSHOT_PATH))
    args = parser.parse_args(argv)
    if args.record:
        path = record(snapshot=args.snapshot)
        print(f"snapshot written to {path}")
        return 0
    report = check(snapshot=args.snapshot)
    print(json.dumps(report.as_dict(), indent=2) if args.json else report)
    return 0 if report.ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
