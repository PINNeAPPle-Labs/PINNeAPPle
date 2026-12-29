"""Select revisions known at prediction time, independently of the target date."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any


def _instant(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("expected an aware datetime")
    return value.astimezone(timezone.utc)


def known_revisions(
    records: Iterable[Mapping[str, Any]], cutoff: datetime
) -> dict[str, Mapping[str, Any]]:
    """Return the latest visible record per key, including ties with cutoff.

    Records must carry key, published_at and received_at. Both clocks must
    be known. A late backfill cannot replace a newer publication. Reject
    ambiguous visible revisions rather than relying on input order.
    """
    now = _instant(cutoff)
    visible = {}
    seen = set()
    for row in records:
        key = row.get("key")
        if not isinstance(key, str) or not key.strip():
            raise ValueError("missing revision key")
        publication = _instant(row.get("published_at"))
        receipt = _instant(row.get("received_at"))
        if max(publication, receipt) > now:
            continue
        if (key, publication) in seen:
            raise ValueError("ambiguous publication time")
        seen.add((key, publication))
        if key not in visible or publication > visible[key][0]:
            visible[key] = (publication, row)
    return {key: pair[1] for key, pair in visible.items()}
