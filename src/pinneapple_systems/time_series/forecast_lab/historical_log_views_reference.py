"""Aggregate-only retrospective daily log-view statistical reference."""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter
from datetime import date

import numpy as np

from pinneapple_systems.time_series.forecast_lab.historical_count_reference import (
    BLOCKS,
    HORIZONS,
    LAGS,
    SOURCE_SHA,
    SOURCE_URL,
    HashingReader,
    windows,
)


def aggregate_views(stream, expected_sha=SOURCE_SHA):
    """Read only date/views for sums, hash actual stream; never save individual rows."""
    wrapped = HashingReader(stream)
    total_views, count = Counter(), Counter()
    with io.TextIOWrapper(
        io.BufferedReader(wrapped), encoding="utf-8", newline=""
    ) as text:
        reader = csv.reader(text)
        header = next(reader)
        date_col, views_col = header.index("trending_date"), header.index("views")
        for row in reader:
            yy, dd, mm = row[date_col].split(".")
            day = date(2000 + int(yy), int(mm), int(dd)).isoformat()
            views = int(row[views_col])
            if views < 0:
                raise ValueError("negative source view count")
            total_views[day] += views
            count[day] += 1
    if wrapped.digest.hexdigest() != expected_sha:
        raise ValueError("pinned source digest mismatch")
    days = np.asarray(sorted(total_views), dtype="U10")
    summed = np.asarray([total_views[d] for d in days], dtype=np.int64)
    totals = np.asarray([count[d] for d in days], dtype=int)
    if not len(days) or np.any(summed <= 0) or np.any(totals > 200):
        raise ValueError("unexpected aggregate views contract")
    return days, summed, totals


def study_views(days, summed, totals):
    if not (
        len(days) == 205
        and int(totals.sum()) == 40949
        and days[0] == "2017-11-14"
        and days[-1] == "2018-06-14"
    ):
        raise ValueError("unexpected pinned aggregate coverage")
    all_days = np.arange(
        days[0],
        (np.datetime64(days[-1]) + np.timedelta64(1, "D")).astype(str),
        dtype="datetime64[D]",
    ).astype("U10")
    values = np.log10(summed.astype(np.float64))
    if not np.isfinite(values).all():
        raise ValueError("nonfinite log aggregates")
    return {
        "observed_days": len(days),
        "missing_days": np.setdiff1d(all_days, days).tolist(),
        "rows": int(totals.sum()),
        "min_log10_views": float(values.min()),
        "max_log10_views": float(values.max()),
        "max_entries": int(totals.max()),
        "windows": {key: len(windows(days, values, key)[0]) for key in BLOCKS},
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


__all__ = [
    "BLOCKS",
    "HORIZONS",
    "LAGS",
    "SOURCE_SHA",
    "SOURCE_URL",
    "aggregate_views",
    "digest",
    "study_views",
    "windows",
]
