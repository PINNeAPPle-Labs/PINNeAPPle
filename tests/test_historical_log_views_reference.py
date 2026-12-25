import hashlib
import io

import numpy as np
import pytest

from pinneapple_systems.time_series.forecast_lab.historical_log_views_reference import (
    BLOCKS,
    HORIZONS,
    LAGS,
    aggregate_views,
    windows,
)


def test_aggregate_only_and_digest():
    raw = b"trending_date,views\n17.14.11,100\n17.14.11,50\n17.15.11,10\n"
    sha = hashlib.sha256(raw).hexdigest()
    dates, values, counts = aggregate_views(io.BytesIO(raw), sha)
    assert dates.tolist() == ["2017-11-14", "2017-11-15"]
    assert values.tolist() == [150, 10]
    assert counts.tolist() == [2, 1]
    with pytest.raises(ValueError, match="digest mismatch"):
        aggregate_views(io.BytesIO(raw), "0" * 64)


def test_strict_causal_calendar_and_weekly_baseline():
    dates = np.arange("2017-11-14", "2018-06-15", dtype="datetime64[D]").astype("U10")
    vals = np.arange(len(dates), dtype=float)
    used = []
    for key in BLOCKS:
        x, y, o = windows(dates, vals, key)
        np.testing.assert_array_equal(x[:, -1], np.searchsorted(dates, o))
        np.testing.assert_array_equal(y, x[:, -1:] + np.asarray(HORIZONS))
        np.testing.assert_array_equal(x[:, np.asarray(HORIZONS) - 7 + LAGS - 1], y - 7)
        used.append(set(x.ravel()) | set(y.ravel()))
    assert (
        used[0].isdisjoint(used[1])
        and used[0].isdisjoint(used[2])
        and used[1].isdisjoint(used[2])
    )
    mask = dates != "2018-01-01"
    x, y, o = windows(dates[mask], vals[mask], "train")
    assert np.all(np.diff(x, axis=1) == 1)
    np.testing.assert_array_equal(y, x[:, -1:] + np.asarray(HORIZONS))
