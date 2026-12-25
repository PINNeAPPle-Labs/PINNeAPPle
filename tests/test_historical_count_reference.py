"""Aggregate extraction and calendar chronology controls; test fixture not campaign data."""
import hashlib
import io

import numpy as np
import pytest

from pinneapple_systems.time_series.forecast_lab import historical_count_reference as ref


def test_unpinned_bytes_rejected():
    with pytest.raises(ValueError,match="digest"):
        ref.aggregate(io.BytesIO(b"trending_date,category_id\n17.14.11,24\n"))


def test_privacy_minimized_aggregation(monkeypatch):
    # Synthetic unit-test-only aggregate counts; no individual content or identifiers.
    lines=["trending_date,category_id,irrelevant"]
    for day in np.arange(np.datetime64("2017-11-14"),np.datetime64("2018-03-01")):
        y,m,d=str(day).split("-")
        lines.append(f"{y[-2:]}.{d}.{m},24,ignored")
        lines.append(f"{y[-2:]}.{d}.{m},1,ignored")
    raw=("\n".join(lines)+"\n").encode()
    monkeypatch.setattr(ref,"SOURCE_SHA",hashlib.sha256(raw).hexdigest())
    days,count,total=ref.aggregate(io.BytesIO(raw))
    assert len(days)>100
    assert np.all(count==1)
    assert np.all(total==2)


def test_strict_calendar_purge():
    days=np.arange(np.datetime64("2017-11-14"),np.datetime64("2018-06-15")).astype("U10")
    days=days[days!="2018-01-10"]
    counts=np.arange(len(days))
    for key,(lo,hi) in ref.BLOCKS.items():
        x,y,origin=ref.windows(days,counts,key)
        assert len(x)==len(y)==len(origin)
        for i,d in enumerate(origin):
            t=np.where(days==d)[0][0]
            selected=days[t-ref.LAGS+1:t+max(ref.HORIZONS)+1]
            assert selected[0]>=lo and selected[-1]<=hi
            assert np.all(np.diff(selected.astype("datetime64[D]").astype(int))==1)
            np.testing.assert_array_equal(x[i],counts[t-ref.LAGS+1:t+1])
            np.testing.assert_array_equal(y[i],counts[t+np.asarray(ref.HORIZONS)])
