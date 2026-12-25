"""Retrospective chronology and algebra controls; fixtures are not training data."""
import numpy as np
import pytest

from pinneapple_systems.time_series.forecast_lab.retrospective_fx_reference import (
    BLOCKS,
    HORIZONS,
    parse_pinned,
    returns,
    windows,
)


def test_unpinned_source_rejected():
    with pytest.raises(ValueError,match="digest"):
        parse_pinned(b"not a source")


def test_log_difference_telescopes():
    x=np.array([1.0,1.2,0.9,1.03])
    np.testing.assert_allclose(returns(x).sum(),100*np.log(x[-1]/x[0]),atol=1e-12)


def test_purged_chronology():
    dates=np.arange(np.datetime64("2014-01-01"),np.datetime64("2021-01-01")).astype("U10")
    # This is strictly a unit-test array, never a historical benchmark dataset.
    values=np.exp(np.sin(np.arange(len(dates))*.05))
    for key,(begin,end) in BLOCKS.items():
        x,y,origins=windows(dates,values,key)
        d=dates[(dates>=begin)&(dates<=end)]
        r=returns(values[(dates>=begin)&(dates<=end)])
        assert origins[0]==d[32]
        index=np.where(d==origins[-1])[0][0]-1
        assert index+max(HORIZONS)<len(r)
        np.testing.assert_array_equal(x[0],r[:32])
        np.testing.assert_array_equal(y[0],r[31+np.asarray(HORIZONS)])
    assert windows(dates,values,"train")[2][-1]<windows(dates,values,"dev")[2][0]
