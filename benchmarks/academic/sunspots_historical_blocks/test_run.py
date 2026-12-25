import numpy as np
import pytest

from run import BLOCKS, HORIZONS, LAGS, load_source, windows


def test_causal_strict_blocks_and_seasonal_index():
    year = np.arange(1700, 2009)
    values = year.astype(float)
    output = []
    for b in BLOCKS.values():
        x, y, o = windows(year, values, b)
        assert np.min(x) >= b[0] and np.max(y) <= b[1]
        np.testing.assert_array_equal(x[:, -1], o)
        np.testing.assert_array_equal(y, o[:, None] + np.asarray(HORIZONS))
        np.testing.assert_array_equal(
            x[:, np.asarray(HORIZONS) - 11 + LAGS - 1], y - 11
        )
        output.append(set(x.ravel()) | set(y.ravel()))
    assert output[0].isdisjoint(output[1])
    assert output[0].isdisjoint(output[2])
    assert output[1].isdisjoint(output[2])


def test_checksum_tamper(tmp_path):
    path = tmp_path / "sunspots.csv"
    path.write_text("YEAR,SUNACTIVITY\n1700,0\n")
    with pytest.raises(ValueError, match="checksum"):
        load_source(path)
