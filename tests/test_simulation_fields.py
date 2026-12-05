import numpy as np
import pytest
from pinneapple.simulation_fields import read_fields


def test_npz(tmp_path):
    path = tmp_path / "case.npz"
    np.savez(path, U=np.ones((4, 3)), p=np.arange(4))
    result = read_fields(path, fields={"velocity": "U", "pressure": "p"})
    assert result["velocity"].shape == (4, 3)
    np.testing.assert_array_equal(result["pressure"], np.arange(4))
    with pytest.raises(KeyError):
        read_fields(path, fields={"missing": "unknown"})


def test_csv(tmp_path):
    path = tmp_path / "case.csv"
    path.write_text("x,p\n1,2\n3,4\n")
    np.testing.assert_array_equal(read_fields(path, fields={"pressure": "p"})["pressure"], [2, 4])


def test_hdf5(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "case.h5"
    with h5py.File(path, "w") as f:
        f["fields/U"] = np.ones((3, 2))
    assert read_fields(path, fields={"velocity": "fields/U"})["velocity"].shape == (3, 2)


def test_nonfinite(tmp_path):
    path = tmp_path / "case.npz"
    np.savez(path, p=[np.nan])
    with pytest.raises(ValueError):
        read_fields(path, fields={"pressure": "p"})
