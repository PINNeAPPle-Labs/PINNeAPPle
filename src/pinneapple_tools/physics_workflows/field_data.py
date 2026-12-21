"""Local 3W Parquet and GeoSlicer label-map interchange."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def read_3w(path, *, sensors):
    """Read one 3W v2 instance. Keep timestamps and nullable labels, never impute."""
    import pandas as pd

    if isinstance(sensors, str):
        raise ValueError("Provide a sequence of sensor names")
    names = list(sensors)
    if not names or len(names) != len(set(names)) or set(names) & {"class", "state", "timestamp"}:
        raise ValueError("Choose unique sensor columns without labels or timestamps")
    frame = pd.read_parquet(Path(path), engine="pyarrow", columns=names + ["class", "state"])
    index = frame.index
    if (frame.empty or not isinstance(index, pd.DatetimeIndex) or index.hasnans
            or not index.is_monotonic_increasing or not index.is_unique):
        raise ValueError("Expected strictly increasing 3W timestamps")
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame):
        raise ValueError("Expected numeric sensors and labels")
    return frame[names], frame[["class", "state"]].astype("Int64")


def windows_3w(path, *, sensors, length, stride=1, horizon=0):
    """Yield (target timestamp, feature matrix, class) for complete 1 Hz windows."""
    if not all(isinstance(i, int) for i in (length, stride, horizon)) or min(length, stride) < 1 or horizon < 0:
        raise ValueError("Invalid window, stride or horizon")
    x, labels = read_3w(path, sensors=sensors)
    values = x.to_numpy(dtype=float, na_value=np.nan)
    targets = labels["class"].to_numpy(dtype=float, na_value=np.nan)
    gaps = np.r_[0, np.cumsum(np.diff(x.index.to_numpy(dtype="datetime64[ns]")) != np.timedelta64(1, "s"))]
    for start in range(0, len(x) - length - horizon + 1, stride):
        target = start + length - 1 + horizon
        window = values[start:start+length]
        if gaps[target] == gaps[start] and np.isfinite(targets[target]) and np.isfinite(window).all():
            yield x.index[target], window.copy(), int(targets[target])


@dataclass
class RockVolume:
    labels: np.ndarray
    directions: np.ndarray
    origin: np.ndarray
    space: str
    units: tuple

    def world(self, ijk):
        """Map voxel indices to the declared NRRD space, without axis flips."""
        return np.asarray(ijk) @ self.directions + self.origin

    def porosity(self, *, pore, solid):
        """Exclude all labels outside the selected two phases."""
        if pore == solid:
            raise ValueError("Pore and solid phases must differ")
        n = np.count_nonzero(self.labels == pore)
        total = n + np.count_nonzero(self.labels == solid)
        if not total:
            raise ValueError("Selected phases absent")
        return n / total


def read_rock(path):
    """Read an attached scalar 3D NRRD label map exported by GeoSlicer."""
    import nrrd

    with Path(path).open("rb") as stream:
        header = nrrd.read_header(stream)
        if "data file" in header or "datafile" in header or header["dimension"] != 3:
            raise ValueError("Expected an attached three-dimensional NRRD")
        axes = np.asarray(header.get("space directions"), dtype=float)
        origin = np.asarray(header.get("space origin"), dtype=float)
        if (axes.shape != (3, 3) or origin.shape != (3,) or not np.isfinite(axes).all()
                or not np.isfinite(origin).all() or np.linalg.matrix_rank(axes) < 3):
            raise ValueError("Missing or invalid NRRD spatial metadata")
        data = nrrd.read_data(header, stream, index_order="F")
    if not np.issubdtype(data.dtype, np.integer):
        raise ValueError("Export an integer label map, not raw CT intensities")
    return RockVolume(data, axes, origin, header.get("space", "unknown"), tuple(header.get("space units", ())))
