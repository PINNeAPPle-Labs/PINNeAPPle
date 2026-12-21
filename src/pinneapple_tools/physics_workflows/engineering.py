"""Optional numerical providers. Inputs are SI unless an argument specifies otherwise."""
from dataclasses import dataclass

import numpy as np


def _finite(values):
    data = np.asarray(values, dtype=float)
    if not data.size or not np.isfinite(data).all():
        raise ValueError("Expected nonempty finite data")
    return data


@dataclass
class SnapshotPOD:
    """SimulAI basis fitted only to training snapshots, with the original field shape."""
    basis: object
    shape: tuple
    rank: int

    def encode(self, snapshots):
        data = _finite(snapshots)
        if data.shape[1:] != self.shape:
            raise ValueError("Snapshot shape differs from the training grid")
        return _finite(self.basis.project(data=data.reshape(len(data), -1)))

    def decode(self, coefficients):
        data = _finite(coefficients)
        if data.ndim != 2 or data.shape[1] != self.rank:
            raise ValueError("Expected one row of modal coefficients per snapshot")
        fields = self.basis.reconstruct(projected_data=data)
        return _finite(fields).reshape((len(data), *self.shape))


def fit_pod(train, rank):
    """Fit centered POD on [samples, ...field dimensions] with SimulAI."""
    data = _finite(train)
    if data.ndim < 2 or not isinstance(rank, int) or not 1 <= rank <= min(len(data)-1, data[0].size):
        raise ValueError("Invalid rank for centered snapshots")
    from simulai.rom import POD

    basis = POD(config={"n_components": rank, "svd_solver": "full"})
    basis.fit(data=data.reshape(len(data), -1))
    return SnapshotPOD(basis, data.shape[1:], rank)


def rotor_modes(rotor, *, rpm, modes=3):
    """Return ROSS modal frequencies in Hz and dimensionless damping ratios."""
    if not np.isfinite(rpm) or rpm < 0 or not isinstance(modes, int) or modes < 1:
        raise ValueError("Expected nonnegative rpm and a positive mode count")
    result = rotor.run_modal(speed=float(rpm) * np.pi / 30, num_modes=2 * modes)
    wn, wd, damping = (_finite(v)[:modes] for v in (result.wn, result.wd, result.damping_ratio))
    if any(v.shape != (modes,) for v in (wn, wd, damping)):
        raise ValueError("ROSS returned fewer modes than requested")
    return {"rpm": float(rpm), "natural_hz": wn / (2*np.pi), "damped_hz": wd / (2*np.pi),
            "damping_ratio": damping}


def prism_gravity(points_m, prisms_m, density_kg_m3):
    """Harmonica downward gravity in mGal. Coordinates are east, north, up."""
    xyz = _finite(points_m)
    bounds = _finite(prisms_m)
    rho = _finite(density_kg_m3).reshape(-1)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or bounds.shape != (rho.size, 6):
        raise ValueError("Expected [N,3] points and [M,6] prisms with M densities")
    if np.any(bounds[:, ::2] >= bounds[:, 1::2]):
        raise ValueError("Expected west < east, south < north, bottom < top")
    from harmonica import prism_gravity as gravity

    return _finite(gravity(tuple(xyz.T), bounds, rho, field="g_z", parallel=False)).reshape(-1)
