"""Cell-centred finite-volume heat conduction on rectangular 1D/2D domains.

SI units throughout; temperatures in kelvin. Constant material properties
per run. Explicit integration with adaptive stability bound.
"""
import numpy as np

SIGMA = 5.670374419e-8


def solve_heat(lengths, cells, initial_k, ambient_k, duration_s, *,
               conductivity, density, heat_capacity, h, emissivity=0.0):
    """Return final cell temperatures and discrete energy balance per unit depth.

    Uniform convection and radiation on all external faces. No phase change.
    """
    lengths = np.asarray(lengths, dtype=float)
    raw_cells = np.asarray(cells, dtype=float)
    if lengths.ndim != 1 or lengths.size not in (1, 2) or raw_cells.shape != lengths.shape:
        raise ValueError("Expected matching 1D or 2D geometry")
    vals = np.r_[lengths, raw_cells, initial_k, ambient_k, duration_s,
                 conductivity, density, heat_capacity, h, emissivity]
    if not np.all(np.isfinite(vals)):
        raise ValueError("Inputs must be finite")
    if (np.any(lengths <= 0) or np.any(raw_cells < 3)
            or np.any(raw_cells > 200) or np.any(raw_cells != np.floor(raw_cells))
            or min(initial_k, ambient_k, conductivity, density, heat_capacity) <= 0
            or min(duration_s, h, emissivity) < 0 or emissivity > 1):
        raise ValueError("Invalid thermal inputs")
    cells = raw_cells.astype(int)
    dx = lengths / cells
    capacity = density * heat_capacity
    volume = float(np.prod(dx))
    field = np.full(tuple(cells), initial_k, dtype=float)
    bound = h + 4 * emissivity * SIGMA * max(initial_k, ambient_k)**3
    dt_max = 0.45 * capacity / (
        2 * conductivity * np.sum(1 / dx**2) + 2 * bound * np.sum(1 / dx))
    steps = max(1, int(np.ceil(duration_s / dt_max)))
    if steps > 200000 or steps * int(np.prod(cells)) > 100000000:
        raise ValueError("Explicit solver work limit exceeded")
    dt = duration_s / steps
    energy_in = 0.0
    for _ in range(steps):
        source = np.zeros_like(field)
        boundary = 0.0
        for axis, spacing in enumerate(dx):
            lo = [slice(None)] * field.ndim
            hi = lo.copy()
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            flux = conductivity * (field[hi] - field[lo]) / spacing**2
            source[lo] += flux
            source[hi] -= flux
            for side in (0, -1):
                face = [slice(None)] * field.ndim
                face[axis] = side
                face = tuple(face)
                t = field[face]
                q = h * (ambient_k - t) + emissivity * SIGMA * (ambient_k**4 - t**4)
                source[face] += q / spacing
                boundary += float(np.sum(q)) * volume / spacing
        field += dt * source / capacity
        energy_in += dt * boundary
    stored = float(np.sum(field - initial_k)) * volume * capacity
    return {"temperature_k": field, "steps": steps, "energy_in_j": energy_in,
            "stored_energy_j": stored,
            "energy_relative_error": abs(stored - energy_in) / max(abs(energy_in), 1.0)}
