"""Cell-centred finite-volume heat conduction on rectangular 1D/2D/3D domains.

SI units throughout; temperatures in kelvin. Constant or tabulated temperature-dependent material properties. Explicit integration with adaptive stability bound.
"""
import numpy as np

SIGMA = 5.670374419e-8


def solve_heat(lengths, cells, initial_k, ambient_k, duration_s, *,
               conductivity, density, heat_capacity, h, emissivity=0.0, face_conditions=None, material_table=None):
    """Return final cell temperatures and discrete energy balance per unit depth.

    Convection and radiation per face: (axis, side) -> (ambient K, h, emissivity).
    Side is 0 or -1. Material table rows are [K, W/(m K), J/(kg K)].
    Heat capacity is piecewise constant; density is constant. No phase change. Energy is per unit omitted dimension.
    """
    lengths = np.asarray(lengths, dtype=float)
    raw_cells = np.asarray(cells, dtype=float)
    if lengths.ndim != 1 or lengths.size not in (1, 2, 3) or raw_cells.shape != lengths.shape:
        raise ValueError("Expected matching 1D, 2D or 3D geometry")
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
    faces = {(axis, side): (ambient_k, h, emissivity)
             for axis in range(field.ndim) for side in (0, -1)}
    for key, values in (face_conditions or {}).items():
        if key not in faces:
            raise ValueError('Unknown boundary face')
        a, hc, eps = map(float, values)
        if not np.all(np.isfinite([a, hc, eps])) or a <= 0 or hc < 0 or not 0 <= eps <= 1:
            raise ValueError('Invalid boundary face conditions')
        faces[key] = (a, hc, eps)
    max_k = max(initial_k, *(v[0] for v in faces.values()))
    bound = max(hc + 4 * eps * SIGMA * max_k**3 for _, hc, eps in faces.values())
    dt_max = 0.45 * capacity / (
        2 * conductivity * np.sum(1 / dx**2) + 2 * bound * np.sum(1 / dx))
    # Tabulated volumetric enthalpy, with piecewise constant heat capacity
    # on each temperature interval; conductivity interpolated at cell centres.
    if material_table is not None:
        table = np.asarray(material_table, dtype=float)
        if (table.ndim != 2 or table.shape[1] != 3 or len(table) < 2
                or not np.all(np.isfinite(table)) or np.any(table <= 0)
                or np.any(np.diff(table[:, 0]) <= 0)):
            raise ValueError("Expected increasing rows [K, conductivity, heat_capacity]")
        tk, kk, cp = table.T
        if min(initial_k, *(v[0] for v in faces.values())) < tk[0] or max_k > tk[-1]:
            raise ValueError("Temperature outside material table")
        enthalpy = np.r_[0., np.cumsum(np.diff(tk) * cp[:-1] * density)]
        initial_energy = np.interp(initial_k, tk, enthalpy)
        energy = np.full_like(field, initial_energy)
        dt_max = 0.45 * density * min(cp) / (
            2 * max(kk) * np.sum(1 / dx**2) + 2 * bound * np.sum(1 / dx))
    steps = max(1, int(np.ceil(duration_s / dt_max)))
    if steps > 200000 or steps * int(np.prod(cells)) > 100000000:
        raise ValueError("Explicit solver work limit exceeded")
    dt = duration_s / steps
    energy_in = 0.0
    for _ in range(steps):
        source = np.zeros_like(field)
        local_k = np.interp(field, tk, kk) if material_table is not None else None
        boundary = 0.0
        for axis, spacing in enumerate(dx):
            lo = [slice(None)] * field.ndim
            hi = lo.copy()
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            face_k = conductivity if local_k is None else (
                2 * local_k[lo] * local_k[hi] / (local_k[lo] + local_k[hi]))
            flux = face_k * (field[hi] - field[lo]) / spacing**2
            source[lo] += flux
            source[hi] -= flux
            for side in (0, -1):
                face = [slice(None)] * field.ndim
                face[axis] = side
                face = tuple(face)
                t = field[face]
                a, hc, eps = faces[axis, side]
                q = hc * (a - t) + eps * SIGMA * (a**4 - t**4)
                source[face] += q / spacing
                boundary += float(np.sum(q)) * volume / spacing
        if material_table is None:
            field += dt * source / capacity
        else:
            energy += dt * source
            if np.any(energy < enthalpy[0] - 1e-7) or np.any(energy > enthalpy[-1] + 1e-7):
                raise ValueError('Computed temperature outside material table')
            field = np.interp(energy, enthalpy, tk)
        energy_in += dt * boundary
    stored = (float(np.sum(field - initial_k)) * volume * capacity
              if material_table is None else float(np.sum(energy - initial_energy)) * volume)
    return {"temperature_k": field, "steps": steps, "energy_in_j": energy_in,
            "stored_energy_j": stored,
            "energy_relative_error": abs(stored - energy_in) / max(abs(energy_in), 1.0)}
