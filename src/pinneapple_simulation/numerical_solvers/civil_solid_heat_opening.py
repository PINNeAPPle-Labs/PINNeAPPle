"""Civil stationary solid conduction with volumetric heat and through opening.

Real 3D rectilinear finite volumes on a conforming solid mask. Constant
isotropic properties, fixed exterior z temperatures and linear inner wall
heat exchange. Illustrative material and BCs, no qualification.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class SolidHeatConfig:
    width_m: float = 0.16
    length_m: float = 0.13
    thickness_m: float = 0.05
    opening_fraction: float = 0.30
    conductivity: float = 4.0
    source_w_m3: float = 600000.0
    inner_h: float = 35.0
    n: int = 4
    opening: bool = True

    def __post_init__(self):
        if (
            not np.isfinite(list(asdict(self).values())).all()
            or min(
                self.width_m, self.length_m, self.thickness_m, self.conductivity, self.source_w_m3
            )
            <= 0
            or not 0.1 <= self.opening_fraction <= 0.5
            or self.inner_h < 0
            or not isinstance(self.n, int)
            or self.n < 2
        ):
            raise ValueError("Invalid illustrative solid domain or thermal data")


def mesh(c):
    a = (1 - c.opening_fraction) / 2
    parts = np.array([0, a, 1 - a, 1])
    e = [
        np.concatenate(
            [
                np.linspace(lo, hi, c.n, endpoint=False)
                for lo, hi in zip(parts[:-1], parts[1:], strict=True)
            ]
            + [parts[-1:]]
        )
        * d
        for d in (c.width_m, c.length_m)
    ]
    e.append(np.linspace(0, c.thickness_m, 2 * c.n + 1))
    x, y, z = e
    mask = np.ones((len(x) - 1, len(y) - 1, len(z) - 1), bool)
    if c.opening:
        mask[c.n : 2 * c.n, c.n : 2 * c.n, :] = False
    ids = np.full(mask.shape, -1, int)
    ids[mask] = np.arange(mask.sum())
    vol = np.diff(x)[:, None, None] * np.diff(y)[None, :, None] * np.diff(z)[None, None, :]
    return x, y, z, mask, ids, vol[mask]


def network(c):
    x, y, z, mask, ids, vol = mesh(c)
    edges = (x, y, z)
    widths = [np.diff(v) for v in edges]
    index = np.argwhere(mask)
    i = []
    j = []
    g = []
    bi = []
    bg = []
    kind = []
    for coord in index:
        t = tuple(coord)
        a = ids[t]
        for axis in range(3):
            area = 1.0
            for k in range(3):
                if k != axis:
                    area *= widths[k][coord[k]]
            for sign in (-1, 1):
                neighbor = coord.copy()
                neighbor[axis] += sign
                inside = 0 <= neighbor[axis] < mask.shape[axis]
                if inside and mask[tuple(neighbor)]:
                    if sign == 1:
                        i.append(a)
                        j.append(ids[tuple(neighbor)])
                        g.append(
                            area
                            * c.conductivity
                            / (0.5 * (widths[axis][coord[axis]] + widths[axis][neighbor[axis]]))
                        )
                elif not inside and axis == 2:
                    bi.append(a)
                    bg.append(2 * c.conductivity * area / widths[axis][coord[axis]])
                    kind.append(0)
                elif inside and c.inner_h > 0:
                    bi.append(a)
                    bg.append(
                        area / (0.5 * widths[axis][coord[axis]] / c.conductivity + 1 / c.inner_h)
                    )
                    kind.append(1)
                # Outer lateral sides and h=0 void wall insulated.
    return (
        x,
        y,
        z,
        mask,
        vol,
        np.asarray(i, int),
        np.asarray(j, int),
        np.asarray(g),
        np.asarray(bi, int),
        np.asarray(bg),
        np.asarray(kind, int),
    )


def solve(c):
    x, y, z, mask, vol, i, j, g, bi, bg, kind = network(c)
    n = len(vol)
    ids = np.arange(n)
    d = np.zeros(n)
    np.add.at(d, bi, bg)
    mat = coo_matrix(
        (np.r_[g, g, -g, -g, d], (np.r_[i, j, i, j, ids], np.r_[i, j, j, i, ids])), shape=(n, n)
    ).tocsr()
    q = c.source_w_m3 * vol
    t = spsolve(mat, q)
    return dict(
        x_edges=x,
        y_edges=y,
        z_edges=z,
        active=mask,
        volume_m3=vol,
        temperature_rise_k=t,
        source_w=q,
        face_i=i,
        face_j=j,
        face_flux_w=g * (t[i] - t[j]),
        boundary_cell=bi,
        boundary_kind=kind,
        boundary_flux_w=bg * t[bi],
    )


def diagnostics(c, t):
    x, y, z, mask, vol, i, j, g, bi, bg, kind = network(c)
    if t.shape != vol.shape or not np.isfinite(t).all():
        raise ValueError("Invalid complete solid temperature field")
    face = g * (t[i] - t[j])
    bf = bg * t[bi]
    q = c.source_w_m3 * vol
    local = -q.copy()
    np.add.at(local, i, face)
    np.add.at(local, j, -face)
    np.add.at(local, bi, bf)
    power = float(q.sum())
    exact_vol = (
        c.width_m * c.length_m * c.thickness_m * (1 - c.opening_fraction**2 if c.opening else 1)
    )
    diss = float(np.dot(g, (t[i] - t[j]) ** 2) + np.dot(bg, t[bi] ** 2))
    work = float(np.dot(q, t))
    zc = (z[:-1] + z[1:]) / 2
    zz = np.broadcast_to(zc[None, None, :], mask.shape)[mask]
    slab = c.source_w_m3 * zz * (c.thickness_m - zz) / (2 * c.conductivity)
    return dict(
        source_w=power,
        cooled_faces_w=float(bf[kind == 0].sum()),
        opening_wall_w=float(bf[kind == 1].sum()),
        volume_relative=abs(float(vol.sum()) - exact_vol) / exact_vol,
        source_relative=abs(power - c.source_w_m3 * exact_vol) / (c.source_w_m3 * exact_vol),
        global_balance_relative=abs(float(bf.sum()) - power) / power,
        local_balance_relative=float(np.sum(abs(local))) / power,
        energy_identity_relative=abs(work - diss) / max(abs(work), diss, 1e-12),
        negativity_relative=max(0.0, float(-t.min())) / max(float(np.max(abs(slab))), 1e-12),
        slab_relative_l2=float(np.sqrt(np.dot(vol, (t - slab) ** 2) / np.dot(vol, slab**2))),
        peak_rise_k=float(t.max()),
        mean_rise_k=float(np.dot(vol, t) / vol.sum()),
    )


def audit(c, r):
    x, y, z, mask, vol, i, j, g, bi, bg, kind = network(c)
    t = r["temperature_rise_k"]
    expected = (
        ("x_edges", x),
        ("y_edges", y),
        ("z_edges", z),
        ("active", mask),
        ("volume_m3", vol),
        ("source_w", c.source_w_m3 * vol),
        ("face_i", i),
        ("face_j", j),
        ("face_flux_w", g * (t[i] - t[j])),
        ("boundary_cell", bi),
        ("boundary_kind", kind),
        ("boundary_flux_w", bg * t[bi]),
    )
    for key, value in expected:
        if not np.array_equal(r[key], value):
            raise ValueError(f"Native solid mesh/source/flux mismatch: {key}")
    return diagnostics(c, t)
