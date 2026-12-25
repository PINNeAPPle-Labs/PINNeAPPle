"""Experimental 2-D liquid PIC/FLIP on a uniform MAC grid.

Incompressible, inviscid, constant-density liquid in a closed rectangular
tank with stationary free-slip walls and atmospheric air. Air is not solved:
occupied cells are liquid and unoccupied cells impose p=0 at their centers.
Interface location is first-order; no surface tension, viscosity, reseeding,
three-dimensional geometry, or affine/APIC transfer is implied.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class PICFLIPConfig:
    nx: int = 32
    ny: int = 24
    dx: float = 0.04
    density: float = 1000.0
    gravity: tuple[float, float] = (0., -9.81)
    flip_ratio: float = 0.95
    cfl: float = 0.4

    def __post_init__(self):
        if any(not isinstance(n, (int, np.integer)) or n < 4 for n in (self.nx, self.ny)):
            raise ValueError("PIC/FLIP needs integer nx, ny >= 4")
        if (not np.isfinite([self.dx, self.density, self.flip_ratio, self.cfl, *self.gravity]).all()
                or len(self.gravity) != 2 or self.dx <= 0 or self.density <= 0
                or not 0 <= self.flip_ratio <= 1 or not 0 < self.cfl <= 0.5):
            raise ValueError("invalid grid, density, gravity, FLIP ratio or CFL")


def _weights(x, shape, offset, h):
    """Bilinear partition of unity, clamped at the tank edge."""
    q = np.clip(x / h - offset, 0., np.array(shape)-1.)
    i = np.floor(q).astype(int)
    f = q-i
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        ij = np.minimum(i + [a, b], np.array(shape)-1)
        w = (f[:, 0] if a else 1-f[:, 0]) * (f[:, 1] if b else 1-f[:, 1])
        yield (ij[:, 0], ij[:, 1]), w


def _deposit(x, component, mass, shape, offset, h):
    m, mom = np.zeros(shape), np.zeros(shape)
    for idx, w in _weights(x, shape, offset, h):
        np.add.at(m, idx, mass*w)
        np.add.at(mom, idx, mass*w*component)
    return m, mom


def _sample(x, grid, offset, h):
    return sum(w*grid[idx] for idx, w in _weights(x, grid.shape, offset, h))


def _extend(values, known):
    """Nearest known face extension into the air (not a fluid solve)."""
    if not known.any():
        raise RuntimeError("no known grid velocities to extend")
    idx = distance_transform_edt(~known, return_distances=False, return_indices=True)
    return values[tuple(idx)]


def divergence(u, v, h):
    """MAC divergence at cell centers, units 1/s."""
    return (np.diff(u, axis=0)+np.diff(v, axis=1))/h


def _active_faces(liquid):
    nx, ny = liquid.shape
    u, v = np.zeros((nx+1, ny), bool), np.zeros((nx, ny+1), bool)
    u[:-1] |= liquid
    u[1:] |= liquid
    v[:, :-1] |= liquid
    v[:, 1:] |= liquid
    return u, v


def _walls(u, v):
    u[0] = u[-1] = 0
    v[:, 0] = v[:, -1] = 0


def _extend_active(u, v, active):
    au, av = (a.copy() for a in active)
    au[0] = au[-1] = True
    av[:, 0] = av[:, -1] = True
    u, v = _extend(u, au), _extend(v, av)
    _walls(u, v)
    return u, v


def project_mac(u, v, liquid, dx, density, dt):
    """Pressure-project occupied cells. Returns (u, v, gauge pressure).

    Unit grid Laplacian diagonal excludes solid neighbors; air neighbors
    contribute diagonal only (p_air=0). Wall-normal velocity is zero.
    Entirely filled tanks are outside the free-surface pressure contract.
    """
    u, v = np.array(u, dtype=float, copy=True), np.array(v, dtype=float, copy=True)
    liquid = np.asarray(liquid)
    if (liquid.ndim != 2 or liquid.dtype != bool or not liquid.any() or liquid.all()
            or u.shape != (liquid.shape[0]+1, liquid.shape[1])
            or v.shape != (liquid.shape[0], liquid.shape[1]+1)
            or not np.isfinite(u).all() or not np.isfinite(v).all()
            or not np.isfinite([dx, density, dt]).all() or min(dx, density, dt) <= 0):
        raise ValueError("invalid or unsupported MAC free-surface projection")
    _walls(u, v)
    nx, ny = liquid.shape
    cells = np.argwhere(liquid)
    ids = np.full((nx, ny), -1, dtype=int)
    ids[liquid] = np.arange(len(cells))
    row, col, val = [], [], []
    for k, (i, j) in enumerate(cells):
        diag = 0
        for p, q in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
            if 0 <= p < nx and 0 <= q < ny:
                diag += 1
                if liquid[p, q]:
                    row.append(k)
                    col.append(ids[p, q])
                    val.append(-1.)
        row.append(k)
        col.append(k)
        val.append(float(diag))
    matrix = csr_matrix((val, (row, col)), shape=(len(cells), len(cells)))
    rhs = -density*dx**2/dt * divergence(u, v, dx)[liquid]
    pressure = np.zeros_like(liquid, dtype=float)
    pressure[liquid] = spsolve(matrix, rhs)
    if not np.isfinite(pressure).all():
        raise RuntimeError("pressure projection failed")
    au, av = _active_faces(liquid)
    u[1:-1] -= au[1:-1]*dt/(density*dx)*np.diff(pressure, axis=0)
    v[:, 1:-1] -= av[:, 1:-1]*dt/(density*dx)*np.diff(pressure, axis=1)
    _walls(u, v)
    return u, v, pressure


class PICFLIP2D:
    """Particle state and pressure-projected MAC updates; one unit depth.

    Constant mass per particle; phase volume is represented by particle mass,
    not by occupied-cell count. Transport uses midpoint grid advection.
    No particle reseeding or mass correction is performed.
    """
    def __init__(self, config, positions, velocities=None, *, particle_mass):
        self.config = config
        self.positions = np.array(positions, float, copy=True)
        self.velocities = (np.zeros_like(self.positions) if velocities is None
                           else np.array(velocities, float, copy=True))
        self.mass = float(particle_mass)
        self.time = 0.
        self.history = []
        self._validate()

    def _validate(self):
        c = self.config
        if (self.positions.ndim != 2 or self.positions.shape[1] != 2
                or not len(self.positions) or self.velocities.shape != self.positions.shape
                or not np.isfinite(self.positions).all() or not np.isfinite(self.velocities).all()
                or not np.isfinite(self.mass) or self.mass <= 0
                or (self.positions < 0).any() or (self.positions >= np.array([c.nx, c.ny])*c.dx).any()):
            raise ValueError("particles must be finite, positive-mass and inside tank")
        if self._liquid().all():
            raise ValueError("fully filled tank outside free-surface scope")

    @classmethod
    def rectangle(cls, config, width_cells, height_cells, *, particles_per_axis=2):
        """Uniform subcell quadrature in a lower-left liquid rectangle."""
        if (not all(isinstance(x, (int, np.integer)) for x in
                    (width_cells, height_cells, particles_per_axis))
                or not 1 <= width_cells <= config.nx or not 1 <= height_cells <= config.ny
                or particles_per_axis < 1):
            raise ValueError("invalid rectangle seeding")
        h = config.dx / particles_per_axis
        x, y = np.meshgrid((np.arange(width_cells*particles_per_axis)+.5)*h,
                           (np.arange(height_cells*particles_per_axis)+.5)*h, indexing="ij")
        return cls(config, np.column_stack((x.ravel(), y.ravel())),
                   particle_mass=config.density*h*h)

    def _liquid(self):
        c = self.config
        ij = np.floor(self.positions/c.dx).astype(int)
        ij = np.clip(ij, 0, [c.nx-1, c.ny-1])
        m = np.zeros((c.nx, c.ny), bool)
        m[ij[:, 0], ij[:, 1]] = True
        return m

    def _grid(self):
        c = self.config
        mx, px = _deposit(self.positions, self.velocities[:, 0], self.mass,
                          (c.nx+1, c.ny), np.array([0., .5]), c.dx)
        my, py = _deposit(self.positions, self.velocities[:, 1], self.mass,
                          (c.nx, c.ny+1), np.array([.5, 0.]), c.dx)
        u = _extend(np.divide(px, mx, out=np.zeros_like(px), where=mx>0), mx>0)
        v = _extend(np.divide(py, my, out=np.zeros_like(py), where=my>0), my>0)
        _walls(u, v)
        return u, v, (mx.sum(), my.sum()), (px.sum(), py.sum())

    def _sample_grid(self, positions, u, v):
        h = self.config.dx
        return np.column_stack((_sample(positions, u, np.array([0., .5]), h),
                                _sample(positions, v, np.array([.5, 0.]), h)))

    def advance(self, duration, *, max_substeps=10000):
        """Advance duration seconds with a particle/grid CFL bound."""
        if not np.isfinite(duration) or duration <= 0 or not isinstance(max_substeps, int) or max_substeps < 1:
            raise ValueError("invalid duration or substep budget")
        c = self.config
        end = self.time + duration
        for _ in range(max_substeps):
            remaining = end-self.time
            if remaining <= 1e-12*duration:
                return self.history[-1]
            self._validate()
            liquid = self._liquid()
            u, v, m, momentum = self._grid()
            au, av = _active_faces(liquid)
            u, v = _extend_active(u, v, (au, av))
            speed = max(np.max(np.linalg.norm(self.velocities, axis=1)),
                        np.hypot(np.abs(u).max(), np.abs(v).max()))
            g = np.linalg.norm(c.gravity)
            bound = 2*c.cfl*c.dx/(speed + np.sqrt(speed*speed+4*g*c.cfl*c.dx) + 1e-30)
            dt = min(remaining, bound)
            # Retry without modifying particles when a projection produces a faster grid.
            for _retry in range(20):
                up = u + dt*c.gravity[0]*au
                vp = v + dt*c.gravity[1]*av
                _walls(up, vp)
                before = np.max(np.abs(divergence(up, vp, c.dx)[liquid]))
                un, vn, p = project_mac(up, vp, liquid, c.dx, c.density, dt)
                after = np.max(np.abs(divergence(un, vn, c.dx)[liquid]))
                un, vn = _extend_active(un, vn, (au, av))
                pic = self._sample_grid(self.positions, un, vn)
                flip = self.velocities + self._sample_grid(self.positions, un-u, vn-v)
                new_vel = (1-c.flip_ratio)*pic + c.flip_ratio*flip
                new_speed = max(np.max(np.linalg.norm(new_vel, axis=1)),
                                np.hypot(np.abs(un).max(), np.abs(vn).max()))
                if new_speed*dt <= c.cfl*c.dx*(1+1e-12):
                    break
                dt *= .5
            else:
                raise RuntimeError("unable to satisfy projected CFL")
            limit = np.array([c.nx, c.ny])*c.dx
            eps = c.dx*1e-9
            mid = np.clip(self.positions + .5*dt*pic, eps, limit-eps)
            trial = self.positions + dt*self._sample_grid(mid, un, vn)
            collision = (trial < eps) | (trial > limit-eps)
            new_pos = np.clip(trial, eps, limit-eps)
            new_vel[collision] = 0.
            self.positions, self.velocities = new_pos, new_vel
            self.time += dt
            self.pressure, self.u, self.v = p, un, vn
            self.history.append({"time_s": self.time, "dt_s": dt,
                                 "mass_kg": self.mass*len(self.positions),
                                 "p2g_mass_error_kg": max(abs(x-self.mass*len(self.positions)) for x in m),
                                 "p2g_momentum_kg_m_s": tuple(float(x) for x in momentum),
                                 "particle_momentum_kg_m_s": tuple(self.mass*self.velocities.sum(axis=0)),
                                 "divergence_before_1_s": float(before), "divergence_after_1_s": float(after),
                                 "projected_cfl": float(new_speed*dt/c.dx),
                                 "wall_collisions": int(collision.any(axis=1).sum())})
        if end-self.time <= 1e-12*duration:
            return self.history[-1]
        raise RuntimeError("PIC/FLIP substep budget exhausted; state is only partially advanced")
