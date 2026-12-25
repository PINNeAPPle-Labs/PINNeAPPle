"""Native 3D staggered finite-volume incompressible channel in SI units.

A Cartesian liquid-filled laboratory slot with periodic x/z and stationary
impermeable no-slip y walls. No open boundary, compressible flow, turbulence
closure, moving geometry or empirical qualification. Pressure is periodic
with zero-mean gauge; uniform pressure drive is represented by body acceleration.
All three face velocity components are evolved in conservative flux form.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct, fftn, idct, ifftn

Faces = tuple[np.ndarray, np.ndarray, np.ndarray]
Force = Callable[[float, tuple[np.ndarray, np.ndarray, np.ndarray]], Faces]


@dataclass(frozen=True)
class WallChannelConfig:
    shape: tuple[int, int, int] = (16, 16, 16)
    lengths_m: tuple[float, float, float] = (1.0, 1.0, 1.0)
    density_kg_m3: float = 1000.0
    viscosity_pa_s: float = 10.0
    duration_s: float = 0.1
    steps: int = 50
    drive_m_s2: tuple[float, float, float] = (0.001, 0.0, 0.0)
    projection_rtol: float = 1e-9
    momentum_rtol: float = 1e-8
    record_every: int = 10

    def __post_init__(self):
        if len(self.shape) != 3 or any(type(n) is not int or n < 4 for n in self.shape):
            raise ValueError("Three integer grid sizes >= 4 required")
        if np.prod(self.shape, dtype=np.float64) > 262144:
            raise ValueError("Native CPU laboratory grid limited to 262144 cells")
        scalars = (*self.lengths_m, self.density_kg_m3, self.viscosity_pa_s,
                   self.duration_s, self.projection_rtol, self.momentum_rtol)
        if len(self.lengths_m) != 3 or not all(np.isfinite(v) and v > 0 for v in scalars):
            raise ValueError("Positive finite SI properties, dimensions, duration and tolerances required")
        if len(self.drive_m_s2) != 3 or not np.isfinite(self.drive_m_s2).all():
            raise ValueError("Finite acceleration vector required")
        if not (type(self.steps) is int and 1 <= self.steps <= 20000
                and type(self.record_every) is int and self.record_every > 0):
            raise ValueError("Positive time grid and record interval required")
        records = 2 + (self.steps-1)//self.record_every
        if records * np.prod(self.shape, dtype=np.float64) > 2_000_000:
            raise ValueError("Requested field history exceeds CPU storage limit; increase record_every")
        if self.projection_rtol > 1e-5 or self.momentum_rtol > 1e-4:
            raise ValueError("Numerical balance tolerances are too loose for this solver")
        if 2*self.nu*self.dt*sum(1/h**2 for h in self.spacing) > 0.4:
            raise ValueError("Explicit diffusion screen exceeded: reduce time step")

    @property
    def spacing(self):
        return tuple(length/n for length, n in zip(self.lengths_m, self.shape, strict=True))

    @property
    def dt(self):
        return self.duration_s/self.steps

    @property
    def nu(self):
        return self.viscosity_pa_s/self.density_kg_m3


@dataclass(frozen=True)
class WallChannelResult:
    coordinates_m: np.ndarray
    vertices_m: np.ndarray
    hex_cells: np.ndarray
    face_coordinates_m: tuple[np.ndarray, np.ndarray, np.ndarray]
    times_s: np.ndarray
    velocity_m_s: np.ndarray
    pressure_pa: np.ndarray
    faces_m_s: Faces
    diagnostics: dict[str, np.ndarray]
    initial_projection_relative: float


def _coordinates(c, comp=None):
    return np.stack(np.meshgrid(*[
        np.arange(n + int(d == 1 and comp == 1))*h if comp == d
        else (np.arange(n)+.5)*h
        for d, (n, h) in enumerate(zip(c.shape, c.spacing, strict=True))
    ], indexing="ij"), axis=-1)


def _mesh(c):
    shape = tuple(n+1 for n in c.shape)
    nodes = np.stack(np.meshgrid(*[np.arange(n+1)*h for n,h in zip(c.shape,c.spacing, strict=True)],
                                 indexing="ij"), axis=-1).reshape(-1, 3)
    ids = np.arange(len(nodes)).reshape(shape)
    offsets = ((0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1))
    cells = np.stack([ids[tuple(slice(o,o+n) for o,n in zip(off,c.shape,strict=True))]
                      for off in offsets],axis=-1).reshape(-1,8)
    return nodes,cells


def _wall_zero(v):
    v[:, 0, :] = 0
    v[:, -1, :] = 0


def _y_faces(q):
    """Interpolate a y-cell-centered tangential quantity to wall faces."""
    f = np.zeros((q.shape[0], q.shape[1]+1, q.shape[2]), dtype=q.dtype)
    f[:, 1:-1, :] = .5*(q[:, 1:, :]+q[:, :-1, :])
    return f


def _divergence(q, h):
    return ((np.roll(q[0], -1, axis=0)-q[0])/h[0]+np.diff(q[1],axis=1)/h[1]
            +(np.roll(q[2],-1,axis=2)-q[2])/h[2])


def _gradient(p, h):
    gy = np.zeros((p.shape[0],p.shape[1]+1,p.shape[2]))
    gy[:,1:-1,:] = np.diff(p,axis=1)/h[1]
    return (p-np.roll(p,1,axis=0))/h[0],gy,(p-np.roll(p,1,axis=2))/h[2]


def _laplacian(q, i, h):
    out = sum((np.roll(q,1,axis=d)+np.roll(q,-1,axis=d)-2*q)/h[d]**2 for d in (0,2))
    out[:,1:-1,:] += (q[:,2:,:]+q[:,:-2,:]-2*q[:,1:-1,:])/h[1]**2
    if i == 1:
        _wall_zero(out)
    else:
        out[:,0,:] += (q[:,1,:]-3*q[:,0,:])/h[1]**2
        out[:,-1,:] += (q[:,-2,:]-3*q[:,-1,:])/h[1]**2
    return out


def _advection(q, h):
    """Centered conservative momentum flux differences on staggered dual CVs."""
    out = []
    for i, a in enumerate(q):
        conv = np.zeros_like(a)
        for d in (0,2):
            transported = .5*(a+np.roll(a,-1,axis=d))
            if i == d:
                transporting = transported
            else:
                f = np.roll(q[d],-1,axis=d)
                transporting = _y_faces(f) if i == 1 else .5*(f+np.roll(f,1,axis=i))
            flux = transporting*transported
            conv += (flux-np.roll(flux,1,axis=d))/h[d]
        if i == 1:
            flux = (.5*(a[:,1:,:]+a[:,:-1,:]))**2
            conv[:,1:-1,:] += np.diff(flux,axis=1)/h[1]
            _wall_zero(conv)
        else:
            flux = _y_faces(a)*.5*(q[1]+np.roll(q[1],1,axis=i))
            conv += np.diff(flux,axis=1)/h[1]
        out.append(conv)
    return tuple(out)


def _cell_velocity(q):
    return np.stack((.5*(q[0]+np.roll(q[0],-1,axis=0)),
                     .5*(q[1][:,1:,:]+q[1][:,:-1,:]),
                     .5*(q[2]+np.roll(q[2],-1,axis=2))),axis=-1)


def _norm(q):
    return max(float(np.max(np.abs(a))) for a in q)


def _energy(q, density, volume):
    return .5*density*volume*sum(float(np.sum(a*a)) for a in q)


def _inner(q,f,volume):
    # Boundary y-normal values are zero: no half-dual-volume contribution.
    return volume*sum(float(np.sum(a*b)) for a,b in zip(q,f,strict=True))


class WallChannelFV:
    """Reusable structured-grid native solver and conservative operators."""

    def __init__(self, config: WallChannelConfig):
        self.config = config
        c = config
        self.coordinates = _coordinates(c)
        self.face_coordinates = tuple(_coordinates(c,i) for i in range(3))
        eig = []
        for d,(n,h) in enumerate(zip(c.shape,c.spacing,strict=True)):
            angle = np.pi*np.arange(n)/(2*n if d == 1 else n)
            shape = [1,1,1]
            shape[d] = n
            eig.append((-4*np.sin(angle)**2/h**2).reshape(shape))
        self._eigenvalues = eig[0]+eig[1]+eig[2]
        self._eigenvalues[0,0,0] = 1.0
        self._volume = float(np.prod(c.spacing))

    def _faces(self, values):
        if len(values) != 3:
            raise ValueError("Three staggered velocity components required")
        q = tuple(np.array(a, dtype=float, copy=True) for a in values)
        if any(a.shape != b.shape[:-1] or not np.isfinite(a).all()
               for a,b in zip(q,self.face_coordinates,strict=True)):
            raise ValueError("Nonfinite or invalid staggered face array")
        return q

    def project(self, q):
        """Orthogonal staggered pressure projection, with explicit mean gauge."""
        c = self.config
        q = self._faces(q)
        if np.any(q[1][:, (0,-1), :] != 0):
            raise ValueError("Wall-normal projection inputs must vanish at the walls")
        b = _divergence(q,c.spacing)
        scale = _norm(q)*sum(1/h for h in c.spacing)
        compatibility = abs(float(b.mean()))
        if compatibility > c.projection_rtol*max(scale,1e-30):
            raise RuntimeError("Incompatible net flux for closed periodic pressure solve")
        hat = fftn(dct(b,axis=1,type=2,norm="ortho"),axes=(0,2))
        hat /= self._eigenvalues
        hat[0,0,0] = 0
        p = idct(ifftn(hat,axes=(0,2)).real,axis=1,type=2,norm="ortho")
        p -= p.mean()
        gp = _gradient(p,c.spacing)
        corrected = tuple(a-g for a,g in zip(q,gp,strict=True))
        divergence = float(np.max(np.abs(_divergence(corrected,c.spacing))))
        relative = divergence/max(scale,1e-30)
        if not np.isfinite(relative) or relative > c.projection_rtol:
            raise RuntimeError("Pressure projection failed discrete divergence tolerance")
        return corrected,p,relative

    def _screen(self,q):
        c = self.config
        cfl = c.dt*sum(float(np.max(np.abs(a)))/h for a,h in zip(q,c.spacing,strict=True))
        cell_re = max(float(np.max(np.abs(a)))*h/c.nu for a,h in zip(q,c.spacing,strict=True))
        if not np.isfinite([cfl,cell_re]).all() or cfl > .4 or cell_re > 2.0:
            raise RuntimeError("Outside explicit low-cell-Re/CFL scope: refine mesh or time step")
        return cfl,cell_re

    def _rhs(self,q,t,force):
        c = self.config
        if force is None:
            f = tuple(np.full(x.shape[:-1], a) for x,a in zip(self.face_coordinates,c.drive_m_s2,strict=True))
        else:
            f = self._faces(force(t,self.face_coordinates))
        _wall_zero(f[1])  # wall reaction, not a prescribed wall-normal acceleration
        adv = _advection(q,c.spacing)
        diff = tuple(c.nu*_laplacian(a,i,c.spacing) for i,a in enumerate(q))
        raw = tuple(b+d-a for b,d,a in zip(f,diff,adv,strict=True))
        _wall_zero(raw[1])
        acceleration,p,projection = self.project(raw)
        # Evaluate actual discrete projected momentum and energy transfers.
        convection_power = -c.density_kg_m3*_inner(q,adv,self._volume)
        viscous_power = c.density_kg_m3*_inner(q,diff,self._volume)
        force_power = c.density_kg_m3*_inner(q,f,self._volume)
        pressure_power = -c.density_kg_m3*_inner(q,_gradient(p,c.spacing),self._volume)
        return acceleration,p*c.density_kg_m3,projection,(convection_power,viscous_power,force_power,pressure_power)

    def solve(self, *, initial: Faces | None = None, force: Force | None = None):
        c = self.config
        q = (tuple(np.zeros(x.shape[:-1]) for x in self.face_coordinates) if initial is None
             else self._faces(initial))
        if np.any(q[1][:, (0,-1), :] != 0):
            raise ValueError("Initial wall-normal velocity must be exactly zero")
        start = q
        q,_,_ = self.project(q)
        initial_change = _norm(tuple(a-b for a,b in zip(q,start,strict=True)))/max(_norm(start),1e-30)
        history = [[] for _ in range(3)]
        pressure = []
        cell = []
        times = []
        diagnostics = {key: [] for key in ("time_s","cfl","cell_reynolds","divergence_max_s_inv",
                           "projection_relative","momentum_step_relative","kinetic_energy_j",
                           "convection_power_w","viscous_power_w","body_force_power_w","pressure_power_w",
                           "midpoint_energy_defect_relative")}

        k1,p1,proj1,_ = self._rhs(q,0.0,force)

        def record(t,q,p):
            times.append(t)
            for hist,a in zip(history,q,strict=True):
                hist.append(a.copy())
            cell.append(_cell_velocity(q))
            pressure.append(p.copy())

        record(0.,q,p1)
        for step in range(c.steps):
            t = step*c.dt
            cfl1,re1 = self._screen(q)
            mid = tuple(a+.5*c.dt*b for a,b in zip(q,k1,strict=True))
            cfl2,re2 = self._screen(mid)
            k2,_,proj2,powers2 = self._rhs(mid,t+.5*c.dt,force)
            nxt = tuple(a+c.dt*b for a,b in zip(q,k2,strict=True))
            cfl3,re3 = self._screen(nxt)
            deriv = tuple((b-a)/c.dt for a,b in zip(q,nxt,strict=True))
            defect = _norm(tuple(a-b for a,b in zip(deriv,k2,strict=True)))
            momentum = defect/max(_norm(k2),_norm(q)/c.dt,1e-30)
            divergence = float(np.max(np.abs(_divergence(nxt,c.spacing))))
            scale = _norm(nxt)*sum(1/h for h in c.spacing)
            if (not np.isfinite([momentum,divergence]).all() or momentum > c.momentum_rtol
                    or divergence > c.projection_rtol*max(scale,1e-30)):
                raise RuntimeError("Discrete momentum or incompressibility tolerance failed")
            e0,e1 = _energy(q,c.density_kg_m3,self._volume),_energy(nxt,c.density_kg_m3,self._volume)
            midpoint_work = c.dt*sum(powers2)
            energy_defect = abs(e1-e0-midpoint_work)/max(abs(e1),abs(e0),abs(midpoint_work),1e-30)
            for key,value in zip(diagnostics, (t+c.dt,max(cfl1,cfl2,cfl3),max(re1,re2,re3),divergence,
                   max(proj1,proj2),momentum,e1,*powers2,energy_defect),strict=True):
                diagnostics[key].append(value)
            q = nxt
            k1,p1,proj1,_ = self._rhs(q,t+c.dt,force)
            if (step+1)%c.record_every == 0 or step+1 == c.steps:
                record(t+c.dt,q,p1)
        vertices,cells = _mesh(c)
        return WallChannelResult(self.coordinates,vertices,cells,self.face_coordinates,np.asarray(times),
                                 np.asarray(cell),np.asarray(pressure),tuple(np.asarray(h) for h in history),
                                 {k:np.asarray(v) for k,v in diagnostics.items()},initial_change)


def solve_wall_channel(config: WallChannelConfig | None = None, *, initial: Faces | None = None,
                       force: Force | None = None) -> WallChannelResult:
    """Solve the native wall-aligned 3D FV channel; no external CFD engine.

    Provide one acceleration array per staggered component using force(t,
    face_coordinates_m). A callback replaces the configured constant drive.
    Pressure is in Pa with zero mean; velocity faces and cell averages are in
    m/s. The initial incompressible projection adjustment is reported.
    """
    return WallChannelFV(config or WallChannelConfig()).solve(initial=initial,force=force)
