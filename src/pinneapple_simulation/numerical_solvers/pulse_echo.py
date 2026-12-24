"""Civilian 2-D heterogeneous scalar pressure-wave pulse-echo reference.

Conservative staggered pressure/particle velocity FDTD with rigid reflecting
walls and matched homogeneous reference. Fluid-equivalent longitudinal scalar
model only, not elastic shear/mode conversion, crack mechanics, attenuative
transducer calibration, probability of detection or field qualification.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LIMITATIONS = (
    "2-D scalar longitudinal pressure/velocity acoustics, fluid-equivalent heterogeneous "
    "impedance, rigid reflective walls. Difference from a matched numerical homogeneous "
    "reference includes multiple reflections; no calibrated probe, elastic shear/mode "
    "conversion, true void/crack face mechanics, attenuation or field detection probability."
)


@dataclass(frozen=True)
class PulseEchoConfig:
    width_m: float = .060
    depth_m: float = .030
    defect_x_fraction: float = .50
    defect_depth_fraction: float = .48
    defect_radius_m: float = .003
    background_speed_m_s: float = 5000.
    background_density_kg_m3: float = 7800.
    inclusion_speed_ratio: float = .65
    inclusion_density_ratio: float = .40
    frequency_hz: float = 800000.
    source_amplitude_pa: float = 1e5
    duration_s: float = 16e-6
    nx: int = 100
    nz: int = 60
    transducers: int = 9
    cfl: float = .72

    def __post_init__(self):
        if not np.isfinite(list(self.__dict__.values())).all() or min(self.__dict__.values()) <= 0:
            raise ValueError("positive finite acoustic parameters required")
        if not all(isinstance(v, int) for v in (self.nx, self.nz, self.transducers)) or min(self.nx, self.nz) < 24 or not 3 <= self.transducers <= 17:
            raise ValueError("invalid grid or transducer count")
        if not (0 < self.inclusion_speed_ratio <= 1 and 0 < self.inclusion_density_ratio <= 1 and 0 < self.cfl <= .9
                and .2 <= self.defect_x_fraction <= .8 and .25 <= self.defect_depth_fraction <= .75):
            raise ValueError("outside declared coupon domain")
        cx = self.width_m * self.defect_x_fraction
        cz = self.depth_m * self.defect_depth_fraction
        if not self.defect_radius_m < min(cx, self.width_m-cx, cz, self.depth_m-cz)/2:
            raise ValueError("inclusion overlaps boundary/source region")
        dx, dz = self.spacing
        if self.defect_radius_m < 2 * max(dx, dz):
            raise ValueError("inclusion underresolved")
        if self.background_speed_m_s * self.inclusion_speed_ratio / self.frequency_hz < 6 * max(dx, dz):
            raise ValueError("wavelength underresolved in inclusion")

    @property
    def spacing(self):
        return self.width_m/self.nx, self.depth_m/self.nz

    @property
    def axes(self):
        dx, dz = self.spacing
        return (np.arange(self.nx)+.5)*dx, (np.arange(self.nz)+.5)*dz

    @property
    def source_peak_s(self):
        return 1.5/self.frequency_hz

    @property
    def blank_until_s(self):
        return self.source_peak_s+1.0/self.frequency_hz

    @property
    def transducer_indices(self):
        x = np.round(np.linspace(.16*self.nx, .84*self.nx, self.transducers)).astype(int)
        return np.column_stack((x, np.full(len(x), 2)))


def material(c, homogeneous=False, planar=False):
    x, z = c.axes
    X, Z = np.meshgrid(x, z, indexing="ij")
    if planar:
        mask = Z >= c.depth_m*c.defect_depth_fraction
    else:
        mask = ((X-c.width_m*c.defect_x_fraction)**2+(Z-c.depth_m*c.defect_depth_fraction)**2) <= c.defect_radius_m**2
    if homogeneous:
        mask = np.zeros_like(mask)
    rho = c.background_density_kg_m3*np.where(mask, c.inclusion_density_ratio, 1.)
    speed = c.background_speed_m_s*np.where(mask, c.inclusion_speed_ratio, 1.)
    return rho, rho*speed**2, mask


def timestep(c):
    dx, dz = c.spacing
    bound = c.background_speed_m_s/np.sqrt(c.inclusion_density_ratio)
    limit = c.cfl/(bound*np.sqrt(1/dx**2+1/dz**2))
    n = int(np.ceil(c.duration_s/limit))
    if n > 10000:
        raise ValueError("wave time budget exceeded")
    return c.duration_s/n, n


def aperture(c, index):
    i, j = index
    if not 1 <= i < c.nx-1 or not 1 <= j < c.nz-1:
        raise ValueError("transducer must be interior")
    w = np.zeros((c.nx,c.nz))
    v = np.exp(-.5*(np.arange(-1,2)/.65)**2)
    w[i-1:i+2, j-1:j+2] = np.outer(v,v)
    return w/w.sum()


def waveform(c,t):
    q = np.pi*c.frequency_hz*(np.asarray(t)-c.source_peak_s)
    return c.source_amplitude_pa*c.frequency_hz*(1-2*q*q)*np.exp(-q*q)


@dataclass(frozen=True)
class WaveShot:
    time_s: np.ndarray
    receiver_pa: np.ndarray
    compressive_energy_j_m: np.ndarray
    mixed_kinetic_energy_j_m: np.ndarray
    cumulative_work_j_m: np.ndarray
    source_rate_pa_s: np.ndarray
    snapshot_index: np.ndarray
    pressure_snapshots_pa: np.ndarray

    @property
    def energy_j_m(self):
        return self.compressive_energy_j_m+self.mixed_kinetic_energy_j_m


def solve_shot(c: PulseEchoConfig, source, receivers, *, homogeneous=False, planar=False, snapshot_stride=0):
    """Solve pressure and face-normal velocity; energy per metre out of plane.

    Rigid zero-normal-velocity walls. Spatial density is averaged on faces,
    and a conservative bound enforces CFL even at interfaces.
    """
    rho, K, _ = material(c, homogeneous, planar)
    dx, dz = c.spacing
    area = dx*dz
    dt, n = timestep(c)
    t = np.arange(n+1)*dt
    rx = .5*(rho[:-1]+rho[1:])
    rz = .5*(rho[:,:-1]+rho[:,1:])
    source_weight = aperture(c,source)
    if not np.allclose(K[source_weight>0], c.background_density_kg_m3*c.background_speed_m_s**2):
        raise ValueError("source aperture overlaps inclusion")
    W = np.stack([aperture(c,i) for i in receivers])
    p = np.zeros_like(rho)
    vx = np.zeros((c.nx+1,c.nz))
    vz = np.zeros((c.nx,c.nz+1))
    signal = np.zeros((n+1,len(W)))
    potential = np.zeros(n+1)
    mixed = np.zeros(n+1)
    work = np.zeros(n+1)
    source_rates = waveform(c,t[:-1]+.5*dt)
    indices = []
    frames = []

    def advance_velocity(p,vx,vz):
        u = vx.copy()
        v = vz.copy()
        u[1:-1] -= dt*(p[1:]-p[:-1])/dx/rx
        v[:,1:-1] -= dt*(p[:,1:]-p[:,:-1])/dz/rz
        return u,v

    def measure(k,p,vx,vz,vnext,znext):
        signal[k] = np.einsum("ijk,jk->i", W, p)
        potential[k] = .5*area*np.sum(p*p/K)
        mixed[k] = .5*area*(np.sum(rx*vx[1:-1]*vnext[1:-1])+np.sum(rz*vz[:,1:-1]*znext[:,1:-1]))
        if snapshot_stride and (k%snapshot_stride==0 or k==n):
            indices.append(k)
            frames.append(p.copy())

    for k in range(n):
        u,v = advance_velocity(p,vx,vz)
        measure(k,p,vx,vz,u,v)
        old = p
        div = (u[1:]-u[:-1])/dx+(v[:,1:]-v[:,:-1])/dz
        load = source_rates[k]*source_weight
        p = old-dt*K*div+dt*load
        work[k+1] = work[k]+.5*dt*area*np.sum(load*(old+p)/K)
        vx,vz = u,v

    u,v = advance_velocity(p,vx,vz)
    measure(n,p,vx,vz,u,v)
    total = potential+mixed
    scale = max(float(np.max(abs(work))),1e-20)
    if not np.isfinite(signal).all() or np.max(abs(total-work))/scale>1e-9 or np.min(total)<-1e-10*scale:
        raise RuntimeError("native discrete acoustic energy identity failed")
    snapshots = np.stack(frames) if frames else np.empty((0,c.nx,c.nz))
    return WaveShot(t,signal,potential,mixed,work,source_rates,np.array(indices,dtype=int),snapshots)


def echo_features(c,t,defect,baseline):
    """Measured differential signal features, not defect probability/location.

    Peak and time-of-peak in declared post-source window; RMS is the
    direct sample RMS of raw differences; multipath reflections remain.
    """
    delta = defect-baseline
    keep = t>=c.blank_until_s
    if keep.sum()<2:
        raise ValueError("empty post-source acquisition window")
    win = delta[:,keep]
    index = np.argmax(abs(win),axis=1)
    return np.column_stack((np.max(abs(win),axis=1),t[keep][index],np.sqrt(np.mean(win**2,axis=1))))
