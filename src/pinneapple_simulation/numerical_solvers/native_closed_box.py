"""Native nonlinear three-dimensional MAC finite-volume closed rectangular flow.

All six normal faces are impermeable, with tangential no-slip enforced by
reflected Dirichlet ghosts. One face may translate tangentially using a
prescribed ramp. Evolve all three staggered momentum components with conservative
centered fluxes plus a configurable, small upwind blend; pressure projection
solves the discrete Neumann Laplacian by cosine transforms.

Civil low-speed incompressible Newtonian research solver; closed rectangular
domain only, no open boundaries, turbulence closure, complex immersed geometry,
compressibility, or industrial qualification. Solver resolves the full 3D
Navier–Stokes momentum and continuity, not a reduced cross-sectional equation.
"""
from dataclasses import dataclass
import time

import numpy as np
from scipy.fft import dctn, idctn


@dataclass(frozen=True)
class ClosedBoxConfig:
    shape: tuple[int, int, int] = (16, 16, 32)
    lengths: tuple[float, float, float] = (1.0, 1.0, 2.0)
    viscosity: float = 0.01
    lid_axis: int = 1
    lid_side: int = 0
    lid_velocity: tuple[float,float,float] = (-1.0, 0.0, 0.0)
    ramp_time: float = 0.0146
    duration: float = 1.0
    steps: int = 100
    upwind_fraction: float = 0.05
    record_every: int = 10

    def __post_init__(self):
        if len(self.shape) != 3 or any(type(k) is not int or k < 4 for k in self.shape):
            raise ValueError("Three integer cell counts >=4 required")
        if np.prod(self.shape) > 500000:
            raise ValueError("CPU closed-box grid exceeds 500000 cells")
        if len(self.lengths) != 3 or not np.all(np.isfinite(self.lengths)) or min(self.lengths) <= 0:
            raise ValueError("Positive finite box lengths required")
        if (not np.isfinite([self.viscosity, self.duration, self.ramp_time,
                            self.upwind_fraction]).all() or self.viscosity <= 0
                or self.duration <= 0 or self.ramp_time < 0 or self.ramp_time > self.duration
                or not 0 <= self.upwind_fraction <= 1):
            raise ValueError("Invalid viscosity, time or upwind blend")
        if type(self.lid_axis) is not int or not 0 <= self.lid_axis < 3 or self.lid_side not in (0,1):
            raise ValueError("Invalid moving face")
        if (len(self.lid_velocity) != 3 or not np.isfinite(self.lid_velocity).all()
                or self.lid_velocity[self.lid_axis] != 0):
            raise ValueError("Lid must move tangentially to closed face")
        if type(self.steps) is not int or not 1 <= self.steps <= 20000:
            raise ValueError("Positive time mesh limited to 20000 steps")
        if type(self.record_every) is not int or self.record_every < 1:
            raise ValueError("Positive record stride required")
        if (2 + self.steps//self.record_every)*np.prod(self.shape) > 3_000_000:
            raise ValueError("Requested 3D history exceeds storage limit")
        if 2*self.viscosity*self.dt*sum(1/x**2 for x in self.h) > .4:
            raise ValueError("Explicit viscous stability screen exceeded")

    @property
    def h(self):
        return tuple(l/n for l,n in zip(self.lengths, self.shape, strict=True))

    @property
    def dt(self):
        return self.duration/self.steps


def _slice(axis, index):
    result=[slice(None)]*3
    result[axis]=index
    return tuple(result)


def _inner(axis):
    return _slice(axis, slice(1,-1))


def _normal_zero(q):
    for i, a in enumerate(q):
        a[_slice(i,0)]=0.
        a[_slice(i,-1)]=0.


def _div(q,h):
    return sum(np.diff(a, axis=i)/h[i] for i,a in enumerate(q))


def _grad(p,h):
    grad=[]
    for i in range(3):
        shape=list(p.shape);shape[i]+=1
        g=np.zeros(shape)
        g[_inner(i)]=np.diff(p,axis=i)/h[i]
        grad.append(g)
    return tuple(grad)


def _center(q):
    result=[]
    for i,a in enumerate(q):
        result.append(.5*(a[_slice(i,slice(None,-1))]+a[_slice(i,slice(1,None))]))
    return np.stack(result,axis=-1)


class ClosedBoxFV:
    def __init__(self, config):
        self.c=config
        n=config.shape; h=config.h
        ev=[]
        for i,(m,d) in enumerate(zip(n,h,strict=True)):
            shp=[1]*3;shp[i]=m
            ev.append((-4*np.sin(np.pi*np.arange(m)/(2*m))**2/d**2).reshape(shp))
        self.eigen=ev[0]+ev[1]+ev[2]
        self.eigen[0,0,0]=1.
        self.coordinates=np.stack(np.meshgrid(*[(np.arange(m)+.5)*d
              for m,d in zip(n,h,strict=True)],indexing="ij"),axis=-1)

    def zero(self):
        result=[]
        for i in range(3):
            shape=list(self.c.shape);shape[i]+=1
            result.append(np.zeros(shape))
        return tuple(result)

    def wall(self, axis, side, component, t):
        if axis!=self.c.lid_axis or side!=self.c.lid_side:
            return 0.
        ramp=1. if self.c.ramp_time==0 else min(max(t/self.c.ramp_time,0.),1.)
        return ramp*self.c.lid_velocity[component]

    def project(self,q):
        c=self.c
        d=_div(q,c.h)
        spectral=dctn(d-d.mean(),type=2,norm="ortho")
        spectral/=self.eigen
        spectral[0,0,0]=0.
        p=idctn(spectral,type=2,norm="ortho")
        g=_grad(p,c.h)
        new=tuple(a-b for a,b in zip(q,g,strict=True))
        _normal_zero(new)
        # Orthogonal projection; compatibility from exact zero normal boundary flux.
        if abs(float(d.mean()))>1e-8*max(1.,float(np.max(abs(d)))):
            raise RuntimeError("Incompatible closed pressure source")
        if np.max(abs(_div(new,c.h)))>1e-8*max(1.,float(np.max(abs(d)))):
            raise RuntimeError("Discrete divergence projection failed")
        return new,p

    def rhs(self,q,t):
        c=self.c
        h=c.h
        rhs=[]
        for i,a in enumerate(q):
            core=a[_inner(i)]
            r=np.zeros_like(core)
            for k in range(3):
                if k==i:
                    left=a[_slice(i,slice(None,-1))]
                    right=a[_slice(i,slice(1,None))]
                    mid=.5*(left+right)
                    flux=mid*mid-.5*c.upwind_fraction*abs(mid)*(right-left)
                    r-=np.diff(flux,axis=i)/h[i]
                    r+=c.viscosity*(a[_slice(i,slice(2,None))]-2*core+
                         a[_slice(i,slice(None,-2))])/h[i]**2
                else:
                    # Conservative dual-volume momentum flux across k-normal
                    # interior faces. q[k] transports velocity component i.
                    trans=.5*(q[k][_slice(i,slice(None,-1))]+
                               q[k][_slice(i,slice(1,None))])
                    trans=trans[_inner(k)]
                    left=core[_slice(k,slice(None,-1))]
                    right=core[_slice(k,slice(1,None))]
                    shape=list(core.shape);shape[k]+=1
                    flux=np.zeros(shape)
                    flux[_inner(k)]=trans*.5*(left+right)-.5*c.upwind_fraction*abs(trans)*(right-left)
                    r-=np.diff(flux,axis=k)/h[k]
                    lap=np.zeros_like(core)
                    lap[_inner(k)]=(core[_slice(k,slice(2,None))]-2*core[_inner(k)]+
                                     core[_slice(k,slice(None,-2))])
                    lap[_slice(k,0)]=core[_slice(k,1)]-3*core[_slice(k,0)]+2*self.wall(k,0,i,t)
                    lap[_slice(k,-1)]=core[_slice(k,-2)]-3*core[_slice(k,-1)]+2*self.wall(k,1,i,t)
                    r+=c.viscosity*lap/h[k]**2
            full=np.zeros_like(a)
            full[_inner(i)]=r
            rhs.append(full)
        return tuple(rhs)

    def solve(self):
        """Projected explicit midpoint/RK2; pressure is final-stage correction/dt."""
        c=self.c
        q=self.zero()
        frames=[_center(q)]; times=[0.]; pressures=[np.zeros(c.shape)]
        max_div=0.;max_cfl=0.;max_normal=0.;max_work_defect=0.
        started=time.perf_counter()
        for s in range(c.steps):
            t=s*c.dt
            rate=self.rhs(q,t)
            predictor=tuple(a+.5*c.dt*b for a,b in zip(q,rate,strict=True))
            mid,_=self.project(predictor)
            rate_mid=self.rhs(mid,t+.5*c.dt)
            provisional=tuple(a+c.dt*b for a,b in zip(q,rate_mid,strict=True))
            q_new,p=self.project(provisional)
            max_div=max(max_div,float(np.max(abs(_div(q_new,c.h)))))
            max_normal=max(max_normal,max(float(np.max(abs(a[_slice(i,0)])))+
                          float(np.max(abs(a[_slice(i,-1)]))) for i,a in enumerate(q_new)))
            cfl=c.dt*sum(max(abs(a).max(),abs(c.lid_velocity[i]))/c.h[i] for i,a in enumerate(q_new))
            max_cfl=max(max_cfl,float(cfl))
            if not np.isfinite(cfl) or cfl>.4 or not all(np.isfinite(a).all() for a in q_new):
                raise RuntimeError(f"Closed-box explicit CFL/stability failure at step {s}: {cfl}")
            # Independently replay arithmetic momentum update from pressure gradient.
            correction=_grad(p,c.h)
            defect=max(float(np.max(abs((v-a)-c.dt*b+g))) for v,a,b,g in zip(
                q_new,q,rate_mid,correction,strict=True))
            max_work_defect=max(max_work_defect,defect)
            q=q_new
            if (s+1)%c.record_every==0 or s+1==c.steps:
                frames.append(_center(q)); pressures.append(p/c.dt); times.append((s+1)*c.dt)
        return {
            "coordinates":self.coordinates, "time":np.asarray(times),
            "velocity":np.asarray(frames), "pressure_correction":np.asarray(pressures),
            "final_faces":q,
            "diagnostics":{"steps":c.steps,"runtime_s":time.perf_counter()-started,
                          "max_divergence":max_div,"max_normal_wall_velocity":max_normal,
                          "max_cfl":max_cfl,"max_momentum_update_defect":max_work_defect}
        }
