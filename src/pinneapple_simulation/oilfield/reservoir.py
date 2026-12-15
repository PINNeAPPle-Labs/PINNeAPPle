"""Conservative 1-D incompressible oil/water Darcy displacement (SI).
Rate-controlled injection at left, fixed pressure at right; no gravity/capillarity.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReservoirConfig:
    cells: int = 60
    length_m: float = 300.
    area_m2: float = 100.
    porosity: float = .2
    permeability_m2: float = 1e-12
    water_viscosity_pa_s: float = .001
    oil_viscosity_pa_s: float = .005
    rate_m3_s: float = .001
    outlet_pressure_pa: float = 1e7
    initial_water: float = .2

    def __post_init__(self):
        values = [self.length_m, self.area_m2, self.porosity, self.permeability_m2,
                  self.water_viscosity_pa_s, self.oil_viscosity_pa_s, self.rate_m3_s,
                  self.outlet_pressure_pa, self.initial_water]
        if not isinstance(self.cells, int) or self.cells < 2 or not np.all(np.isfinite(values)):
            raise ValueError("invalid grid or nonfinite parameter")
        if min(values[:-1]) <= 0 or self.porosity > 1 or not 0 <= self.initial_water < 1:
            raise ValueError("invalid physical parameter")

@dataclass
class ReservoirResult:
    config: ReservoirConfig
    time_s: np.ndarray
    saturation: np.ndarray
    pressure_pa: np.ndarray
    water_out_m3: np.ndarray
    oil_out_m3: np.ndarray
    water_in_m3: np.ndarray

    @property
    def pore_volume_cell(self):
        c = self.config
        return c.porosity*c.area_m2*c.length_m/c.cells

    def balance_errors(self):
        delta = (self.saturation.sum(axis=1)-self.saturation[0].sum())*self.pore_volume_cell
        scale = self.pore_volume_cell*self.config.cells
        return (delta-self.water_in_m3+self.water_out_m3)/scale, (-delta+self.oil_out_m3)/scale

def simulate_reservoir(config=ReservoirConfig(), *, days=100., frames=40):
    """Finite-volume upwind transport with conservative CFL substepping.
    Total Darcy flux is constant by incompressibility; pressure reconstructed
    from local total mobility. Corey quadratic relative permeabilities.
    """
    c = config
    if not np.isfinite(days) or days <= 0 or not isinstance(frames,int) or frames < 1:
        raise ValueError("positive duration and integer frames required")
    dx = c.length_m/c.cells
    pv = c.porosity*c.area_m2*dx
    q = c.rate_m3_s
    s = np.full(c.cells,c.initial_water)
    def mobility(s):
        return s*s/c.water_viscosity_pa_s, (1-s)**2/c.oil_viscosity_pa_s
    def pressure(s):
        w,o = mobility(s)
        dp = q*dx/(c.area_m2*c.permeability_m2*(w+o))
        return c.outlet_pressure_pa+np.cumsum(dp[::-1])[::-1]-.5*dp
    # f'(s)=2*r*s*(1-s)/(r*s^2+(1-s)^2)^2; conservative global bound.
    r = c.oil_viscosity_pa_s/c.water_viscosity_pa_s
    bound = .5*r/((r/(1+r))**2)
    dtmax = .8*pv/(q*max(1.,bound))
    times = np.linspace(0,days*86400,frames+1)
    ss=[s.copy()]
    pp=[pressure(s)]
    wo=[0.]
    oo=[0.]
    wi=[0.]
    water=oil=0.
    for interval in np.diff(times):
        n=max(1,int(np.ceil(interval/dtmax)))
        if n > 1000000:
            raise ValueError("too many CFL steps; reduce duration or viscosity contrast")
        dt=interval/n
        for _ in range(n):
            w,o=mobility(s)
            flux=q*np.r_[1.,w/(w+o)]
            s=s+dt/pv*(flux[:-1]-flux[1:])
            if not np.all(np.isfinite(s)) or s.min() < -1e-10 or s.max() > 1+1e-10:
                raise RuntimeError("saturation bounds violated")
            water+=dt*flux[-1]
            oil+=dt*(q-flux[-1])
        ss.append(s.copy())
        pp.append(pressure(s))
        wo.append(water)
        oo.append(oil)
        wi.append(wi[-1]+q*interval)
    return ReservoirResult(c,times,np.array(ss),np.array(pp),np.array(wo),np.array(oo),np.array(wi))
