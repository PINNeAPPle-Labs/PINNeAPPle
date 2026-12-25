"""NC50-inspired civil static research specimen, NOT an API NC50 design.

A separately generated, smooth helical surrogate pin/box with one annular
shoulder; no licensed thread profile, gauge geometry, make-up, rotation,
pressure, sealing or operational load/rating. Coordinates in SI.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PITCH = 0.0254 / 4  # public nominal pitch, NOT the complete API profile
DIAMETER_TAPER = 1 / 6  # public nominal taper
SOURCE = "https://doi.org/10.1016/j.petsci.2026.02.001"
LIMITATIONS = (
    "Civil oilfield educational/research coupon; representative NC50-inspired "
    "single-shoulder pin/box geometry, not API/gauge-conforming or a reproduction "
    "of the article. Smooth helical surrogate profile and illustrative materials; "
    "static prescribed laboratory displacement, no operational load limits, makeup, "
    "rotation, torque, pressure, sealing, fatigue, fracture, or certification."
)


@dataclass(frozen=True)
class NC50Config:
    sectors: int = 16
    cells_per_pitch: int = 4
    radial_cells: int = 2
    young_pa: float = 200e9
    poisson: float = 0.3
    displacement_m: float = -2e-6
    # Independent proxy geometry, not actual NC50 gauge dimensions.
    bore_m: float = 0.036
    outer_m: float = 0.081
    thread_amplitude_m: float = 0.0008
    gap_m: float = 1e-7

    def __post_init__(self):
        if (
            self.sectors not in (12, 16, 24, 32, 48)
            or self.cells_per_pitch not in (4, 6, 8, 12)
            or self.radial_cells not in (2, 3, 4, 6)
            or not np.isfinite(
                [self.young_pa,self.poisson,self.displacement_m,
                 self.bore_m,self.outer_m,self.thread_amplitude_m,self.gap_m]
            ).all()
            or not 150e9 <= self.young_pa <= 220e9
            or not 0.24 <= self.poisson <= 0.34
            or not 0.5e-6 <= abs(self.displacement_m) <= 5e-6
            or not 0.034 <= self.bore_m <= 0.038
            or not 0.078 <= self.outer_m <= 0.085
            or not 0.0005 <= self.thread_amplitude_m <= 0.001
            or not 0 <= self.gap_m <= 2e-7
        ):
            raise ValueError("Outside explicitly bounded civil research specimen domain")


def build_mesh(c: NC50Config):
    """Structured swept C3D8 solids with separate interfaces and actual helix.

    Axial overlap is six nominal pitches, with smooth raised-cosine runout.
    Pin collar shares nodes with its stem; box is a separate solid. Thread
    profile is intentionally sinusoidal, not copied from a proprietary CAD.
    """
    ns, nr = c.sectors, c.radial_cells
    na = 6*c.cells_per_pitch
    length = 6*PITCH
    tail = 2*PITCH
    theta = np.arange(ns)*2*np.pi/ns
    z_overlap = np.linspace(0,length,na+1)
    z_pin = np.r_[np.linspace(-tail,0,2*c.cells_per_pitch+1)[:-1],z_overlap]
    z_box = np.r_[z_overlap,np.linspace(length,length+tail,2*c.cells_per_pitch+1)[1:]]
    ntail=2*c.cells_per_pitch
    # Representative gauge-plane radius and nominal taper. Smooth runout
    # suppresses the thread amplitude at the two end faces.
    def radius(z):
        a=np.clip(z,0,length)
        fade=np.sin(np.pi*np.clip(np.minimum(a,length-a)/PITCH,0,1)/2)**2
        return (0.0635-DIAMETER_TAPER*a/2 +
                c.thread_amplitude_m*fade*np.cos(2*np.pi*a/PITCH-theta))
    nodes=[]
    elems=[]
    regions=[]
    surfaces={"PIN_THREAD":[],"BOX_THREAD":[],"PIN_SHOULDER":[],"BOX_SHOULDER":[]}
    def block(zs,inner,outer,region,share=None,top=None,bottom=None,inside=None,outside=None):
        ids=np.empty((len(zs),nr+1,ns),dtype=int)
        for k,z in enumerate(zs):
            lo=np.broadcast_to(inner(z),(ns,))
            hi=np.broadcast_to(outer(z),(ns,))
            if np.any(hi<=lo): raise ValueError("Nonpositive radial mesh thickness")
            for i in range(nr+1):
                r=lo+(hi-lo)*i/nr
                for j,t in enumerate(theta):
                    if i==0 and share is not None:
                        ids[k,i,j]=share[k,j]
                        continue
                    ids[k,i,j]=len(nodes)
                    nodes.append([r[j]*np.cos(t),r[j]*np.sin(t),z])
        for k in range(len(zs)-1):
            for i in range(nr):
                for j in range(ns):
                    h=(j+1)%ns
                    e=len(elems)+1
                    elems.append([ids[k,i,j],ids[k,i+1,j],ids[k,i+1,h],ids[k,i,h],
                                  ids[k+1,i,j],ids[k+1,i+1,j],ids[k+1,i+1,h],ids[k+1,i,h]])
                    regions.append(region)
                    if top and k==len(zs)-2: surfaces[top].append((e,2))
                    if bottom and k==0: surfaces[bottom].append((e,1))
                    if inside and i==0 and zs[k]<length-1e-12: surfaces[inside].append((e,6))
                    if outside and i==nr-1 and zs[k]>=-1e-12: surfaces[outside].append((e,4))
        return ids
    pin=block(z_pin,lambda z:c.bore_m,radius,0,outside="PIN_THREAD")
    collar=block(z_pin[:ntail+1],radius,lambda z:c.outer_m,0,share=pin[:ntail+1,-1,:],
                 top="PIN_SHOULDER")
    box=block(z_box,lambda z:radius(z)+c.gap_m,lambda z:c.outer_m,1,
              bottom="BOX_SHOULDER",inside="BOX_THREAD")
    base=np.unique(np.r_[pin[0].ravel(),collar[0].ravel()])
    top=box[-1].ravel()
    nodes=np.asarray(nodes)
    elems=np.asarray(elems)
    regions=np.asarray(regions)
    return dict(nodes=nodes,elements=elems,regions=regions,surfaces=surfaces,base=base,top=top)


def deck(c, mesh, *, smooth_control=False):
    """Explicit frictionless static CCX deck, zero make-up, no load rating."""
    n, e=mesh["nodes"],mesh["elements"]
    lines=["*HEADING","NC50-inspired civil static research specimen; not API certified",
           "*NODE"]+[f"{i+1},{x:.14g},{y:.14g},{z:.14g}" for i,(x,y,z) in enumerate(n)]
    lines+=["*ELEMENT,TYPE=C3D8,ELSET=SOLID"]+[f"{i+1},"+",".join(str(k+1) for k in a) for i,a in enumerate(e)]
    for name in ("base","top"):
        ids=mesh[name]+1
        lines += [f"*NSET,NSET={name.upper()}"]+[",".join(map(str,ids[i:i+16])) for i in range(0,len(ids),16)]
    lines += ["*MATERIAL,NAME=ILLUSTRATIVE","*ELASTIC",f"{c.young_pa:.12g},{c.poisson:.12g}",
              "*SOLID SECTION,ELSET=SOLID,MATERIAL=ILLUSTRATIVE"]
    for name,faces in mesh["surfaces"].items():
        lines += [f"*SURFACE,TYPE=ELEMENT,NAME={name}"]+[f"{i},S{j}" for i,j in faces]
    if not smooth_control:
        lines += ["*SURFACE INTERACTION,NAME=FRICTIONLESS",
                  "*SURFACE BEHAVIOR,PRESSURE-OVERCLOSURE=LINEAR",f"{c.young_pa/0.005:.12g}"]
        for slave,master in (("BOX_THREAD","PIN_THREAD"),("BOX_SHOULDER","PIN_SHOULDER")):
            lines += ["*CONTACT PAIR,INTERACTION=FRICTIONLESS,TYPE=SURFACE TO SURFACE",f"{slave},{master}"]
    lines += ["*BOUNDARY","BASE,1,3,0","TOP,1,2,0",
              "*STEP,NLGEOM=NO,INC=200","*STATIC","0.25,1.,1e-6,0.25","*BOUNDARY",
              f"TOP,3,3,{c.displacement_m:.12g}",
              "*NODE FILE,FREQUENCY=1","U,RF","*EL FILE,FREQUENCY=1","S",
              "*NODE PRINT,NSET=BASE,TOTALS=YES,FREQUENCY=1","RF",
              "*NODE PRINT,NSET=TOP,TOTALS=YES,FREQUENCY=1","RF",
              "*EL PRINT,ELSET=SOLID,TOTALS=ONLY,FREQUENCY=1","ELSE"]
    if not smooth_control:
        lines += ["*CONTACT FILE,FREQUENCY=1","CDISP,CSTRESS",
                  "*CONTACT PRINT,SLAVE=BOX_THREAD,MASTER=PIN_THREAD,FREQUENCY=1","CF",
                  "*CONTACT PRINT,SLAVE=BOX_SHOULDER,MASTER=PIN_SHOULDER,FREQUENCY=1","CF"]
    lines += ["*END STEP"]
    return "\n".join(lines)+"\n"


def run_case(c: NC50Config, out: Path):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case
    m=build_mesh(c)
    r=run_native_case(NativeCase(deck(c,m),"SI",required_fields=("DISP","STRESS","FORC")),
                      out,threads=1,timeout=240)
    return m,r
