"""Civil lab slot: independent manufactured and pressure-driven analytic evidence."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.native_wall_channel import (
    WallChannelConfig,
    WallChannelFV,
    solve_wall_channel,
)


class Manufactured:
    """Three nonzero continuous velocity components; no-slip y, periodic x/z.

    Curl of two analytic potentials; explicit force is obtained by substituting
    analytic derivatives into the continuum Navier–Stokes equation. Does not
    call numerical solver operators or discrete projection when computing truth.
    """
    def __init__(self,c):
        self.c = c
        self.kx,self.ky,self.kz = (2*np.pi/c.lengths_m[0],np.pi/c.lengths_m[1],2*np.pi/c.lengths_m[2])
        self.a,self.b,self.decay,self.p_amp = .004,.002,.35,.25

    def analytic(self,t,xyz):
        x,y,z = np.moveaxis(xyz,-1,0)
        kx,ky,kz = self.kx,self.ky,self.kz
        s,c = np.sin,np.cos
        sx,cx,sy,cy,sz,cz = s(kx*x),c(kx*x),s(2*ky*y),c(2*ky*y),s(kz*z),c(kz*z)
        sy2 = (1-cy)/2
        decay = np.exp(-self.decay*t)
        a,b,g = self.a*ky*decay,(self.b*kz-self.a*kx)*decay,-self.b*ky*decay
        u,v,w = a*sx*sy*cz,b*cx*sy2*cz,g*cx*sy*sz
        grad = (
            (a*kx*cx*sy*cz,a*2*ky*sx*cy*cz,-a*kz*sx*sy*sz),
            (-b*kx*sx*sy2*cz,b*ky*cx*sy*cz,-b*kz*cx*sy2*sz),
            (-g*kx*sx*sy*sz,g*2*ky*cx*cy*sz,g*kz*cx*sy*cz),
        )
        lap = (-(kx*kx+4*ky*ky+kz*kz)*u,
               -(kx*kx+kz*kz)*v+2*b*ky*ky*cx*cy*cz,
               -(kx*kx+4*ky*ky+kz*kz)*w)
        p = self.p_amp*decay*cx*cy*sz
        dp = (-kx*self.p_amp*decay*sx*cy*sz,-2*ky*self.p_amp*decay*cx*sy*sz,
              kz*self.p_amp*decay*cx*cy*cz)
        return (u,v,w),p,grad,lap,dp

    def exact_faces(self,t,coords):
        q = tuple(self.analytic(t,x)[0][i] for i,x in enumerate(coords))
        q[1][:,(0,-1),:] = 0.0  # exact prescribed wall values
        return q

    def force(self,t,coords):
        out = []
        for i,x in enumerate(coords):
            u,_,grad,lap,dp = self.analytic(t,x)
            out.append(-self.decay*u[i]+sum(a*b for a,b in zip(u,grad[i],strict=True))
                       +dp[i]/self.c.density_kg_m3-self.c.nu*lap[i])
        return tuple(out)


def relative(actual,ref):
    return float(np.linalg.norm(actual-ref)/np.linalg.norm(ref))


def mms_case(n,steps):
    c = WallChannelConfig(shape=(n,n,n), duration_s=.12, steps=steps, record_every=steps)
    m = Manufactured(c)
    solver = WallChannelFV(c)
    v = solver.solve(initial=m.exact_faces(0,solver.face_coordinates),force=m.force)
    q,p,*_ = m.analytic(c.duration_s,v.coordinates_m)
    exact = np.stack(q,axis=-1)
    face_truth = m.exact_faces(c.duration_s,v.face_coordinates_m)
    return c,v,exact,p,face_truth,{
        "velocity_cell_relative_l2":relative(v.velocity_m_s[-1],exact),
        "velocity_face_relative_l2":float(np.sqrt(sum(np.linalg.norm(a[-1]-b)**2 for a,b in zip(v.faces_m_s,face_truth,strict=True))
                                          /sum(np.linalg.norm(b)**2 for b in face_truth))),
        "pressure_relative_l2":relative(v.pressure_pa[-1],p-p.mean()),
        "max_divergence_s_inv":float(max(v.diagnostics["divergence_max_s_inv"])),
        "max_momentum_step_relative":float(max(v.diagnostics["momentum_step_relative"])),
        "max_projection_relative":float(max(v.diagnostics["projection_relative"])),
        "max_cfl":float(max(v.diagnostics["cfl"])),
        "max_cell_reynolds":float(max(v.diagnostics["cell_reynolds"])),
        "max_convection_power_w":float(max(abs(v.diagnostics["convection_power_w"]))),
        "max_pressure_power_w":float(max(abs(v.diagnostics["pressure_power_w"]))),
        "max_midpoint_energy_defect_relative":float(max(v.diagnostics["midpoint_energy_defect_relative"])),
        "initial_projection_relative":v.initial_projection_relative,
    }


def poiseuille_case(n):
    c = WallChannelConfig(shape=(4,n,4),duration_s=.4,steps=max(80,n*n//2),record_every=max(80,n*n//2),
                          drive_m_s2=(.002,0.,0.))
    a = c.drive_m_s2[0]
    h = c.lengths_m[1]
    # Analytic startup solution from initially at rest under constant body acceleration.
    # Odd sine modes are the exact solution of the forced heat equation.
    v = solve_wall_channel(c)
    y = v.coordinates_m[...,1]
    modes = np.arange(1,151,2)
    alpha = c.nu*(np.pi*modes/h)**2
    exact = np.sum((4*a/(np.pi*modes*alpha)*(-np.expm1(-alpha*c.duration_s)))*np.sin(y[...,None]*np.pi*modes/h),axis=-1)
    exact_flux = float(np.sum(8*a*h/(np.pi**2*modes*modes*alpha)*(-np.expm1(-alpha*c.duration_s))))
    computed_flux = float(v.velocity_m_s[-1,...,0].mean()*h)
    return c,v,exact,exact_flux,{"velocity_relative_l2":relative(v.velocity_m_s[-1,...,0],exact),
                               "flow_per_width_relative":abs(computed_flux-exact_flux)/abs(exact_flux),
                               "volume_flux_per_width_m2_s":computed_flux,
                               "exact_volume_flux_per_width_m2_s":exact_flux,
                               "max_transverse_velocity_m_s":float(abs(v.velocity_m_s[...,1:]).max()),
                               "max_pressure_pa":float(abs(v.pressure_pa).max()),
                               "max_divergence_s_inv":float(max(v.diagnostics["divergence_max_s_inv"])),
                               "max_midpoint_energy_defect_relative":float(max(v.diagnostics["midpoint_energy_defect_relative"]))}


def save(out,name,c,v,exact,extra,metrics):
    fields = {"coordinates_m":v.coordinates_m,"vertices_m":v.vertices_m,"hex_cells":v.hex_cells,
              "times_s":v.times_s,"velocity_m_s":v.velocity_m_s,"pressure_pa":v.pressure_pa,
              "independent_exact_velocity_m_s":exact,**extra}
    for key,coords,face in zip("xyz",v.face_coordinates_m,v.faces_m_s,strict=True):
        fields[f"face_{key}_coordinates_m"]=coords
        fields[f"face_{key}_velocity_m_s"]=face
    fields.update({f"diagnostic_{k}":a for k,a in v.diagnostics.items()})
    np.savez_compressed(out/f"{name}.npz",**fields)
    return {"config":asdict(c),"metrics":metrics}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    records={}
    for n,steps in ((8,16),(16,64),(32,256)):
        c,v,exact,pressure,faces,metrics=mms_case(n,steps)
        name=f"mms_{n}"
        records[name]=save(out,name,c,v,exact,{"independent_exact_pressure_pa":pressure,
                                             **{f"independent_exact_face_{key}_velocity_m_s":f for key,f in zip("xyz",faces,strict=True)}},metrics)
        print(name,metrics,flush=True)
    # Fixed mesh time comparison isolates temporal change (reference is finer RK2 solution).
    fine=None
    fields={}
    for steps in (16,32,64,128):
        c,v,exact,pressure,faces,metrics=mms_case(16,steps)
        name=f"time_{steps}"
        fields[steps]=v.velocity_m_s[-1]
        records[name]=save(out,name,c,v,exact,{"independent_exact_pressure_pa":pressure},metrics)
        fine=fields[steps]
    records["time_refinement"]={str(k):relative(v,fine) for k,v in fields.items() if k!=128}
    for n in (8,16,32):
        c,v,exact,flux,metrics=poiseuille_case(n)
        name=f"poiseuille_{n}"
        records[name]=save(out,name,c,v,exact,{"independent_exact_flux_per_width_m2_s":np.asarray(flux)},metrics)
        print(name,metrics,flush=True)
    (out/"metrics.json").write_text(json.dumps(records,indent=2)+"\n")
    print(records["time_refinement"])


if __name__=="__main__":
    main()
