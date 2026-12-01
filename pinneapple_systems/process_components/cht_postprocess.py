"""Reduce exported CFD boundary face arrays in SI units.

Mass flux is signed outward, kg/s per face; pressure is static Pa.
Inputs must come from a trusted exporter. No native OpenFOAM parser here.
"""
import numpy as np


def reduce_patch(mass_flux, temperature, pressure, area, expected_sign):
    m,t,p,a=map(lambda x:np.asarray(x,dtype=float),(mass_flux,temperature,pressure,area))
    if expected_sign not in (-1,1) or m.ndim!=1 or not m.size or any(x.shape!=m.shape or not np.all(np.isfinite(x)) for x in (m,t,p,a)):
        raise ValueError("Invalid patch arrays")
    if np.any(a<=0) or np.any(t<=0):
        raise ValueError("Positive area and absolute temperature required")
    net=float(m.sum())
    if expected_sign*net<=0:
        raise ValueError("Unexpected net flow direction")
    reverse=float(np.maximum(-expected_sign*m,0).sum())
    return {"mass_flow_kg_s":abs(net),"signed_mass_flow_kg_s":net,
            "temperature_k":float(np.dot(m,t)/net),
            "pressure_pa":float(np.dot(a,p)/a.sum()),
            "reverse_flow_fraction":reverse/float(np.abs(m).sum())}


def exchanger_indicators(patches, hot_cp, cold_cp, *, steady_state_confirmed=False):
    if not all(np.isfinite(v) and v>0 for v in (hot_cp,cold_cp)):
        raise ValueError("Invalid heat capacity")
    reduced={}
    for name,sign in (("hotInlet",-1),("hotOutlet",1),("coldInlet",-1),("coldOutlet",1)):
        reduced[name]=reduce_patch(**patches[name],expected_sign=sign)
    hi,ho,ci,co=(reduced[n] for n in ("hotInlet","hotOutlet","coldInlet","coldOutlet"))
    def mass_error(i,o):
        return abs(i["mass_flow_kg_s"]-o["mass_flow_kg_s"])/max(i["mass_flow_kg_s"],o["mass_flow_kg_s"])
    # Reference temperature reduces sensitivity to small mass imbalance.
    ref=min(hi["temperature_k"],ci["temperature_k"])
    def enthalpy(p,cp):
        return p["mass_flow_kg_s"]*cp*(p["temperature_k"]-ref)
    qh=enthalpy(hi,hot_cp)-enthalpy(ho,hot_cp)
    qc=enthalpy(co,cold_cp)-enthalpy(ci,cold_cp)
    scale=max(abs(qh),abs(qc),1e-12)
    return {"patches":reduced,"hot_heat_loss_w":qh,"cold_heat_gain_w":qc,
            "heat_duty_w":(qh+qc)/2 if steady_state_confirmed else None,
            "hot_pressure_drop_pa":hi["pressure_pa"]-ho["pressure_pa"],
            "cold_pressure_drop_pa":ci["pressure_pa"]-co["pressure_pa"],
            "hot_mass_relative_error":mass_error(hi,ho),"cold_mass_relative_error":mass_error(ci,co),
            "energy_relative_error":abs(qh-qc)/scale if steady_state_confirmed else None,
            "steady_state_asserted":bool(steady_state_confirmed),
            "qualification":"not_qualified",
            "limitations":["Constant cp; static area-averaged pressure","Steady state is caller asserted, not independently established","Transient energy storage and interface fluxes not evaluated"]}
