"""Lumped thermal ODE benchmark with analytic reference and independent requirements."""
import math


def thermal_ode_gate(step, *, density_kg_m3, cp_j_kg_k, h_w_m2_k,
                     initial_k, ambient_k, duration_s, target_max_k=None,
                     exposed_area_mm2=None, reference_rtol=1e-6, lumped_assumption_confirmed=False):
    import cadquery as cq
    import numpy as np
    from scipy.integrate import solve_ivp

    from pinneapple_veriphysics.check_record import CheckReport, CheckResult
    vals=(density_kg_m3,cp_j_kg_k,h_w_m2_k,initial_k,ambient_k,duration_s,reference_rtol)
    if any(not math.isfinite(v) or v<=0 for v in vals):
        raise ValueError("positive finite SI inputs required")
    solids=cq.importers.importStep(str(step)).solids().vals()
    if len(solids)!=1 or not solids[0].isValid() or solids[0].Volume()<=0:
        raise ValueError("one valid solid required")
    s=solids[0]
    mass=s.Volume()*1e-9*density_kg_m3
    area=(s.Area() if exposed_area_mm2 is None else exposed_area_mm2)*1e-6
    if not math.isfinite(area) or not 0<area<=s.Area()*1e-6*(1+1e-9):
        raise ValueError("invalid exposed area")
    rate=h_w_m2_k*area/(mass*cp_j_kg_k)
    t=np.linspace(0,duration_s,101)
    sol=solve_ivp(lambda t,y: [-rate*(y[0]-ambient_k)],(0,duration_s),[initial_k],t_eval=t,rtol=1e-9,atol=1e-10)
    if not sol.success or len(sol.t)!=len(t):
        raise RuntimeError("ODE integration failed")
    exact=ambient_k+(initial_k-ambient_k)*np.exp(-rate*t)
    error=float(np.max(np.abs(sol.y[0]-exact))/max(abs(initial_k-ambient_k),1))
    checks=[CheckResult("ode_analytic_error","pass" if error<=reference_rtol else "fail",error,reference_rtol)]
    checks.append(CheckResult("lumped_model_applicability","pass",1,1,message="caller-confirmed assumption") if lumped_assumption_confirmed else CheckResult("lumped_model_applicability","not run",message="requires independent Biot number or justification"))
    final=float(sol.y[0,-1])
    if target_max_k is not None:
        if not math.isfinite(target_max_k):
            raise ValueError("invalid target")
        checks.append(CheckResult("final_temperature","pass" if final<=target_max_k else "fail",final,target_max_k,"K"))
    else:
        checks.append(CheckResult("final_temperature","not run",message="no independent target"))
    report=CheckReport.of("Lumped thermal ODE",checks,subject=str(step)).to_dict()
    report["decision"]="REJECT" if any(c.status=="fail" for c in checks) else "INCOMPLETE" if any(c.status=="not run" for c in checks) else "PASS"
    report.update(mass_kg=mass,area_m2=area,time_s=t.tolist(),temperature_k=sol.y[0].tolist(),analytic_k=exact.tolist())
    return report
