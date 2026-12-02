"""F3 numerical screening, not experimental qualification or authenticated evidence."""
from math import isfinite

from .surrogate_gates import SurrogateGateReport, SurrogateGateResult


def verify_cfd(result, evidence):
    report=SurrogateGateReport(model="HeatExchanger:F3",field="thermal hydraulic indicators")
    def flag(name):
        v=evidence.get(name)
        report.results.append(SurrogateGateResult(name,v if type(v) is bool else None))
    def metric(name,v,tol):
        valid=type(v) in (int,float) and isfinite(v)
        report.results.append(SurrogateGateResult(name,None if v is None else bool(valid and 0<=v<=tol),
                                                  float(v) if valid else None,tol))
    for name in ("mesh_verified","interfaces_verified","solver_completed","steady_state_verified"):
        flag(name)
    for name in ("hot_mass_relative_error","cold_mass_relative_error"):
        metric(name,result.get(name),1e-3)
    metric("energy_relative_error",result.get("energy_relative_error"),.01)
    for name in ("hotInlet","hotOutlet","coldInlet","coldOutlet"):
        metric(name+"_reverse_flow",result.get("patches",{}).get(name,{}).get("reverse_flow_fraction"),.01)
    for name,tol in (("mesh_duty_relative_change",.02),("time_step_duty_relative_change",.02),
                     ("interface_flux_relative_error",.01)):
        metric(name,evidence.get(name),tol)
    gates=report.results
    decision="REJECTED" if any(g.passed is False for g in gates) else (
        "INSUFFICIENT_EVIDENCE" if any(g.passed is None for g in gates) else "NUMERICALLY_SCREENED")
    report.results.append(SurrogateGateResult("experimental_validation",None))
    return {**report.to_dict(),"ok":decision=="NUMERICALLY_SCREENED","numerical_decision":decision,
            "qualification":"not_qualified","deployment_authorized":False,
            "policy_version":"exchanger-f3-v1","evidence_authenticated":False}


def compare_heat_duty(results, reference="F3", absolute_floor_w=1.):
    """Compare matched operating points only; caller must establish matching inputs."""
    if reference not in results or not isfinite(absolute_floor_w) or absolute_floor_w<=0:
        raise ValueError("Invalid reference or scale")
    if any(k not in ("F0","F1","F2","F3") for k in results):
        raise ValueError("Unsupported fidelity")
    q={k:v.get("heat_duty_w") for k,v in results.items()}
    if any(type(v) not in (int,float) or not isfinite(v) for v in q.values()):
        raise ValueError("Finite heat duties required")
    return {"reference":reference,"heat_duty_w":q,
            "absolute_difference_w":{k:abs(v-q[reference]) for k,v in q.items()},
            "relative_difference":{k:abs(v-q[reference])/max(abs(q[reference]),absolute_floor_w) for k,v in q.items()},
            "qualification":"not_qualified","note":"Agreement is not accuracy; operating point equivalence must be established independently"}
