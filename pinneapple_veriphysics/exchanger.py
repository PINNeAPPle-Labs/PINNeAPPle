"""Native numerical gates; deliberately separate verification from validation."""
from math import isfinite

from .surrogate_gates import SurrogateGateReport, SurrogateGateResult


def verify_exchanger(result, fidelity):
    if fidelity not in ("F0","F1","F2"):
        raise ValueError("Unsupported fidelity")
    report=SurrogateGateReport(model="HeatExchanger:"+fidelity,field="thermal indicators")
    def metric(name,key,tol):
        v=result.get(key)
        valid=isinstance(v,(int,float)) and not isinstance(v,bool) and isfinite(v)
        report.results.append(SurrogateGateResult(name,None if v is None else bool(valid and 0<=v<=tol),
            float(v) if valid else None,tol,"Server-computed numerical metric"))
    metric("energy_balance","energy_relative_error",1e-8)
    def flag(name):
        v=result.get("checks",{}).get(name)
        report.results.append(SurrogateGateResult(name,v if isinstance(v,bool) else None))
    if fidelity=="F1":
        flag("f0_f1_agreement")
    if fidelity in ("F0","F1"):
        flag("fv_agreement")
        flag("fv_energy_balance")
    if fidelity=="F2":
        metric("algebraic_residual","residual_relative",1e-8)
        v=result.get("checks",{}).get("mesh_sensitivity")
        report.results.append(SurrogateGateResult("mesh_sensitivity",v if isinstance(v,bool) else None,
            detail="Two-grid sensitivity; not formal convergence"))
        fine=result.get("mesh_comparison",{}).get("fine_energy_relative_error")
        valid=isinstance(fine,(int,float)) and not isinstance(fine,bool) and isfinite(fine)
        report.results.append(SurrogateGateResult("fine_energy_balance",None if fine is None else bool(valid and 0<=fine<=1e-8),float(fine) if valid else None,1e-8))
    report.results.append(SurrogateGateResult("experimental_validation",None,
        detail="Independent experimental evidence not supplied"))
    numerical=report.results[:-1]
    decision=("REJECTED" if any(g.passed is False for g in numerical) else
              "INSUFFICIENT_EVIDENCE" if any(g.passed is None for g in numerical) else "NUMERICALLY_VERIFIED")
    return {**report.to_dict(),"ok":decision=="NUMERICALLY_VERIFIED","numerical_decision":decision,"qualification":"not_qualified",
            "policy_version":"exchanger-numerical-v2","deployment_authorized":False}
