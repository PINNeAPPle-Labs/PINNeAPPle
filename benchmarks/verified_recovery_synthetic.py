"""Deterministic fault-injection benchmark for bounded recovery."""
from pinneapple_decision.verified_recovery import Diagnostic, recover


def run():
    results=[]
    for fault in ("exception","invalid","cycle"):
        def propose(state,feedback,fault=fault):
            if fault=="exception":
                raise RuntimeError("injected")
            return {"value":-1}
        result=recover({"value":0},propose,lambda s:Diagnostic("physical_check","positive required",s["value"]>0),lambda s:s["value"],fallback=lambda s,f:{"value":1},attempts=3)
        results.append({"fault":fault,"approved":result.approved,"attempts":len(result.history),"diagnostics":[d.code for d in result.history]})
    return results

if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))
