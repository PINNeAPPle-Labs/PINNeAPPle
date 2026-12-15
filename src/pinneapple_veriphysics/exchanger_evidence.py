"""Record executed exchanger gates using the native ledger protocol."""
import hashlib
import json

from .surrogate_gates import SurrogateGateReport, SurrogateGateResult


def seal_exchanger_report(ledger, report, inputs, tool_version="1"):
    digest=hashlib.sha256(json.dumps(inputs,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    native=SurrogateGateReport(model=report["model"],field=report["field"])
    seen=set()
    for gate in report["gates"]:
        name=gate["check_id"]
        if name in seen or gate["passed"] is not None and type(gate["passed"]) is not bool:
            raise ValueError("Invalid gate report")
        seen.add(name)
        native.results.append(SurrogateGateResult(name,gate["passed"],gate.get("value"),
            gate.get("tolerance"),gate.get("detail",""),gate.get("tool","pinneapple_veriphysics.exchanger")))
    return native.record(ledger,inputs_sha256=digest,tool_version=tool_version)
