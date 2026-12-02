"""Public applicability evidence adapter; does not compute proprietary qualification."""
from dataclasses import asdict

from pinneapple_analysis.verification.applicability import aggregate
from pinneapple_decision.verified_recovery import Diagnostic


def attach_evidence(record, evidence):
    """Attach actual detector results without rewriting the existing trust verdict."""
    evidence=tuple(evidence)
    status=aggregate(evidence)
    record.evidence["independent_applicability"]={"status":status,"checks":[asdict(e) for e in evidence]}
    return Diagnostic("applicability",status,status=="inside")
