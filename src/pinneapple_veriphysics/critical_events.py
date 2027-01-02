"""Record a narrow numerical refinement check, never structural approval."""
from dataclasses import asdict

from .ledger import EvidenceLedger, sha256_json


def record_peak_refinement(ledger: EvidenceLedger, case: str, mesh_sizes, peaks, *, tolerance):
    """Use a case identifier including load, feature, stress measure and units."""
    from pinneapple_analysis.critical_events import stress_peak_trend

    if not case.strip():
        raise ValueError("case identifier required")
    sizes, values = list(map(float, mesh_sizes)), list(map(float, peaks))
    inputs = dict(case=case, mesh_sizes=sizes, peaks=values, tolerance=float(tolerance))
    with ledger.run(f"peak_refinement/{case}", inputs_sha256=sha256_json(inputs),
                    category="numerical", tool="stress_peak_trend", tool_version="1") as entry:
        result = stress_peak_trend(sizes, values, tolerance=tolerance)
        entry.outputs = dict(inputs=inputs, **asdict(result))
        entry.passed = result.within_tolerance
    return entry
