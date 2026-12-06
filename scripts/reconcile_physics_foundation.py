"""Runtime registry audit; discovery is not validation."""
import json
from collections import Counter
from pathlib import Path

def reconcile():
    from pinneapple_physics.library import inventory, load_problem
    from pinneapple_physics.solving import analytic_for, list_methods
    rows = inventory()
    ids = {r.id for r in rows}
    gaps = []
    matrix = []
    methods = list_methods()
    for r in rows:
        for eq in r.equations:
            if eq not in ids:
                gaps.append({"id": r.id, "missing_equation": eq})
        if r.kind not in ("pde_preset", "industrial_preset"):
            continue
        if not r.equations:
            gaps.append({"id": r.id, "reason": "equation links not catalogued"})
        try:
            p = load_problem(r.id)
            if r.kind == "industrial_preset":
                matrix.append({"id": r.id, "native_run": "available" if callable(getattr(p, "run", None)) else "unknown",
                               "pp.solve": "unknown"})
                continue
            capabilities = {m: "unknown" for m in methods}
            if "analytic" in capabilities:
                capabilities["analytic"] = "matcher_available" if analytic_for(p) else "no_match"
            if "reference" in capabilities:
                capabilities["reference"] = "configured_unverified" if p.reference_solver else "not_configured"
            for m in ("exact", "external"):
                if m in capabilities:
                    capabilities[m] = "requires_callable"
            matrix.append({"id": r.id, "coords": list(p.coords), "fields": list(p.fields),
                           "pde_kind": getattr(p.pde, "kind", None), "methods": capabilities})
        except Exception as exc:
            gaps.append({"id": r.id, "load_error": type(exc).__name__ + ": " + str(exc)})
    return {"counts": dict(Counter(r.kind for r in rows)),
            "duplicate_ids": sorted(k for k,v in Counter(r.id for r in rows).items() if v > 1),
            "entries": [vars(r) for r in rows], "matrix": matrix, "gaps": gaps,
            "validation": "not_executed"}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(reconcile(), indent=2), encoding="utf-8")
