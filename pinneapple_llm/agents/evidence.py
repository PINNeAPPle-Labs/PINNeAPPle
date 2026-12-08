"""Conservative interpretation of recorded native checks."""
import json

# Only codes confirmed in native workflow output are accepted here.
NATIVE_CHECKS = {
    "engineering_couple": frozenset({"coupling.convergence", "coupling.monolithic", "closed_form"}),
    "engineering_rom": frozenset(f"{method}.{check}" for method in
        ("pod_galerkin", "dmd", "opinf") for check in
        ("interpolation", "extrapolation", "stability", "invariant", "speedup")),
    "reason_check": frozenset({"reason.passed"}),
}

FIELD_CODES = frozenset({"field.finite", "field.residual", "field.boundary", "field.conservation", "field.reference", "field.ood"})
NATIVE_CHECKS["engineering_verify"] = FIELD_CODES
NATIVE_CHECKS["engineering_solve"] = FIELD_CODES
NATIVE_CHECKS["engineering_job"] = FIELD_CODES

def field_checks(data):
    grouped = {}
    for item in data.get("checks", []):
        if not isinstance(item, dict):
            continue
        name = item.get("name", "")
        if not isinstance(name, str):
            continue
        code = next((code for prefix, code in (
            ("finite values", "field.finite"), ("PDE residual", "field.residual"),
            ("boundary condition", "field.boundary"), ("conservation (", "field.conservation"),
            ("reference (", "field.reference"), ("applicability:", "field.ood")
        ) if name.startswith(prefix)), None)
        if code:
            value = item.get("passed")
            grouped.setdefault(code, []).append("pass" if value is True else "fail" if value is False else "unknown")
    return {code: "fail" if "fail" in statuses else "pass" if all(s == "pass" for s in statuses) else "unknown"
            for code, statuses in grouped.items()}

def collect_checks(tool, result):
    try:
        data = json.loads(result)
    except (ValueError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    if tool == "engineering_verify":
        return field_checks(data)
    if tool in {"engineering_solve", "engineering_job"}:
        if data.get("status") != "done" or not isinstance(data.get("result"), dict):
            return {}
        cards = data["result"].get("trust_cards", {})
        if not isinstance(cards, dict) or not cards:
            return {}
        groups = [field_checks(card) for card in cards.values() if isinstance(card, dict)]
        if len(groups) != len(cards):
            return {}
        return {code: "fail" if any(g.get(code) == "fail" for g in groups) else "pass" if all(g.get(code) == "pass" for g in groups) else "unknown" for code in FIELD_CODES}
    if tool == "reason_check":
        value = data.get("passed")
        return {"reason.passed": "pass" if value is True else "fail" if value is False else "unknown"}
    allowed = NATIVE_CHECKS.get(tool, frozenset())
    checks = {}
    for item in data.get("checks", []):
        if not isinstance(item, dict) or item.get("code") not in allowed:
            continue
        code = item["code"]
        status = item.get("status")
        status = status if status in ("pass", "fail") else "unknown"
        if code in checks and checks[code] != status:
            status = "fail" if "fail" in (checks[code], status) else "unknown"
        checks[code] = status
    return checks

def verification_status(required, recorded):
    failed = sorted(code for code in required if recorded.get(code) == "fail")
    missing = sorted(code for code in required if recorded.get(code) not in ("pass", "fail"))
    return {"status": "REJECT" if failed else "NOT VERIFIED" if missing else "CHECKS PASSED",
            "failed": failed, "missing": missing}


def native_decisions(tool, result):
    """Read decisions only from known native result envelopes."""
    if tool not in {"engineering_verify", "engineering_solve", "engineering_benchmark", "engineering_job"}:
        return []
    try:
        data = json.loads(result)
    except (ValueError, TypeError):
        return []
    if not isinstance(data, dict):
        return []
    if tool != "engineering_verify":
        if data.get("status") != "done":
            return []
        data = data.get("result")
    if not isinstance(data, dict):
        return []
    decisions = []
    def visit(node):
        if isinstance(node, dict):
            if node.get("decision") in ("APPROVED", "REVIEW", "REJECT"):
                decisions.append(node["decision"])
            for key in ("trust_cards", "trust_card", "rows", "runs"):
                child = node.get(key)
                if key == "trust_cards" and isinstance(child, dict):
                    for card in child.values():
                        visit(card)
                else:
                    visit(child)
        elif isinstance(node, list):
            for item in node:
                visit(item)
    visit(data)
    return decisions
