"""Numeric claims must match structured computational evidence.

Exact decimal matching is deliberately conservative: no inferred conversions,
rounding, or numbers from arbitrary text files or model-generated reports.
"""
import json
import re
from decimal import Decimal, InvalidOperation

NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:[.,]\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?![\w.])")
TRUSTED = frozenset({"reason_check", "engineering_solve", "engineering_benchmark",
    "engineering_job", "engineering_verify", "engineering_inverse",
    "engineering_discovery", "engineering_optimize", "engineering_rom",
    "engineering_couple", "engineering_twin"})

def measured_numbers(tool, result):
    if tool not in TRUSTED:
        return set()
    try:
        data = json.loads(result, parse_float=Decimal, parse_int=Decimal)
    except (ValueError, TypeError):
        return set()
    if tool in {"engineering_solve", "engineering_benchmark", "engineering_job"}:
        if not isinstance(data, dict) or data.get("status") != "done":
            return set()
        data = data.get("result")
    found = set()
    def walk(value):
        if isinstance(value, Decimal) and value.is_finite():
            found.add(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key not in {"inputs", "options", "parameters", "files", "threshold", "limit", "seed", "grid"}:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(data)
    return found

def unsupported_numbers(answer, measured):
    missing = []
    for match in NUMBER.finditer(answer):
        token = match.group()
        try:
            number = Decimal(token.replace(",", "."))
        except InvalidOperation:
            missing.append(token)
            continue
        if number not in measured:
            missing.append(token)
    return missing
