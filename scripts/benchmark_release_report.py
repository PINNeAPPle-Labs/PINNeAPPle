"""Generate a release report from actual benchmark evidence JSON files."""
import argparse
import hashlib
import json
import math
from pathlib import Path

REQUIRED = ("case", "framework", "metric", "value", "unit", "seed", "hardware",
            "command", "commit", "environment", "protocol", "status")


def generate(version, paths):
    rows = []
    for path in paths:
        raw = path.read_bytes()
        record = json.loads(raw)
        if not isinstance(record, dict):
            raise ValueError(f"{path}: expected JSON object")
        if ('reference' in record) != ('tolerance' in record):
            raise ValueError(f"{path}: reference and tolerance must be paired")
        missing = set(REQUIRED) - record.keys()
        if missing:
            raise ValueError(f"{path}: missing {sorted(missing)}")
        if record["status"] not in ("success", "failure"):
            raise ValueError(f"{path}: invalid status")
        if record["status"] == "success" and (
            not isinstance(record["value"], (int, float)) or
            isinstance(record["value"], bool) or not math.isfinite(record["value"])
        ):
            raise ValueError(f"{path}: invalid measurement")
        if record["status"] == "failure" and record["value"] is not None:
            raise ValueError(f"{path}: failed measurement must be null")
        if record["status"] == "failure" and not record.get("error"):
            raise ValueError(f"{path}: missing failure reason")
        rows.append((record, hashlib.sha256(raw).hexdigest()))
    if not rows:
        raise ValueError("No measured evidence supplied")
    lines = [f"# Benchmark evidence — {version}", "",
             "Reported observations, not independent certification. Failed runs are retained.", ""]
    for r, digest in rows:
        lines.extend([f"## {r['case']} — {r['framework']}", "",
                      f"- Status: {r['status']}",
                      f"- Metric: {r['metric']} = {r['value']} {r['unit']}",
                      f"- Seed: {r['seed']}",
                      f"- Hardware: {r['hardware']}",
                      f"- Commit: {r['commit']}",
                      f"- Environment: {r['environment']}",
                      f"- Protocol: {r['protocol']}",
                      f"- Evidence SHA256: {digest}",
                      f"- Command: `{r['command']}`"])
        if r.get("error"):
            lines.append(f"- Failure: {r['error']}")
        if "reference" in r:
            target, tol = r["reference"], r["tolerance"]
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (target, tol)) or tol < 0:
                raise ValueError("Invalid reference/tolerance")
            passed = r["status"] == "success" and abs(r["value"] - target) <= tol
            lines.append(f"- Reference: {target}; absolute tolerance: {tol}; pass: {passed}")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("evidence", type=Path, nargs="+")
    args = parser.parse_args()
    report = generate(args.version, sorted(args.evidence))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
