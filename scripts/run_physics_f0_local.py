"""Run F0 audit locally from an installed checkout; never infer success."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    commands = [
        ("source", [sys.executable, "scripts/audit_physics_foundation.py", "--root", str(root), "--output", str(out / "source.json")]),
        ("registry", [sys.executable, "-m", "scripts.reconcile_physics_foundation", "--output", str(out / "registry.json")]),
        ("tests", [sys.executable, "-m", "pytest", "tests/pinneapple_physics/test_physics_library.py", "-q", "--junitxml=" + str(out / "tests.xml")]),
    ]
    results = []
    for name, cmd in commands:
        with (out / (name + ".log")).open("w", encoding="utf-8") as log:
            result = subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        results.append({"step": name, "returncode": result.returncode})
    (out / "execution.json").write_text(json.dumps({"steps": results, "semantic_review": "pending"}, indent=2))
    return int(any(r["returncode"] != 0 for r in results))

if __name__ == "__main__":
    sys.exit(main())
