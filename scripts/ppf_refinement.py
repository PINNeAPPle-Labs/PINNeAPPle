"""Refine the moving sheet only. Leave the fixed faceted collider unchanged."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def compare(root):
    rows = []
    for resolution in (16, 32, 64):
        path = root / str(resolution) / "series.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["length_unit"] != "m" or data["sphere"] != [0, -0.55, 0, 0.5]:
            raise ValueError("Incompatible drape setup")
        frames = data["frames"]
        if [r["frame"] for r in frames] != list(range(1, 50, 4)):
            raise ValueError("Mismatched snapshots")
        values = np.array([[r["max_displacement"], r["max_pin_drift"], r["min_nodal_gap"]]
                           for r in frames])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite diagnostics")
        result = dict(resolution=resolution, max_pin_drift_m=float(values[:, 1].max()),
                      min_nodal_gap_m=float(values[:, 2].min()))
        if rows:
            result["max_change_in_peak_displacement_m"] = float(abs(values[:, 0] - previous).max())
        rows.append(result)
        previous = values[:, 0]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--license", required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=False)
    for res in (16, 32, 64):
        subprocess.run([sys.executable, str(Path(__file__).with_name("ppf_drape.py")),
                        str(args.root / str(res)), "--resolution", str(res), "--license", args.license],
                       check=True)
    report = json.dumps(compare(args.root), indent=2, allow_nan=False)
    (args.root / "refinement.json").write_text(report, encoding="utf-8")
    print(report)
