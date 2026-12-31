# SPDX-License-Identifier: Apache-2.0
"""Finalize only a complete actual alternate run; tag all artifacts sensitivity/REVIEW."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from pinneapple_simulation.granular.iit_bombay_hopper import DT, analyze, paper_case

from variant_common import (
    check_state,
    plan,
    read_dump,
    scan_audit,
    stream_until,
    write_audit,
    write_dump_frame,
)

if not __debug__:
    raise RuntimeError("Do not run safety/physics gates with optimized Python.")

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("folder", type=Path)
p.add_argument("out", type=Path)
a = p.parse_args()
f = a.folder.resolve()
out = a.out.resolve()
cfg = plan(f)
assert (
    "exit=0" in (f / "run-status.txt").read_text() and (f / "final.dump").is_file()
), "native solver incomplete"
ref = np.load(f / "reference_state.npz")["data"]
end, final = next(read_dump(f / "final.dump"))
assert end == cfg["measurement_steps"]
check_state(final, ref)
out.mkdir(exist_ok=False)
shutil.copy2(f / "hopper-config.json", out / "hopper-config.json")
shutil.copy2(f / "final.dump", out / "final.dump")
shutil.copy2(f / "variant_plan.json", out / "variant_plan.json")


# Native LAMMPS sometimes remaps bottom crossings during restart setup, so for duplicate
# checkpoint validation compare physical unwrapped y and all other state columns. Keep first raw sample.
def equivalent(a, b):
    if not np.array_equal(a[:, 0], b[:, 0]) or not np.array_equal(a[:, 7:9], b[:, 7:9]):
        return False
    c = a.copy()
    d = b.copy()
    c[:, 2] += c[:, 9] * 0.385
    d[:, 2] += d[:, 9] * 0.385
    return np.allclose(c[:, :9], d[:, :9], rtol=1e-10, atol=1e-11)


steps = []
last = None
frames = []
for path in [f / "trajectory_history.dump", f / "trajectory.dump"]:
    for step, data in stream_until(path, end):
        check_state(data, ref)
        if steps and step == steps[-1]:
            if not equivalent(last, data):
                raise ValueError("inconsistent checkpoint sample")
            continue
        if steps and step != steps[-1] + 25000:
            raise ValueError("measurement gap")
        if steps and np.any(data[:, 9] > last[:, 9]):
            raise ValueError("reverse sampled wrap")
        steps.append(step)
        frames.append(data)
        last = data
assert steps == list(range(0, cfg["measurement_steps"] + 1, 25000)), (
    "incomplete actual measurement frame coverage"
)
assert equivalent(frames[-1], final), "final dump disagrees with last measurement frame"
with (out / "trajectory.dump").open("x") as h:
    for step, d in zip(steps, frames):
        write_dump_frame(h, step, d)
warm = scan_audit(f, "warmup", cfg["warmup_end"], ref)
collect = scan_audit(f, "collect", end, ref)
if (f / "reflection_measurement.csv").exists():
    collect += scan_audit(f, "measurement", end, ref)
write_audit(out / "reflection_warmup.csv", warm)
write_audit(out / "reflection_measurement.csv", collect)
case = paper_case(25)
provenance = json.loads((out / "hopper-config.json").read_text())
provenance["boundary_variant"] = cfg["variant"]
provenance["warmup_start_absolute"] = cfg["warmup_start"]
provenance["warmup_steps"] = cfg["warmup_steps"]
result = analyze(case, out, provenance)
result["scope"] = (
    "Alternate ideal unidirectional top-return sensitivity case, not exact JFM reproduction"
)
result["status"] = "REVIEW"
result["qualification"] = "unvalidated"
result["limits"].append(
    "New ideal upper center-plane specular return rule not specified by article; no source-exact or industrial qualification claim."
)
(out / "hopper-result.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
)
flow = np.loadtxt(out / "hopper-flow.csv", delimiter=",", skiprows=1)
seconds = flow[:, 0]
cross = flow[:, 2]
slopes = np.diff(cross) / np.diff(seconds)
flux = float(result["net_flux_kg_s"])
h1 = float((cross[10] - cross[0]) / (seconds[10] - seconds[0]))
h2 = float((cross[-1] - cross[10]) / (seconds[-1] - seconds[10]))
summary = {
    "scope": result["scope"],
    "qualification": "REVIEW",
    "reference_kg_s": 0.229,
    "variant_flux_kg_s": flux,
    "relative_difference_to_25mm_calibration": abs(flux - 0.229) / 0.229,
    "first_half_flux_kg_s": h1,
    "second_half_flux_kg_s": h2,
    "half_difference_relative": abs(h2 - h1) / max(abs(flux), 1e-12),
    "interval_flux_std_kg_s": float(np.std(slopes, ddof=1)),
    "measurement_duration_s": cfg["measurement_steps"] * DT,
    "measurement_samples": len(steps),
    "warmup_reflections": len(warm),
    "measurement_reflections": len(collect),
    "warmup_impulse_kg_m_s": sum(float(r["delta_p_y_kg_m_s"]) for r in warm),
    "measurement_impulse_kg_m_s": sum(float(r["delta_p_y_kg_m_s"]) for r in collect),
    "reflection_delta_ke_J": sum(float(r["delta_ke_J"]) for r in warm + collect),
    "limits": "Nominal 2s warmup not proof of stationarity. Only alternate 25mm comparison, no author-specified return wall, no independent held-out validation; no fit to measured flux.",
}
(out / "stationarity-and-comparison.json").write_text(
    json.dumps(summary, indent=2, allow_nan=False) + "\n"
)
print(summary)
