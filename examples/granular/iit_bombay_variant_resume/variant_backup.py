# SPDX-License-Identifier: Apache-2.0
"""Archive a stable native sensitivity checkpoint, complete audit prefixes and measurement samples."""

import argparse
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np

from variant_common import (
    ROOT,
    check_state,
    plan,
    require_checkpoint,
    scan_audit,
    sha,
    state_from_binary,
    stream_until,
    write_audit,
    write_dump_frame,
)

if not __debug__:
    raise RuntimeError("Do not run safety/physics gates with optimized Python.")

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("folder", type=Path)
p.add_argument("stage", choices=("warmup", "collect"))
p.add_argument("step", type=int)
p.add_argument("checkpoint")
a = p.parse_args()
folder = a.folder.resolve()
cfg = plan(folder)
src, info = require_checkpoint(folder, a.stage, a.step, a.checkpoint)
source_hash = sha(src)
dest = ROOT / f"variant_checkpoint_{a.stage}_{a.step}"
dest.mkdir(exist_ok=False)
run = dest / "run25"
run.mkdir()
shutil.copy2(src, run / src.name)
assert sha(src) == sha(run / src.name) == source_hash
(run / "checkpoint-info.txt").write_text(info)
for n in (
    "hopper.in",
    "hopper.data",
    "hopper-config.json",
    "deck.sha256",
    "prep_plan.json",
    "opening_verified.json",
    "prep_final_physics.json",
    "probe_verified.json",
    "diagnostic_reflection.csv",
    "variant_plan.json",
    "variant_warmup_measurement.in",
    "initial_state_verified.json",
    "reference_state.npz",
    "run-console.log",
    "run-status.txt",
    "restart_state_verified.json",
):
    if (folder / n).is_file():
        shutil.copy2(folder / n, run / n)
ref = np.load(run / "reference_state.npz")["data"]
current, raw = state_from_binary(run, src.name, a.step)
side, glass = check_state(current, ref)
np.savez_compressed(run / "checkpoint_state.npz", step=a.step, data=current)
raw.unlink()
# At each stored sample the downward image flag is monotone. Preserve across recovery using the archived previous native state.
prev = (
    np.load(folder / "previous_checkpoint_state.npz")["data"]
    if (folder / "previous_checkpoint_state.npz").exists()
    else ref
)
prefix = (
    json.loads((folder / "sample_audit_prefix.json").read_text())
    if (folder / "sample_audit_prefix.json").exists()
    else {
        "downward_crossings": 0,
        "sample_count": 0,
        "min_side_m": float("inf"),
        "min_glass_m": float("inf"),
    }
)
count = prefix["sample_count"]
down = prefix["downward_crossings"]
mins = prefix["min_side_m"]
ming = prefix["min_glass_m"]
old = prev
paths = []
if a.stage == "warmup":
    paths = [(folder / "warmup_trajectory.dump", a.step)]
else:
    if (folder / "warmup_trajectory.dump").exists():
        paths.append((folder / "warmup_trajectory.dump", cfg["warmup_end"]))
    paths.append((folder / "trajectory.dump", a.step))
for path, stop in paths:
    for step, data in stream_until(path, stop):
        ss, gg = check_state(data, ref)
        mins = min(mins, ss)
        ming = min(ming, gg)
        delta = data[:, 9] - old[:, 9]
        assert np.all(delta <= 0), "reverse image transition"
        down += int(-delta.sum())
        old = data
        count += 1
ss, gg = check_state(current, ref)
mins = min(mins, ss)
ming = min(ming, gg)
delta = current[:, 9] - old[:, 9]
assert np.all(delta <= 0), "reverse image transition at checkpoint"
down += int(-delta.sum())
summary = {
    "downward_crossings": down,
    "sample_count": count,
    "min_side_m": mins,
    "min_glass_m": ming,
    "sampled_reverse_wraps": 0,
}
(run / "sample_audit_prefix.json").write_text(
    json.dumps(summary, indent=2, allow_nan=False) + "\n"
)
# Preserve validated event audit prefixes across phases. Native initial run has legacy measurement filename.
if a.stage == "warmup":
    warm = scan_audit(folder, "warmup", a.step, ref)
    collect = []
else:
    warm = scan_audit(folder, "warmup", cfg["warmup_end"], ref)
    collect = scan_audit(folder, "collect", a.step, ref)
    if (folder / "reflection_measurement.csv").is_file():
        collect += scan_audit(folder, "measurement", a.step, ref)
write_audit(run / "reflection_warmup_history.csv", warm)
write_audit(run / "reflection_collect_history.csv", collect)
# Persist complete measured samples up through actual checkpoint only; discard incomplete trailing writer frame.
if a.stage == "collect":
    with (run / "trajectory_history.dump").open("x") as h:
        last = None
        for path in (folder / "trajectory_history.dump", folder / "trajectory.dump"):
            for step, data in stream_until(path, a.step):
                if last is not None and step == last:
                    continue  # prior archived sample at same step kept; native restart verified separately.
                if last is not None and step != last + 25000:
                    raise ValueError("measurement trajectory gap")
                if last is None and step != 0:
                    raise ValueError("missing first measurement frame")
                write_dump_frame(h, step, data)
                last = step
        if last != a.step:
            raise ValueError("measurement checkpoint frame missing")
report = {
    "scope": "alternate top-reflection sensitivity, not exact article reproduction",
    "stage": a.stage,
    "step": a.step,
    "particle_count": 120000,
    "total_mass_kg": float(current[:, 8].sum()),
    "binary_sha256": source_hash,
    "min_side_center_clearance_m": side,
    "min_glass_center_clearance_m": glass,
    "warmup_reflection_count": len(warm),
    "collect_reflection_count": len(collect),
    "warmup_particle_impulse_kg_m_s": sum(float(r["delta_p_y_kg_m_s"]) for r in warm),
    "collect_particle_impulse_kg_m_s": sum(
        float(r["delta_p_y_kg_m_s"]) for r in collect
    ),
    "reflection_instantaneous_ke_change_J": sum(
        float(r["delta_ke_J"]) for r in warm + collect
    ),
    "sample_audit": summary,
}
(run / "checkpoint_verified.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
for n in (
    "variant_common.py",
    "variant_resume.py",
    "variant_backup.py",
    "build_variant.sh",
    "README_VARIANT.md",
    "finalize_full.py",
    "plot_hopper.py",
    "variant_finalize.py",
    "variant_plot_hopper.py",
    "validate_probe.py",
    "install.txt",
):
    if (ROOT / n).is_file():
        shutil.copy2(ROOT / n, dest / n)
shutil.copytree(ROOT / "variant_plugin", dest / "variant_plugin")
if (ROOT / "overlay").is_dir():
    shutil.copytree(
        ROOT / "overlay", dest / "overlay", ignore=shutil.ignore_patterns("__pycache__")
    )
files = sorted(
    p for p in dest.rglob("*") if p.is_file() and p.name != "CHECKSUMS.sha256"
)
(dest / "CHECKSUMS.sha256").write_text(
    "".join(f"{sha(p)}  {p.relative_to(dest)}\n" for p in files)
)
archive = ROOT / f"IIT_Bombay_25mm_variant_{a.stage}_{a.step}_verified.tar.gz"
with tarfile.open(archive, "x:gz") as f:
    f.add(dest, arcname=".")
print("ARCHIVE", archive, sha(archive), archive.stat().st_size)
