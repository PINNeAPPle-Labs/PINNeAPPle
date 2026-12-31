# SPDX-License-Identifier: Apache-2.0
"""Recover exact variant checkpoint with phase-specific fresh event logs and strict verification."""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from variant_common import (
    ROOT,
    check_state,
    plan,
    read_dump,
    require_checkpoint,
    sha,
    state_from_binary,
)

if not __debug__:
    raise RuntimeError("Do not run safety/physics gates with optimized Python.")

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("folder", type=Path)
p.add_argument("stage", choices=("warmup", "collect"))
p.add_argument("step", type=int)
p.add_argument("checkpoint")
p.add_argument("--confirm-stopped", action="store_true")
p.add_argument("--probe-only", action="store_true")
a = p.parse_args()
folder = a.folder.resolve()
if not a.confirm_stopped:
    raise SystemExit(
        "Confirm previous process has actually terminated; never duplicate"
    )
if not a.probe_only:
    for s in folder.parent.glob("*/run-status.txt"):
        log = s.parent / "run-console.log"
        if (
            "exit=" not in s.read_text()
            and log.exists()
            and time.time() - log.stat().st_mtime < 180
        ):
            raise SystemExit("possible active solver, refuse duplicate")
src, info = require_checkpoint(folder, a.stage, a.step, a.checkpoint)
before = sha(src)
cfg = plan(folder)
if sha(ROOT / "variant_plugin/top_return_reflect.cpp") != cfg["plugin_source_sha256"]:
    raise SystemExit("variant source changed")
res = (
    folder.parent
    / f"{folder.name}_{'probe' if a.probe_only else 'resume'}_{a.stage}_{a.step}"
)
res.mkdir(exist_ok=False)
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
    "reflection_warmup_history.csv",
    "reflection_collect_history.csv",
    "trajectory_history.dump",
    "sample_audit_prefix.json",
    "checkpoint_verified.json",
):
    if (folder / n).is_file():
        shutil.copy2(folder / n, res / n)
shutil.copy2(src, res / src.name)
assert sha(src) == sha(res / src.name) == before
(res / "checkpoint-info.txt").write_text(info)
ref = np.load(res / "reference_state.npz")["data"]
d, raw = state_from_binary(res, src.name, a.step, "verify_before")
check_state(d, ref)
np.savez_compressed(res / "previous_checkpoint_state.npz", step=a.step, data=d)
base = (
    (folder / "variant_warmup_measurement.in")
    .read_text()
    .split("dump warmup")[0]
    .replace("read_restart probe_done.restart", "read_restart " + a.checkpoint)
    .replace("reflection_warmup.csv", f"reflection_{a.stage}.csv")
)
probe = (
    base.replace(f"reflection_{a.stage}.csv", "initial_probe_reflection.csv")
    + "run 0\nwrite_dump all custom verify_after.dump id x y z vx vy vz diameter mass iy modify sort id format float %.12g\n"
)
(res / "verify_initial.in").write_text(probe)
with (res / "verify_initial.log").open("w") as f:
    subprocess.run(
        [
            "lmp",
            "-sf",
            "omp",
            "-pk",
            "omp",
            str(cfg["threads"]),
            "-in",
            "verify_initial.in",
            "-log",
            "none",
            "-nonbuf",
        ],
        cwd=res,
        stdout=f,
        stderr=subprocess.STDOUT,
        timeout=120,
        check=True,
    )
s, b = next(read_dump(res / "verify_after.dump"))
assert s == a.step and np.array_equal(d, b), "native state changed on variant setup"
report = {
    "status": "verified_variant_resume",
    "step": a.step,
    "stage": a.stage,
    "exact_all_ten_fields": True,
    "probe_steps": 0,
    "mass_kg": float(d[:, 8].sum()),
    "checkpoint_sha256": before,
}
(res / "restart_state_verified.json").write_text(json.dumps(report, indent=2) + "\n")
print(report)
if a.probe_only:
    raise SystemExit(0)
if a.stage == "warmup":
    base += "dump warmup all custom 25000 warmup_trajectory.dump id x y z vx vy vz diameter mass iy\ndump_modify warmup sort id format float %.12g first yes\nrestart 25000 warmup_A.restart warmup_B.restart\n"
    if cfg["warmup_end"] > a.step:
        base += f"run {cfg['warmup_end'] - a.step}\n"
    base += "write_restart warmup_done.restart\nundump warmup\nrestart 0\nunfix cap\nreset_timestep 0\nfix cap all top/return/reflect reflection_collect.csv\n"
    start = 0
else:
    start = a.step
base += "dump track all custom 25000 trajectory.dump id x y z vx vy vz diameter mass iy\ndump_modify track sort id format float %.12g first yes\nrestart 25000 collect_A.restart collect_B.restart\n"
if cfg["measurement_steps"] > start:
    base += f"run {cfg['measurement_steps'] - start}\n"
base += "write_restart collect_done.restart\nrestart 0\nwrite_dump all custom final.dump id x y z vx vy vz diameter mass iy modify sort id format float %.12g\n"
out = res / f"resume_{a.stage}_{a.step}.in"
out.write_text(base)
print(str(out), sha(out))
