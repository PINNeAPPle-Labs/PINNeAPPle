"""The same 24 Latin-hypercube designs through the old solver (origin/main 021f3390b) and the fixed one.

Records the envelope flags and the QoIs of every run.

    python examples/crash_verification/results/campaign_old_vs_fixed.py out.json      (~25 min on 7 cores)
"""
import importlib.util
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OLD_REV = "021f3390b"
OLD = os.path.join(tempfile.gettempdir(), f"crash_fem_{OLD_REV}.py")


def run(args):
    version, d = args
    sys.path.insert(0, ROOT)
    from pinneapple_simulation.numerical_solvers import crash_cases as cc
    if version == "old":                                    # rebind crash_cases to the solver before the fixes
        spec = importlib.util.spec_from_file_location("pinneapple_simulation.numerical_solvers._crash_fem_old", OLD)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        cc.CrashSolver, cc.Material, cc.RigidPole = mod.CrashSolver, mod.Material, mod.RigidPole
    t0 = time.time()
    r = cc.pole_impact(d, end_time=1e-3, frames=11)
    return {"version": version, "design": d, "flag": bool(r.out_of_envelope), "reason": r.envelope_reason,
            "eroded": int(r.eroded[-1].sum()), "qoi": r.qoi(), "secs": time.time() - t0}


if __name__ == "__main__":
    if not os.path.exists(OLD):
        src = subprocess.run(["git", "-C", ROOT, "show", f"{OLD_REV}:pinneapple_simulation/numerical_solvers/crash_fem.py"],
                             check=True, capture_output=True, text=True).stdout
        with open(OLD, "w", encoding="utf-8") as fh:
            fh.write(src)
    sys.path.insert(0, ROOT)
    from pinneapple_simulation.numerical_solvers.crash_cases import sample_design
    designs = sample_design(rng=np.random.default_rng(0), n=24)
    jobs = [(v, d) for d in designs for v in ("old", "new")]
    out = []
    # one fresh process per job: a reused worker that ran an "old" job keeps crash_cases bound to the old solver
    with mp.get_context("spawn").Pool(7, maxtasksperchild=1) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs)):
            out.append(r)
            print(i + 1, r["version"], r["flag"], r["reason"], r["eroded"], f"{r['secs']:.0f}s", flush=True)
    with open(sys.argv[1], "w") as fh:
        json.dump(out, fh, indent=1)
