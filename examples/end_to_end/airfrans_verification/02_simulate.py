"""Stage 2: answer every case, five different ways.

    python examples/end_to_end/airfrans_verification/02_simulate.py --workers 2
    python examples/end_to_end/airfrans_verification/02_simulate.py --variants rans_wall --overwrite

The five methods are described in :mod:`pinneapple_autolab.domains.airfrans_proof`: two that compute the inviscid flow
in seconds and three that solve the Reynolds-averaged equations in OpenFOAM. Each one writes its own record -- what it
produced, what it sampled, and what happened at every step -- so a run can be interrupted and resumed, and so a failed
build stays on disk as a failed build instead of disappearing into a mean.

The records land in ``results/simulations/<variant>/<case>.json``; the case directory itself (the mesh and the
OpenFOAM fields) stays in ``_runs/`` and is not committed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

RUNS = os.path.join(HERE, "_runs", "cfd")
CASES = os.path.join(HERE, "results", "cases.json")
#: the case every method is drawn on, so the five pictures are the same case answered five ways
FIGURE_CASE = json.load(open(CASES))["cases"][0]["identity"]["case_id"] if os.path.exists(CASES) else ""
RESULTS = os.path.join(HERE, "results", "simulations")


def _one(task: tuple[str, str, str, int, bool]) -> tuple[str, str, dict]:
    variant, case_id, folder, procs, overwrite = task
    from pinneapple_autolab.domains import airfrans_proof as proof
    from pinneapple_simulation.pipelines.airfrans_benchmark.identity import CaseIdentity

    identity = CaseIdentity.from_name(case_id)
    started = time.time()
    record = proof.run_variant(variant, identity, folder, grid=proof.lattice(), procs=procs, overwrite=overwrite)
    record["seconds"] = round(time.time() - started, 1)
    if case_id != FIGURE_CASE:
        # the field is what the picture is drawn from and nothing else: kept for the illustrated case, dropped
        # elsewhere so a result record stays a record and not an array dump
        for key in ("cp_field", "speed_field", "u_field", "v_field", "inside"):
            record.pop(key, None)
    os.makedirs(os.path.join(RESULTS, variant), exist_ok=True)
    target = os.path.join(RESULTS, variant, f"{case_id}.json")
    with open(target, "w") as handle:
        json.dump(record, handle, indent=1, default=float)
    return variant, case_id, record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from pinneapple_autolab.domains.airfrans_proof import VARIANT_KEYS

    with open(os.path.join(HERE, "results", "cases.json")) as handle:
        cases = [row["identity"]["case_id"] for row in json.load(handle)["cases"]]
    cases = args.cases or cases
    variants = args.variants or list(VARIANT_KEYS)
    tasks = []
    for variant in variants:
        for case_id in cases:
            target = os.path.join(RESULTS, variant, f"{case_id}.json")
            if os.path.exists(target) and not args.overwrite:
                continue
            tasks.append((variant, case_id, RUNS, 2, args.overwrite))
    if not tasks:
        print("every case already has its record; nothing to do")
        return 0
    print(f"{len(tasks)} runs on {args.workers} workers")
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_one, task): task for task in tasks}
        for done, future in enumerate(as_completed(futures), 1):
            variant, case_id, record = future.result()
            flag = "ok " if record.get("ok") else "FAIL"
            detail = ""
            if record.get("ok"):
                detail = f"Cl {record['cl']:+.4f}  Cd {record['cd']:.5f}  ({record['seconds']} s)"
            else:
                detail = record.get("error", "no coefficients")
                failures += 1
            print(f"[{done}/{len(tasks)}] {flag} {variant:12s} {case_id:52s} {detail}")
    print(f"\n{failures} run(s) did not produce an answer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
