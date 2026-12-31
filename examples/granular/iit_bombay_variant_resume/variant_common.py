# SPDX-License-Identifier: Apache-2.0
"""Native restart and audit helpers for the experimental alternate hopper boundary."""

import csv
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from pinneapple_simulation.granular.iit_bombay_hopper import read_dump

if not __debug__:
    raise RuntimeError("Do not run safety/physics gates with optimized Python.")

ROOT = Path(__file__).resolve().parent
COLUMNS = [
    "step",
    "id",
    "mass_kg",
    "x_m",
    "z_m",
    "y_trial_m",
    "y_reflected_m",
    "vy_trial_m_s",
    "vy_reflected_m_s",
    "delta_p_y_kg_m_s",
    "delta_ke_J",
    "packed_image",
]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan(folder):
    return json.loads((folder / "variant_plan.json").read_text())


def bounds(p, stage):
    return (
        (p["warmup_start"], p["warmup_end"])
        if stage == "warmup"
        else (0, p["measurement_steps"])
    )


def require_checkpoint(folder, stage, step, name):
    p = plan(folder)
    lo, hi = bounds(p, stage)
    src = folder / name
    if (
        not lo <= step <= hi
        or name
        not in {f"{stage}_A.restart", f"{stage}_B.restart", f"{stage}_done.restart"}
        or not src.is_file()
    ):
        raise ValueError("invalid phase, step or native checkpoint")
    if name.endswith("_done.restart") and step != hi:
        raise ValueError("phase complete checkpoint wrong step")
    info = subprocess.run(
        ["lmp", "-restart2info", str(src), "-log", "none"],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    for pattern in [
        r"Atoms\s*=\s*120000\b",
        r"Current timestep number\s*=\s*" + str(step) + r"\b",
        r"Current timestep size\s*=\s*1.2e-06",
        r"Boundaries\s*=\s*f,f p,p f,f",
        r"gran/hooke/history",
    ]:
        if not re.search(pattern, info):
            raise ValueError("native header mismatch")
    return src, info


def state_from_binary(directory, name, expected_step, prefix="checkpoint"):
    script = directory / f"{prefix}_state.in"
    dump = directory / f"{prefix}_state.dump"
    log = directory / f"{prefix}_state.log"
    if dump.exists():
        raise ValueError("do not overwrite checkpoint extraction")
    script.write_text(
        f"read_restart {name}\nwrite_dump all custom {dump.name} id x y z vx vy vz diameter mass iy modify sort id format float %.12g\n"
    )
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with log.open("w") as f:
        subprocess.run(
            ["lmp", "-in", script.name, "-log", "none", "-nonbuf"],
            cwd=directory,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=True,
            env=env,
        )
    step, data = next(read_dump(dump))
    assert step == expected_step and data.shape == (120000, 10)
    return data, dump


def check_state(d, ref):
    assert (
        d.shape == (120000, 10)
        and np.array_equal(d[:, 0], ref[:, 0])
        and np.array_equal(d[:, 7:9], ref[:, 7:9])
        and np.isfinite(d).all()
    )
    side = float(
        np.min((0.0125 + d[:, 2] * 0.363970234266 - np.abs(d[:, 1])) * 0.939692620786)
    )
    glass = float(np.min(0.006 - np.abs(d[:, 3])))
    if min(side, glass) < 0 or np.max(d[:, 2]) >= 0.385:
        raise ValueError("invalid geometry or upper escape")
    return side, glass


def scan_audit(folder, phase, stop, reference):
    out = []
    seen = set()
    for file in [
        folder / f"reflection_{phase}_history.csv",
        folder / f"reflection_{phase}.csv",
    ]:
        if not file.exists():
            continue
        # Native plugin flushes each row; incomplete trailing row after process interruption excluded, never imputed.
        with file.open() as h:
            reader = csv.DictReader(h)
            assert reader.fieldnames == COLUMNS
            for r in reader:
                if None in r or any(v is None or v == "" for v in r.values()):
                    break
                step = int(r["step"])
                key = (step, int(r["id"]))
                id = key[1]
                if step > stop:
                    continue
                if key in seen:
                    raise ValueError("duplicate reflection audit event")
                seen.add(key)
                m = float(r["mass_kg"])
                vi = float(r["vy_trial_m_s"])
                vf = float(r["vy_reflected_m_s"])
                y0 = float(r["y_trial_m"])
                y1 = float(r["y_reflected_m"])
                dp = float(r["delta_p_y_kg_m_s"])
                de = float(r["delta_ke_J"])
                if not (
                    1 <= id <= 120000
                    and np.isclose(m, reference[id - 1, 8], rtol=1e-10, atol=0)
                    and vi > 0
                    and vf == -vi
                    and y0 >= 0.385
                    and y1 < 0.385
                    and np.isclose(y0 + y1, 0.77, rtol=0, atol=1e-15)
                    and np.isclose(dp, -2 * m * vi, rtol=1e-14, atol=0)
                    and de == 0
                ):
                    raise ValueError("invalid reflection audit")
                out.append(r)
    out.sort(key=lambda r: (int(r["step"]), int(r["id"])))
    return out


def write_audit(path, rows):
    with Path(path).open("x") as h:
        w = csv.DictWriter(h, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def stream_until(path, stop):
    if not path.exists():
        return
    for step, data in read_dump(path):
        if step > stop:
            break
        yield step, data
        if step == stop:
            break


def write_dump_frame(h, step, data):
    h.write(
        f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{len(data)}\nITEM: BOX BOUNDS ff pp ff\n-0.155628540192 0.155628540192\n0 0.385\n-0.006 0.006\nITEM: ATOMS id x y z vx vy vz diameter mass iy\n"
    )
    np.savetxt(h, data, fmt=["%d"] + ["%.12g"] * 8 + ["%d"])
