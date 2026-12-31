# SPDX-License-Identifier: Apache-2.0
"""Reassemble and verify actual stopped native simulation data; no timestep advanced."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np

from variant_common import check_state, require_checkpoint, sha, state_from_binary

if not __debug__:
    raise RuntimeError("Do not run safety/physics gates with optimized Python.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("run25"))
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    dest = args.out.resolve()
    dest.mkdir(exist_ok=False)
    for src in (root / "run25_template").iterdir():
        if src.is_file():
            shutil.copy2(src, dest / src.name)
    manifest = json.loads((root / "checkpoint-manifest.json").read_text())
    if (
        manifest["step"] != 1175000
        or manifest["phase"] != "warmup"
        or manifest["native_filename"] != "warmup_A.restart"
    ):
        raise ValueError("unexpected checkpoint case")
    packed = dest / "checkpoint.restart.gz"
    with packed.open("xb") as stream:
        for index, part in enumerate(manifest["parts"]):
            if (
                part["index"] != index
                or part["name"] != f"checkpoint.restart.gz.part-{index:02d}"
            ):
                raise ValueError("wrong part ordering or name")
            source = root / "checkpoint_parts" / part["name"]
            if source.stat().st_size != part["bytes"] or sha(source) != part["sha256"]:
                raise ValueError(f"invalid checkpoint part {index}")
            with source.open("rb") as f:
                shutil.copyfileobj(f, stream)
    if (
        packed.stat().st_size != manifest["gzip_bytes"]
        or sha(packed) != manifest["gzip_sha256"]
    ):
        raise ValueError("assembled gzip checksum mismatch")
    native = dest / manifest["native_filename"]
    with gzip.open(packed, "rb") as src, native.open("xb") as out:
        shutil.copyfileobj(src, out)
    if sha(native) != manifest["native_sha256"]:
        raise ValueError("decompressed native checkpoint checksum mismatch")
    _, info = require_checkpoint(dest, manifest["phase"], manifest["step"], native.name)
    (dest / "checkpoint-info.txt").write_text(info)
    d, raw = state_from_binary(dest, native.name, manifest["step"])
    check_state(d, d)
    target = json.loads((dest / "hopper-config.json").read_text())[
        "initial_target_mass_kg"
    ]
    mass = float(d[:, 8].sum())
    if len(d) != 120000 or abs(mass - target) / target > 1e-9:
        raise ValueError("mass or particle count mismatch")
    # The reference for invariant ID/diameter/mass checks is the exact resumed native state.
    # The historical sampled audit prefix is preserved independently in run25_template.
    np.savez_compressed(dest / "reference_state.npz", step=manifest["step"], data=d)
    np.savez_compressed(dest / "checkpoint_state.npz", step=manifest["step"], data=d)
    raw.unlink()
    report = {
        "status": "verified_actual_native_data_no_time_advance",
        "step": manifest["step"],
        "particles": len(d),
        "mass_kg": mass,
        "native_sha256": sha(native),
        "scope": manifest["scope"],
    }
    (dest / "materialization_verified.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
