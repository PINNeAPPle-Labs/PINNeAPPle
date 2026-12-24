"""Execute real native particle use-case computations; no mocking."""
import runpy
from pathlib import Path

import numpy as np


def test_native_particle_examples():
    script = Path(__file__).resolve().parents[1] / "examples" / "particle_methods" / "run.py"
    runner = runpy.run_path(str(script))
    rows, arrays = runner["run_all"]()
    assert len(rows) == 11
    assert all(row["passes"] for row in rows), rows
    assert all(np.isfinite(values).all() for values in arrays.values())
    assert arrays["wcsph"].shape == (11, 27, 3)
    assert arrays["dfsph"].shape == arrays["isph"].shape == arrays["wcsph"].shape
    assert len(arrays["md_energy"]) == 301
    assert len(arrays["geo_mpm"]) > 2


def test_interacting_process_demos(tmp_path):
    import json

    script = Path(__file__).resolve().parents[1] / "examples" / "particle_methods" / "process_demos.py"
    runner = runpy.run_path(str(script))
    runner["run"](tmp_path)
    report = json.loads((tmp_path / "process_checks.json").read_text())
    w, b = report["water"], report["beads"]
    assert w["finite"] and w["contained"]
    assert w["final_front_m"] > w["initial_front_m"]
    assert b["finite"] and b["peak_contacts"] > 0
    assert b["final_com_height_m"] < b["initial_com_height_m"]
    with np.load(tmp_path / "process_snapshots.npz", allow_pickle=False) as arrays:
        assert arrays["water"].shape[1:] == (30, 2)
        assert arrays["beads"].shape[1:] == (12, 3)
    assert (tmp_path / "process_snapshots.png").stat().st_size > 1000
