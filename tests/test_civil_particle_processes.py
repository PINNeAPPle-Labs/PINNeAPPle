"""Exercise the isolated ordinary fluid/granular process examples."""

import importlib.util
from pathlib import Path

import numpy as np


def test_civil_particle_processes(tmp_path):
    p = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "civil_particle_processes"
        / "process_demos.py"
    )
    spec = importlib.util.spec_from_file_location("civil_particle_processes", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.run(tmp_path)
    import json

    stats = json.loads((tmp_path / "process_checks.json").read_text())
    assert stats["water"]["finite"] and stats["water"]["contained"]
    assert stats["beads"]["finite"]
    assert stats["water"]["n_particles"] == 30
    assert stats["beads"]["n_particles"] == 12
    assert stats["water"]["final_front_m"] > stats["water"]["initial_front_m"]
    assert stats["beads"]["final_com_height_m"] < stats["beads"]["initial_com_height_m"]
    assert stats["beads"]["peak_contacts"] > 0
    with np.load(tmp_path / "process_snapshots.npz") as archive:
        assert archive["water"].shape == (11, 30, 2)
        assert archive["beads"].shape[1:] == (12, 3)
        assert all(np.isfinite(archive[k]).all() for k in ("water", "beads"))
    assert (tmp_path / "process_snapshots.png").is_file()
