"""Separate static and free-modal native regression tests."""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "benchmarks/industrial/civil_paired_beam_references/run.py"
)
SPEC = importlib.util.spec_from_file_location("civil_paired_beam_references", SOURCE)
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_fixed_designs():
    assert study.designs() == study.designs()
    assert len({(p["L"], p["W"], p["H"]) for p in study.designs()}) == 16
    with pytest.raises(ValueError, match="low-load"):
        study.scope(dict(study.designs()[0], P=1000.0))


def test_actual_static_and_modal_are_distinct(tmp_path):
    if not shutil.which("ccx"):
        pytest.skip("native CalculiX required")
    p = {"L": 0.2, "W": 0.01, "H": 0.02, "P": 0.1}
    s = study.static(p, tmp_path / "static", (12, 2, 4))
    m = study.modal(p, tmp_path / "modal", (12, 2, 4))
    assert s["force_error"] < 1e-4 and s["moment_error"] < 1e-4
    assert s["same_mesh_displacement_error"] < 0.001 and s["energy_error"] < 1e-7
    assert s["deflection_error"] < 0.03
    assert m["frequency_error"] < 0.02 and m["shape_error"] < 0.03
    assert len(m["frequencies_Hz"]) == 4
    assert np.load(tmp_path / "modal" / "fields.npz")["native_modes"].shape[0] == 4
    assert "*CLOAD" in (tmp_path / "static" / "job.inp").read_text()
    assert "*CLOAD" not in (tmp_path / "modal" / "job.inp").read_text()


def test_mode_table_mismatch_fails_closed(tmp_path):
    dat = tmp_path / "job.dat"
    frd = tmp_path / "job.frd"
    dat.write_text(
        "E I G E N V A L U E   O U T P U T\n"
        + "\n".join(f"{i} 100 10 {i} 0" for i in range(1, 5))
        + "\nP A R T I C I P A T I O N"
    )
    frd.write_text("\n".join(f"100CL {i} {i}.0" for i in range(1, 5)))
    assert np.array_equal(study.read_frequencies(dat, frd), [1, 2, 3, 4])
    frd.write_text("100CL 1 9.0")
    with pytest.raises(ValueError, match="disagree"):
        study.read_frequencies(dat, frd)
