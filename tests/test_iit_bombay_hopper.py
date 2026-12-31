"""IIT Bombay hopper: source, fail-closed admission and real optional LAMMPS smoke."""

import os
import shutil

import numpy as np
import pytest
from pinneapple_simulation.granular import iit_bombay_hopper as h


@pytest.mark.parametrize("opening", [10, 15, 20, 25, 30, 35])
def test_paper_deck(case_dir, opening):
    case = h.paper_case(opening)
    rec = h.prepare(case, case_dir)
    assert rec["case"]["particles"] == 120000
    assert rec["case"]["warmup_steps"] == 1666667
    assert rec["case"]["steps"] == 500000
    assert rec["qualification"] == "not_run"
    assert rec["geometry_si"]["periodic_axis"] == "y"
    assert "atom_style sphere 1" in (case_dir / "hopper.in").read_text()
    assert "120000 atoms" in (case_dir / "hopper.data").read_text()
    assert "run 500000" in (case_dir / "hopper.in").read_text()
    assert rec["data_sha256"] == h._sha(case_dir / "hopper.data")


@pytest.fixture
def case_dir(tmp_path):
    return tmp_path / "case"


def test_deterministic_pack(tmp_path):
    a = h.prepare(h.HopperCase(), tmp_path / "a")
    b = h.prepare(h.HopperCase(), tmp_path / "b")
    assert a["data_sha256"] == b["data_sha256"]
    assert a["deck_sha256"] == b["deck_sha256"]
    with pytest.raises(FileExistsError):
        h.prepare(h.HopperCase(), tmp_path / "a")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"opening_mm": float("nan")},
        {"opening_mm": 100},
        {"seed": True},
        {"particles": 1501},
        {"steps": 30001},
        {"mode": "paper"},
        {"warmup_steps": 5},
    ],
)
def test_bounded_invalid(kwargs):
    with pytest.raises(ValueError):
        h.HopperCase(**kwargs)


def test_source_references_not_cross_mapped():
    ref = h.jfm_reference()
    assert ref["doi"] == h.JFM_DOI
    assert ref["exact_25mm_kg_s"] == 0.229
    assert (
        abs(ref["rows"][3]["mass_flow_kg_s"] - 0.229)
        < ref["rows"][3]["digitization_half_width_kg_s"]
    )
    a = h.pre_audit()
    assert a["article"] == h.PRE_DOI != h.JFM_DOI
    assert a["source_md5"] == h.EXPT_MD5
    assert [t["numeric_rows"] for t in a["tables"]] == [43, 1849, 43, 1849]
    assert all(len(v["values"]) == 43 for v in a["profiles_numeric_only"].values())
    assert all(
        max(row[0] for row in v["values"]) < -10
        for v in a["profiles_numeric_only"].values()
    )


def test_wrong_source_rejected(tmp_path):
    f = tmp_path / "not-experiment.numbers"
    f.write_bytes(b"not the measured workbook")
    with pytest.raises(ValueError, match="checksum"):
        h.export_pre_profiles(f, tmp_path / "out")


def test_truncated_dump_rejected(tmp_path):
    f = tmp_path / "dump"
    f.write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS f p f\n-1 1\n0 1\n-1 1\nITEM: ATOMS id x y z vx vy vz diameter mass iy\n1 0 0 0 0 0 0 .001 .001 0\n"
    )
    with pytest.raises(ValueError):
        list(h.read_dump(f))


@pytest.mark.skipif(
    not shutil.which(os.environ.get("PINNEAPPLE_TEST_LMP", "lmp")),
    reason="optional LAMMPS granular executable absent",
)
def test_real_lammps(tmp_path):
    case = h.HopperCase(particles=600, steps=12000)
    r = h.run(
        case,
        tmp_path / "smoke",
        executable=os.environ.get("PINNEAPPLE_TEST_LMP", "lmp"),
    )
    assert r["particle_count"] == 600
    assert r["mass_relative_defect"] < 1e-12
    assert r["target_mass_relative_defect"] < 1e-9
    assert r["net_crossing_mass_kg"] > 0
    assert r["mass_flow_rel_error"] is None
    assert r["qualification"] == "unvalidated" and r["status"] == "REVIEW"
    with np.load(tmp_path / "smoke" / "hopper-fields.npz") as archive:
        assert archive["position_m"].shape[1:] == (600, 3)
        assert np.isfinite(archive["position_m"]).all()


@pytest.mark.parametrize(
    "diameter,mass,image",
    [(-0.001, 0.001, 0), (0.001, -0.001, 0), (0.001, 0.001, 0.2), (0.001, 0.001, 0)],
)
def test_invalid_particle_properties(tmp_path, diameter, mass, image):
    f = tmp_path / "dump"
    f.write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS f p f\n-1 1\n0 1\n-1 1\nITEM: ATOMS id x y z vx vy vz diameter mass iy\n"
        f"1 0 0 0 0 0 0 {diameter} {mass} {image}\n"
    )
    with pytest.raises(ValueError):
        list(h.read_dump(f))
