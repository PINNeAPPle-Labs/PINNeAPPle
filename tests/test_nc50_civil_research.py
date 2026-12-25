"""Tests limited to the new representative civilian static specimen."""

import numpy as np
import pytest

from pinneapple_presets import load, names
from pinneapple_presets.cases.nc50_reference import (
    NC50Config,
    annular_patch,
    build_mesh,
    bulk_energy,
    deck,
    diagnostics,
    run_case,
    screens,
    surface_triangles,
)
from pinneapple_simulation.external_solvers.calculix.runner import ccx_executable


def test_registry_and_mesh():
    assert "nc50_civil_static_research" in names()
    p = load("nc50_civil_static_research")
    assert "not API" in p.validity
    assert not p.has_optimization and p.surrogate_spec is None
    c = NC50Config(sectors=12, cells_per_pitch=4, radial_cells=2)
    m = build_mesh(c)
    assert len(m["nodes"]) == 2592 and len(m["elements"]) == 1728
    assert len(set(m["regions"])) == 2
    pin, box = (set(m["elements"][m["regions"] == i].ravel()) for i in (0, 1))
    assert not pin.intersection(box)
    assert all(len(a) > 0 for a in m["surfaces"].values())
    en, vol, jac = bulk_energy(c, m["nodes"], m["elements"], np.zeros_like(m["nodes"]))
    assert en == 0 and vol > 0 and jac > 0
    assert len(surface_triangles(m["elements"][m["regions"] == 0])) > 0
    text = deck(c, m)
    assert text.count("*CONTACT PAIR") == 2 and "*PRE-TENSION" not in text
    with pytest.raises(ValueError):
        NC50Config(displacement_m=1e-6)


@pytest.mark.skipif(not ccx_executable(), reason="native CalculiX unavailable")
def test_actual_native_low_resolution(tmp_path):
    c = NC50Config(sectors=12, cells_per_pitch=4, radial_cells=2)
    m, r = run_case(c, tmp_path / "native")
    o, f = diagnostics(c, m, r.frd, tmp_path / "native/job.dat")
    assert all(ok for _, ok, _, _ in screens(o))
    assert o["thread_contact_axial_n"] > 0
    assert o["shoulder_contact_axial_n"] > 0
    assert f["displacement"].shape == (len(m["nodes"]), 3)
    assert o["bulk_energy_relative"] < 0.002
    from benchmarks.industrial.nc50_civil_research.run import verify_replay

    verify_replay(c, tmp_path / "native")
    path = tmp_path / "native/job.dat"
    path.write_text(path.read_text() + "\n tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_replay(c, tmp_path / "native")
    patch = annular_patch(c, tmp_path / "patch")
    assert (
        max(patch["force_relative"], patch["displacement_relative"], patch["energy_relative"])
        < 1e-5
    )


def test_convergence_failure_preserved():
    from pinneapple_presets.cases.nc50_civil import convergence_metrics

    a = {
        "element_count": 12,
        "fixture_reaction_n": 10.0,
        "bulk_energy_native_j": 1.0,
        "vm_p95_pa": 1.0,
        "thread_contact_axial_n": 2.0,
        "shoulder_contact_axial_n": 8.0,
        "vm_max_pa": 2.0,
    }
    b = {**a, "element_count": 24, "thread_contact_axial_n": 3.0}
    assert not convergence_metrics([a, b])["pass"]


def test_json_cli_reasons_do_not_corrupt_json(monkeypatch, capsys):
    import json

    from pinneapple_presets import __main__ as cli

    class R:
        decision = {"verdict": "REVIEW", "reasons": ["test reason"]}

        def to_dict(self):
            return {"decision": self.decision}

        def summary(self):
            return "human summary"

    class P:
        def run(self, **kwargs):
            return R()

    monkeypatch.setattr(cli, "load", lambda _: P())
    assert cli.main(["run", "nc50_civil_static_research", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["decision"]["reasons"] == ["test reason"]
    assert cli.main(["run", "nc50_civil_static_research"]) == 0
    assert "  - test reason" in capsys.readouterr().out
