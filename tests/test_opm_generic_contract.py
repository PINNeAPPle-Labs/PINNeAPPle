"""Native OPM Flow adapter: fail-closed execution and optional real reservoir runs."""
from __future__ import annotations

import hashlib
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.generic_contract import (
    FieldRequest,
    GeometrySpec,
    RegionCondition,
    Resources,
    SimulationError,
    SimulationSpec,
    SolverUnavailable,
    Status,
    UnsupportedSimulation,
    get_adapter,
    simulate,
    support_matrix,
)
from pinneapple_simulation.oilfield import OpmWaterflood, waterflood_deck
from pinneapple_simulation.oilfield.opm import read_waterflood_restart


def _deck(workspace, config=None):
    p = workspace / "CASE.DATA"
    p.write_text(waterflood_deck(config or OpmWaterflood()), encoding="ascii")
    return p


def _spec(tmp_path, **kwargs):
    return SimulationSpec("opm_flow", tmp_path, case="CASE", **kwargs)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _eclipse_header(key="SEQNUM"):
    size = struct.pack(">i", 16)
    return size + key.ljust(8).encode("ascii") + struct.pack(">i", 1) + b"INTE" + size


def test_registered_native_only():
    adapter = get_adapter("opm_flow")
    caps = adapter.capabilities()
    assert caps.native_case and caps.multiphase and caps.parallel == "threads" and caps.transient
    assert caps.physics == frozenset({"native"}) and not caps.field_conversion
    assert "| opm_flow | native | 3 | threads | subprocess | False |" in support_matrix()


@pytest.mark.parametrize("case", ["../CASE", "/tmp/CASE", "x/CASE", "-command", ""])
def test_reject_unsafe_case_name(tmp_path, case):
    with pytest.raises(ValueError, match="Unsafe"):
        simulate(SimulationSpec("opm_flow", tmp_path, case=case))


def test_missing_deck_and_native_binary(tmp_path, monkeypatch):
    with pytest.raises(SimulationError, match="input deck"):
        simulate(_spec(tmp_path))
    _deck(tmp_path)
    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(SolverUnavailable, match="flow.*not found"):
        simulate(_spec(tmp_path))


def test_reject_symlink_to_external_deck(tmp_path):
    outside = tmp_path.parent / (tmp_path.name + ".DATA")
    outside.write_text(waterflood_deck(OpmWaterflood()), encoding="ascii")
    (tmp_path / "CASE.DATA").symlink_to(outside)
    with pytest.raises(SimulationError, match="unsafe"):
        simulate(_spec(tmp_path))


@pytest.mark.parametrize("directive", [
    "INCLUDE\n '/tmp/untrusted.DATA' /", "include '../outside.inc' /",
    "PATHS\n 'OUTSIDE' '/tmp' /", "RESTART\n '../restart' 1 /",
    "GDFILE\n '/tmp/GRID.EGRID' /",
])
def test_external_file_directives_refused_before_launch(tmp_path, monkeypatch, directive):
    deck = _deck(tmp_path)
    deck.write_text(deck.read_text() + "\n" + directive)
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("unsafe deck launched"))
    with pytest.raises(UnsupportedSimulation, match="self-contained"):
        simulate(_spec(tmp_path))


@pytest.mark.parametrize("changes,exception,match", [
    ({"physics": "porous-flow"}, UnsupportedSimulation, "physics"),
    ({"geometry": GeometrySpec("cad", "mesh.step")}, UnsupportedSimulation, "native DATA"),
    ({"resources": Resources(n_procs=2)}, UnsupportedSimulation, "one process"),
    ({"options": {"command": "anything"}}, UnsupportedSimulation, "free-form options"),
    ({"resources": Resources(timeout_s=float("nan"))}, ValueError, "timeout"),
    ({"resources": Resources(memory_gb=1)}, UnsupportedSimulation, "memory limit"),
])
def test_unsupported_requests_refused(tmp_path, monkeypatch, changes, exception, match):
    _deck(tmp_path)
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("unsupported deck launched"))
    with pytest.raises(exception, match=match):
        simulate(_spec(tmp_path, **changes))


def _fake_backend(monkeypatch, *, output="valid", complete=True, returncode=0):
    calls = []
    monkeypatch.setattr("shutil.which", lambda x: "/usr/bin/flow" if x == "flow" else None)
    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        if argv[-1] == "--version":
            return subprocess.CompletedProcess(argv, 0, stdout="flow 2024.10\n", stderr="")
        kwargs["stdout"].write("End of simulation\n" if complete else "simulation stopped\n")
        run_dir = Path(kwargs["cwd"])
        if output == "valid":
            (run_dir / "PINNEAPPLE.UNRST").write_bytes(_eclipse_header())
        elif output == "summary_without_metadata":
            (run_dir / "PINNEAPPLE.UNSMRY").write_bytes(_eclipse_header("SEQHDR"))
        elif output == "invalid":
            (run_dir / "PINNEAPPLE.UNRST").write_text("not a binary file")
        elif output == "empty":
            (run_dir / "PINNEAPPLE.UNRST").touch()
        return subprocess.CompletedProcess(argv, returncode)
    monkeypatch.setattr("subprocess.run", fake_run)
    return calls


@pytest.mark.parametrize("output,complete,returncode,match", [
    ("none", True, 0, "no nonempty binary"),
    ("invalid", True, 0, "Invalid.*binary header"),
    ("summary_without_metadata", True, 0, "requires its SMSPEC"),
    ("empty", True, 0, "empty native"),
    ("valid", False, 0, "did not report completion"),
    ("valid", True, 7, "exit 7"),
])
def test_failure_never_accepts_stale_results(tmp_path, monkeypatch, output, complete, returncode, match):
    _deck(tmp_path)
    stale = tmp_path / "PINNEAPPLE.UNRST"
    stale.write_bytes(_eclipse_header())
    _fake_backend(monkeypatch, output=output, complete=complete, returncode=returncode)
    with pytest.raises(SimulationError, match=match):
        simulate(_spec(tmp_path))
    assert stale.read_bytes() == _eclipse_header()
    assert len(list(tmp_path.glob("pinneapple-opm-*"))) == 1


def test_fresh_execution_provenance_threads_and_partial_fields(tmp_path, monkeypatch):
    source = _deck(tmp_path)
    calls = _fake_backend(monkeypatch)
    request = _spec(tmp_path, resources=Resources(threads=3, timeout_s=21),
                    requested_fields=(FieldRequest("pressure", units="Pa"), FieldRequest("unrst")),
                    boundary_conditions=(RegionCondition("injector", "rate", 0.1, "well", "m3/s"),))
    result = simulate(request)
    assert result.status is Status.PARTIAL
    assert result.provenance["request"]["requested_fields"][0]["units"] == "Pa"
    assert result.provenance["request"]["boundary_conditions"][0]["region"] == "injector"
    assert any("unrst" in claim and "extracted fields" in claim for claim in result.provenance["claims"])
    assert result.provenance["input_deck_sha256"] == _sha(source)
    assert result.provenance["checksums"]["deck"] == _sha(source)
    assert result.provenance["checksums"]["unrst"] == _sha(result.artifact("unrst"))
    assert "--threads-per-process=3" in calls[-1][0]
    assert calls[-1][1]["timeout"] == 21
    assert calls[-1][1]["env"]["OMP_NUM_THREADS"] == "3"
    again = simulate(_spec(tmp_path))
    assert again.completed and result.artifact("unrst") != again.artifact("unrst")
    assert source.read_bytes() == result.artifact("deck").read_bytes()


@pytest.mark.skipif(not os.environ.get("OPM_FLOW_TEST_EXECUTABLE"),
                    reason="set OPM_FLOW_TEST_EXECUTABLE to exercise native OPM Flow")
@pytest.mark.parametrize("config,threads", [
    (OpmWaterflood(), 1),
    (OpmWaterflood(nx=4, ny=3, nz=2, permeability_md=75., injection_m3_day=20.,
                   report_days=(0.5, 2., 4.)), 2),
])
def test_real_native_opm_runs_complete(tmp_path, monkeypatch, config, threads):
    binary = Path(os.environ["OPM_FLOW_TEST_EXECUTABLE"])
    assert binary.name == "flow", "the native adapter uses the fixed flow binary on PATH"
    monkeypatch.setenv("PATH", f"{binary.parent}{os.pathsep}{os.environ['PATH']}")
    source = _deck(tmp_path, config)
    result = simulate(_spec(tmp_path, resources=Resources(threads=threads, timeout_s=60)))
    assert result.completed and "flow " in result.provenance["version"].lower()
    assert {"deck", "log", "egrid", "unrst", "smspec", "unsmry"} <= set(result.artifacts)
    assert result.provenance["input_deck_sha256"] == _sha(source)
    # Only the typed parser knows this exact generated deck's geometry/units.
    # The generic route deliberately does not assume this for arbitrary native decks.
    fields = read_waterflood_restart(result.artifact("unrst"), config)
    assert fields.pressure_pa.shape[1:] == config.shape
    assert fields.time_s[-1] == pytest.approx(config.report_days[-1] * 86400.)
    assert np.isfinite(fields.pressure_pa).all()
    assert np.all((fields.water_saturation >= 0.) & (fields.water_saturation <= 1.))
