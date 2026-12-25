"""Original support contract and actual low-load civil native smoke."""

import os
import shutil

import pytest
from pinneapple_lab.experiments.structures import build

from benchmarks.industrial.civil_simply_supported.run import PRESSURE, TIERS, native


def test_original_support_contract():
    mesh, fem, _, model = build("simply_supported", elements=TIERS[0])
    assert sum(1 for d in fem._fixed if d % 3 == 2) == 2 * (TIERS[0][1] + 1)
    assert PRESSURE < model["pressure_Pa"]
    assert len(mesh.elements) == 80


@pytest.mark.skipif(
    not (os.getenv("PINNEAPPLE_CCX") or shutil.which("ccx")),
    reason="actual CCX required",
)
def test_actual_low_load(tmp_path):
    r = native(tmp_path / "native", 0)
    assert r["force_error"] < 1e-5
    assert r["moment_error"] < 1e-5
    assert r["reaction_partition_error"] < 1e-5
    assert r["fixed_error"] == 0
    assert r["deflection_error"] < 0.03
    assert r["ccx_builtin_max_relative"] < 1e-3
    assert r["builtin_energy_error"] < 1e-8
