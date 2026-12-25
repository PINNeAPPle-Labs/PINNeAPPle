"""Original lab contract and actual native reference smoke."""

import shutil

import numpy as np
import pytest
from pinneapple_lab.experiments.pipes import PipeFlow, _flow

from benchmarks.industrial.legacy_laminar_pipe.run import TIERS, phi_internal, run_tier


def test_original_contract():
    f = _flow("laminar_pipe", dict(PipeFlow.params))
    assert (f.n_core, f.n_radial, f.axial_cell_D) == TIERS[-1]
    assert f.Re == 500
    assert f.inlet == "developed"
    assert f.route.length / f.route.D == pytest.approx(20)


def test_phi_parsing():
    np.testing.assert_array_equal(
        phi_internal("internalField uniform 0;", 3), np.zeros(3)
    )
    np.testing.assert_array_equal(
        phi_internal("internalField nonuniform List<scalar> 2 ( 1 2 );", 2), [1, 2]
    )
    with pytest.raises(ValueError):
        phi_internal("missing", 3)


@pytest.mark.skipif(not shutil.which("simpleFoam"), reason="requires actual OpenFOAM")
def test_actual_coarse_native(tmp_path):
    r = run_tier(tmp_path / "native", 0)
    assert r["mesh_ok"] and r["converged"]
    assert r["global_flux_error"] < 1e-8
    assert r["local_flux_error"] < 1e-7
    assert r["wall_speed"] == 0
    assert r["velocity_relative_l2"] < 0.05
    assert 1.9 < r["centreline_speed_over_U"] < 2.1
