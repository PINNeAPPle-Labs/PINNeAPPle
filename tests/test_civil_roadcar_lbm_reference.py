"""Independent equilibrium and actual fixed civil geometry checks."""

import numpy as np
import pytest
import torch
from pinneapple_simulation.pipelines.cinematic_flow.solve import q_criterion

from benchmarks.industrial.civil_roadcar_lbm.run import native, periodic_control


def test_periodic_uniform_and_Q():
    torch.set_num_threads(1)
    r = periodic_control()
    assert r["mass_relative"] < 1e-5
    assert r["velocity_max_absolute"] < 1e-6
    x, y, z = np.indices((8, 8, 8), dtype=float)
    u = np.stack([-y, x, np.zeros_like(z)])
    assert np.allclose(q_criterion(u, 1), 1.0)


def test_actual_civil_car(tmp_path):
    pytest.importorskip("trimesh")
    r = native(tmp_path / "native", 16)
    assert r["body_cells"] > 0
    assert r["lattice_Re"] == 100
    assert r["solid_speed_max"] == 0
    assert r["nonboundary_mass_residual"] < 1e-4
    assert r["convective_age"] == 1
