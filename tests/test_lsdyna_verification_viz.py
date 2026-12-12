import numpy as np
import pytest

from pinneapple_simulation.external_solvers.lsdyna_viz import export_crash_vtk
from pinneapple_veriphysics.lsdyna import verify_crash


def test_missing_checks_never_admit():
    result = verify_crash({"energy_total": [10, 9], "energy_reference": [10, 10]},
                          {"energy_balance": .2})
    assert result["report"]["coverage"] == .2
    assert not result["all_checks_pass"]
    assert result["validation"] == "UNVERIFIED"


def test_energy_failure():
    result = verify_crash({"energy_total": [10, 5], "energy_reference": [10, 10]},
                          {"energy_balance": .1})
    assert result["report"]["status"] == "fail"


def test_transient_export(tmp_path):
    meshio = pytest.importorskip("meshio")
    x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    u = np.zeros((2, 3, 3))
    u[1, :, 2] = 1
    path = export_crash_vtk([0, 1], x, u, [("triangle", [[0, 1, 2]])],
                            tmp_path / "vtk")
    assert path.is_file()
    mesh = meshio.read(path.parent / "state_000001.vtu")
    np.testing.assert_allclose(mesh.points, x + u[1])
