"""Actual ordinary civil water pipe benchmark and archive tests."""

import shutil

import numpy as np
import pytest

from examples.industrial_lpm.civil_circular_pipe_openfoam import (
    audit_native,
    native_check,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_circular_pipe_openfoam import (
    PipeConfig,
    blockmesh,
    diagnostics,
    load_native,
)


def test_pipe_analytic_properties_and_config():
    c = PipeConfig()
    assert c.Umean == pytest.approx(c.reynolds * c.nu_m2_s / (2 * c.radius_m))
    assert c.exact_gradient == pytest.approx(
        8 * c.density_kg_m3 * c.nu_m2_s * c.Umean / c.radius_m**2
    )
    assert blockmesh(c).count("hex ") == 5
    assert blockmesh(c).count("arc ") == 8
    with pytest.raises(ValueError):
        blockmesh(PipeConfig(reynolds=2000))


@pytest.mark.skipif(shutil.which("icoFoam") is None, reason="Actual native OpenFOAM unavailable")
def test_actual_pipe_and_archive(tmp_path):
    c = PipeConfig()
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert q.shape == (3072, 3) and y.shape == (3072, 4)
    assert (folder / "geometry.scad").is_file() and (folder / "surface.obj").is_file()
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["local_mass_relative"] < 1e-8 and d["wall_flux_relative"] < 1e-8
    assert d["velocity_exact_relative_l2"] < 0.05
    assert d["pressure_gradient_relative"] < 0.1
    assert d["outlet_analytic_Q_relative"] < 0.02
    assert d["outlet_pressure_relative"] == 0
    learned = predicted_ledger(c, folder / "native_fields.npz", q, y)
    # Native pressure-corrected face flux passes; the cell-volume estimate
    # is independently reported (not identical near the entrance).
    assert learned["section_flow_relative"] > 0.05
    assert learned["bulk_section_flow_relative"] < 0.05
    bad = y.copy()
    bad[:, 0] += 0.01
    assert predicted_ledger(c, folder / "native_fields.npz", q, bad)["section_flow_relative"] > 0.5
    r = load_native(c, folder / "foam")
    r["phi_m3_s"][-1, 0] += d["flow_m3_s"]
    with pytest.raises(ValueError, match="local_mass_relative"):
        native_check(diagnostics(c, r))
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["target"][0, 0] += 0.1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="archive mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
