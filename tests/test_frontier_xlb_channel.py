import numpy as np
import pytest
from pinneapple_simulation.external_solvers.xlb_channel import native_channel


def test_xlb_bad_input_before_runtime():
    with pytest.raises(ValueError, match="integer"):
        native_channel(nx=True)


def test_xlb_native_poiseuille_refinement():
    pytest.importorskip("xlb")
    a, b = native_channel(ny=16), native_channel(ny=32)
    for result in (a, b):
        d = result.diagnostics
        print(d)
        assert d["raw_relative_l2"] < 0.005
        assert d["centered_relative_l2"] < 0.01
        assert d["density_mass_drift"] < 1e-8
        assert d["transverse_velocity_max"] < 1e-8
        assert d["mach_max"] < 0.10
        assert d["streamwise_nonuniformity"] < 1e-8
    assert b.diagnostics["raw_relative_l2"] < 0.3 * a.diagnostics["raw_relative_l2"]
    assert (
        b.diagnostics["centered_relative_l2"]
        < 0.3 * a.diagnostics["centered_relative_l2"]
    )
    assert np.isfinite(b.fields["density"]).all()
    sample = b.to_physical_sample()
    assert sample.state["density"].dims == ("x_lattice", "y_lattice")
    assert sample.provenance["backend"] == "XLB JAX D2Q9"
