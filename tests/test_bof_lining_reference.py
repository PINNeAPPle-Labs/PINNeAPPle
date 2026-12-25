"""Civil indicative geometry and independent local heat ledger controls."""
import numpy as np

from pinneapple_twin3d.wear.bof_lining_reference import columns, study, surface


def test_actual_vessel_surface():
    s=surface()
    assert set(s["zone"])==set(range(6))
    assert np.all(s["area"]>0)
    assert len(s["faces"])==2*len(s["area"])
    assert len(s["vertices"])==4*len(s["area"])
    assert abs(s["area"].sum()-s["exact_area"])/s["exact_area"]<.02


def test_independent_local_column_energy_and_equilibrium():
    x=columns(np.array([.6,.8]),np.array([550.,650.]),steps=24)
    assert x["residual"].max()<1e-9
    assert x["max_step_residual"]<1e-9
    assert np.all(x["temperature"]>=300-1e-10)
    assert np.all(x["temperature"]<=650)
    equilibrium=columns(np.array([.6]),np.array([300.]),steps=8)
    np.testing.assert_allclose(equilibrium["temperature"],300,atol=1e-9)


def test_geometry_and_discrete_refinement():
    result=study()
    assert result["geometry"][-1]["relative_error"]<result["geometry"][0]["relative_error"]
    for key in ("spatial","temporal"):
        vals=[x["stored"] for x in result[key]]
        assert abs(vals[-1]-vals[-2])<abs(vals[1]-vals[0])
    assert result["equilibrium_error"]<1e-9
    assert result["steady_outer_error"]<1e-5
