"""Civil indicative RH geometry, independent columns and off-axis mapping checks."""
import numpy as np

from pinneapple_twin3d.wear.rh_lining_reference import case, study, surface


def test_actual_off_axis_surface():
    s=surface()
    assert set(s["zone"])==set(range(5))
    assert np.all(s["area"]>0)
    assert len(s["vertices"])==4*len(s["area"])
    assert len(s["faces"])==2*len(s["area"])
    left=s["centers"][s["zone"]==3]
    right=s["centers"][s["zone"]==4]
    assert left[:,0].mean()<0<right[:,0].mean()
    assert abs(left[:,0].mean()+right[:,0].mean())<1e-12
    assert np.all(np.isfinite(s["local_angle"]))


def test_independent_geometry_and_thermal_refinement():
    s=study()
    assert s["geometry"][-1]["total_relative_area_error"]<s["geometry"][0]["total_relative_area_error"]
    assert s["steady_outer_error"]<1e-5
    assert s["equilibrium_error"]<1e-9
    for key in ("spatial","temporal"):
        vals=[x["stored"] for x in s[key]]
        assert abs(vals[-1]-vals[-2])<abs(vals[1]-vals[0])


def test_generic_surface_map_and_energy():
    x=case([1,1,1,500,.02,.5])
    assert np.all(x["exposure"]>300)
    assert np.all(x["remaining"]>0)
    assert np.all(x["wear"]>=0)
    assert x["residual"].max()<1e-9
    assert x["max_step_residual"]<1e-9
    assert x["temperature"].shape==(len(x["area"]),12)
