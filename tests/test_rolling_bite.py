"""Rolling bite geometry, native deck and optional actual CalculiX solve."""
import os

import numpy as np
import pytest

from examples.industrial_lpm import rolling_bite as roll

G={"half_length_m":.03,"half_width_m":.015,"half_thickness_m":.005,"roll_radius_m":.20}
O={"initial_temperature_k":1000.,"roll_temperature_k":350.,"cooling_duration_s":.2,
   "heat_transfer_w_m2k":5000.,"reduction_fraction":.1}


def test_curved_tool_mesh_and_contact_faces():
    strip,si,tool,ti,gap=roll.geometry(G)
    p=tool.nodes[ti[:,:,0]-1]
    assert np.allclose(p[...,2],G["half_thickness_m"]+gap+G["roll_radius_m"]-
                       np.sqrt(G["roll_radius_m"]**2-p[...,0]**2))
    assert np.all(strip.volumes>0) and np.all(tool.volumes>0)
    assert len(roll.element_faces(strip,si[:,:,-1]))==24
    assert len(roll.element_faces(tool,ti[:,:,0]))==24


def test_native_deck_uses_actual_temperature_and_curved_contact():
    strip,_,_,_,_=roll.geometry(G)
    therm=roll.thermal_deck(G,O)
    mech,d=roll.mechanical_deck(G,O,np.full(len(strip.nodes),O["initial_temperature_k"]))
    assert "*HEAT TRANSFER" in therm and "*FILM" in therm and "DC3D8" in therm
    assert "*STEP, NLGEOM" in mech and "*PLASTIC, HARDENING=ISOTROPIC" in mech
    assert "*CONTACT PAIR" in mech and "*TEMPERATURE" in mech and "1, 1000" in mech
    assert d>G["half_thickness_m"]*O["reduction_fraction"]
    with pytest.raises(ValueError):
        roll.mechanical_deck(G,O,np.array([1.,2.]))


@pytest.mark.skipif(not os.environ.get("PINNEAPPLE_CCX"),reason="Explicit native CalculiX runtime required")
def test_native_midpoint_reference(tmp_path):
    mesh,q,y=roll.simulate_native(G,O,tmp_path/"native")
    assert len(q)==len(mesh.cells)
    assert (y[:,2]>=0).all() and y[:,2].max()>0
    assert y[:,0].min()<O["initial_temperature_k"]
    heat,force=roll.audit_native_ledger(tmp_path/"native"/"native_fields.npz",G,O,q,y)
    assert heat<=.025 and force<=.03
