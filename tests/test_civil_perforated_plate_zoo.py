"""Focused passive catalog and civil surrogate checks (no simulation required)."""
import numpy as np
import pytest
from pinneapple_hub.zoo.civil_perforated_plate import load, info, dataset_info, load_case

def test_catalog_and_disjoint_designs():
    card=info()
    assert card["tier"]=="experimental"
    assert card["numerical_trust_report"]["decisao"]=="APPROVED"
    assert card["trust_report"]["decisao"]=="REVIEW"
    sp=dataset_info()["splits"]
    ids=[i for group in sp.values() for i in group]
    assert len(ids)==len(set(ids))==80
    assert sorted(ids)==list(range(80))
    meshes=[load_case(i) for i in ids]
    assert sum(len(m["tets"]) for m in meshes)==168865
    assert len(np.unique(np.stack([m["parameters"][:9] for m in meshes]),axis=0))==80

def test_prediction_on_locked_geometry():
    model=load()
    for i in dataset_info()["splits"]["test"]:
        c=load_case(i)
        y=model.predict(c["parameters"],c["center"])
        assert np.all(np.isfinite(y))
        assert np.linalg.norm(y-c["vm"])/np.linalg.norm(c["vm"])<.06

def test_refuse_void_nonfinite_and_ood():
    model=load()
    c=load_case(16)
    p=c["parameters"]
    hole=np.array([[p[5]*p[0],p[7]*p[1],p[2]/2]])
    with pytest.raises(ValueError,match="hole void"):
        model.predict(p,hole)
    with pytest.raises(ValueError,match="plate bounds"):
        model.predict(p,np.array([[-1.,0.,0.]]))
    pp=p.copy();pp[0]=.4
    with pytest.raises(ValueError,match="Outside trained box"):
        model.predict(pp,c["center"][:1])
    with pytest.raises(ValueError,match="finite"):
        model.predict(p,np.array([[np.nan,0.,0.]]))
    with pytest.raises(ValueError,match="integer"):
        load_case(True)
