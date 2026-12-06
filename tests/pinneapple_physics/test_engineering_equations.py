import pytest
from pinneapple_physics.composable import library,catalog_variants

def test_engineering_dimensions():
    r=library(catalog=False)
    equations=r.search("engineering.",kind="equation")
    assert len(equations)==13
    for e in equations:
        assert len(r.execute(e.ref(),"dimensions"))==6,e.id

def test_crosswalk():
    r=library(catalog=False)
    e,=catalog_variants(r,"E48")
    assert e.id=="engineering.pipe_pressure_drop"
    assert r.execute(e.ref(),"residual",dp=400,f=.02,L=10,rho=1000,u=2,D=1)==0
    assert not catalog_variants(r,"E73")
