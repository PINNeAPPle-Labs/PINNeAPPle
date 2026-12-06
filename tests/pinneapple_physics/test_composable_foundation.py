import json
import pytest
from pinneapple_physics.composable import library, save_registry, load_registry

def test_laws():
    r=library(catalog=False)
    e=r.load("physics.hooke_1d","1")
    assert r.execute(e.ref(),"residual",stress=200,E=1000,strain=.2)==0
    assert r.execute(e.ref(),"dimensions")==(-1,1,-2,0,0,0)
    mass=r.load("physics.mass","1")
    assert r.execute(mass.ref(),"residual",drho_dt=2,div_mass_flux=-2,zero=0)==0

def test_operator():
    torch=pytest.importorskip("torch")
    r=library(catalog=False)
    e=r.load("math.dot","1")
    assert r.execute(e.ref(),"evaluate",a=torch.tensor([1.,2.]),b=torch.tensor([3.,4.])).item()==11

def test_manifest(tmp_path):
    r=library(catalog=False)
    path=tmp_path/"entities.json"
    save_registry(r,path)
    restored=load_registry(path)
    assert [e.ref() for e in r.search()]==[e.ref() for e in restored.search()]
    assert not restored.capabilities(restored.load("math.dot","1").ref())
    data=json.loads(path.read_text())
    data["entities"][0]["entity"]["name"]="altered"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_registry(path)
