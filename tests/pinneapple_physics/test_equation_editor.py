import pytest
from pinneapple_physics import composable as p

def test_edits():
    e=p.library(catalog=False).load("mechanics.mass_spring_damper","1")
    new=p.add_term(e,version="2",term="extra",variables={"extra":"N"})
    removed=p.remove_term(new,version="3",index=1)
    assert p.compile_residual(removed)(m=2,a=1,c=1,v=2,k=3,x=1,F=7)==0
    sub=p.substitute(e,version="4",symbol="F",expression="F1+F2",variables={"F1":"N","F2":"N"})
    assert p.compile_residual(sub)(m=2,a=1,c=1,v=2,k=3,x=1,F1=3,F2=4)==0
    with pytest.raises(ValueError):
        p.substitute(e,version="5",symbol="F",expression="open('x')")
    pytest.importorskip("sympy")
    assert str(p.differentiate(e,"a"))=="m"

def test_restore(tmp_path):
    r=p.library(catalog=False)
    path=tmp_path/"library.json"
    p.save_registry(r,path)
    restored=p.restore_library(path)
    e=restored.load("mechanics.newton","1")
    assert restored.execute(e.ref(),"residual",m=2,a=3,F=6)==0

def test_public_alias():
    import pinneapple as pp
    assert callable(pp.physics.library)
