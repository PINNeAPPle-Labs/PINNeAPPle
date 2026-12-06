import pytest
from pinneapple_physics.entities import PhysicsEntity, PhysicsRegistry, EntityRef

def test_versioned_identity():
    e = PhysicsEntity("heat", "1", "equation", "Heat", '{"b":2,"a":1}')
    same = PhysicsEntity("heat", "1", "equation", "Heat", '{"a":1,"b":2}')
    assert e.ref() == same.ref()
    new = e.revise(version="2", definition={"a": 3})
    assert new.ref() != e.ref()
    assert e.describe()["definition"]["a"] == 1

def test_registry():
    r = PhysicsRegistry()
    e = r.register(PhysicsEntity("heat", "1", "equation", "Heat"))
    r.register(PhysicsEntity("model", "1", "model", "Model", dependencies=(e.ref(),)))
    assert r.search("heat", kind="equation") == (e,)
    with pytest.raises(ValueError):
        r.register(PhysicsEntity("heat", "1", "equation", "Different"))
    with pytest.raises(ValueError):
        r.register(PhysicsEntity("bad", "1", "model", "Bad", dependencies=(EntityRef("heat","1","bad"),)))
    with pytest.raises(NotImplementedError):
        r.execute(e.ref(), "solve")
    r.bind(e.ref(), "solve", lambda x: x + 1)
    assert r.capabilities(e.ref()) == ("solve",)
    assert r.execute(e.ref(), "solve", x=2) == 3
    new = e.revise(version="2", definition={})
    r.register(new)
    assert not r.capabilities(new.ref())
