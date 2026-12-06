from pinneapple_physics.library import inventory, search, load_problem

def test_inventory_contains_native_registries():
    rows = inventory()
    ids = {r.id for r in rows}
    assert len(ids) == len(rows)
    assert {"E1", "pde:burgers_1d", "industrial:water_hammer_valve_closure"} <= ids
    assert search("heat", "equation")

def test_load_pde():
    problem = load_problem("pde:burgers_1d")
    assert problem.fields

def test_load_industrial():
    assert load_problem("industrial:water_hammer_valve_closure").name == "water_hammer_valve_closure"
