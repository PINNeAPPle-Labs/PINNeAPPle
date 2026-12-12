from pinneapple_flow.industrial_catalog import catalog,recommend

def test_catalog():
    entries=catalog()
    assert any(e["id"]=="surrogate_modeling" for e in entries)
    assert all(e["validation"]=="UNCHECKED" for e in entries)
    assert any(e["id"]=="inverse_modeling" for e in recommend("problema inverso"))
    assert any(e["id"]=="inverse_modeling" for e in recommend("inverse problem"))
