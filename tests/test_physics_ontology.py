import pytest
from pinneapple_data.ontology import PhysicalVariable, PhysicalOntology, PhysicalEquation


def temperature():
    return PhysicalVariable(name="T", quantity="temperature", unit="K",
                            dimensions=(0, 0, 0, 0, 1, 0, 0), role="state")


def test_roundtrip():
    ontology = PhysicalOntology(domain="heat transfer", variables=[temperature()],
                                equations=[PhysicalEquation(name="heat", expression="laplacian(T)=0",
                                                           variables=["T"])])
    assert PhysicalOntology.model_validate_json(ontology.model_dump_json()) == ontology


def test_unknown_variable():
    with pytest.raises(ValueError, match="undeclared"):
        PhysicalOntology(domain="heat", variables=[temperature()],
                         equations=[PhysicalEquation(name="heat", expression="q=0", variables=["q"])])


def test_semantic_compatibility():
    t = temperature()
    assert t.compatible(t.model_copy(update={"name": "temperature"}))
    assert not t.compatible(t.model_copy(update={"unit": "degC"}))
    assert not t.compatible(t.model_copy(update={"location": "cell"}))


def test_unit_conversion():
    t = temperature()
    c = PhysicalVariable.model_validate({**t.model_dump(), "unit": "degC"})
    assert c.convert_to(0, t) == pytest.approx(273.15)
    with pytest.raises(ValueError, match="dimensions"):
        PhysicalVariable.model_validate({**t.model_dump(), "unit": "m"})


def test_operator_dimensions():
    from pinneapple_data.ontology import operator_dimensions
    d = temperature().dimensions
    assert operator_dimensions("laplacian", d) == (0, -2, 0, 0, 1, 0, 0)
    with pytest.raises(ValueError):
        operator_dimensions("add", d, (0, 1, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError):
        operator_dimensions("unsupported", d)
