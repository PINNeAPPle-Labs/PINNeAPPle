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
