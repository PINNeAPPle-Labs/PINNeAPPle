"""Every number in the materials library carries a unit, a source and the range it holds over."""
from __future__ import annotations

import pytest

from pinneapple_data.materials import (
    LIBRARY,
    MaterialRecord,
    Sourced,
    UnknownMaterial,
    UnsourcedProperty,
    get,
    list_materials,
)


def test_every_property_is_sourced_and_united():
    for name in list_materials():
        record = get(name)
        assert record.keys(), name
        for prop in record.keys():
            item = record[prop]
            assert item.unit, f"{name}.{prop} has no unit"
            assert item.source, f"{name}.{prop} has no source"
            assert item.validity[1] >= item.validity[0]
            assert item.condition, f"{name}.{prop} does not say what its range is a range of"


def test_a_property_returns_its_value_with_the_reference_and_the_range():
    steel = get("AISI 304")
    young = steel["E"]
    assert young.value == pytest.approx(193e9)
    assert young.unit == "Pa"
    assert "ASM Handbook" in young.source
    assert young.holds_at(20.0) and not young.holds_at(400.0)
    assert steel["density"].value == pytest.approx(8000.0)


def test_an_unsourced_property_is_refused_not_returned():
    with pytest.raises(UnsourcedProperty, match="no sourced 'fatigue_limit'"):
        get("AISI 304")["fatigue_limit"]
    with pytest.raises(UnsourcedProperty, match="without a unit"):
        Sourced(1.0, "", "somewhere", (0.0, 1.0))
    with pytest.raises(UnsourcedProperty, match="without a source"):
        Sourced(1.0, "Pa", "", (0.0, 1.0))


def test_a_record_that_carries_a_bare_float_refuses_it_too():
    """The refusal is about the content, not only about the key: a value put in without a source is caught."""
    broken = MaterialRecord(name="broken", properties={"E": 200e9})       # type: ignore[dict-item]
    with pytest.raises(UnsourcedProperty, match="present but carries no source"):
        broken["E"]


def test_an_unknown_material_lists_what_there_is():
    with pytest.raises(UnknownMaterial, match="the library has"):
        get("unobtainium")
    assert get("304") is get("AISI 304")          # the aliases are the same record
    assert get("al 6061-t6") is get("Al 6061-T6")


def test_the_condition_separates_properties_that_hold_at_that_temperature():
    water = get("water")
    assert set(water.at(20.0)) == {"density", "mu", "k", "cp"}
    assert water.at(200.0) == {}                   # nothing in this library claims 200 degC
    assert water["mu"].unit == "Pa s" and water["mu"].value == pytest.approx(1.002e-3)


def test_the_library_is_explicitly_nominal_and_cites_handbooks():
    for name in list_materials():
        for prop in get(name).keys():
            source = get(name)[prop].source
            assert any(k in source for k in ("ASM Handbook", "Incropera")), source


def test_the_material_record_serialises_with_its_provenance():
    payload = get("carbon steel A36")["E"].to_dict()
    assert payload["value"] == pytest.approx(200e9)
    assert payload["unit"] == "Pa" and payload["validity"] == [20.0, 20.0]
    assert set(LIBRARY) == set(list_materials())
