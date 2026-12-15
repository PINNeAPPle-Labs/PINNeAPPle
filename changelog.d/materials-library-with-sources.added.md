The library could refuse a material property without a unit — the ontology's `Material` does exactly that — but it
had nowhere to *keep* a property with everything else it needs: the unit, the handbook it was read from, and the
temperature range over which that handbook states it. The closed-form modules each carried their own small table,
which `docs/program/DUPLICATION.md` records as an open duplication.

`pinneapple_data.materials` is that place, and it is deliberately small: three metals and water. Every property is a
`Sourced` — a value in SI, a unit, a reference and a validity range — and `Sourced` refuses to exist without a unit
or without a source. `get("AISI 304")["E"]` returns `193e9 Pa`, the ASM Handbook it came from and the range it holds
over; asking for a property nobody sourced raises `UnsourcedProperty` and lists what the material does have, and a
record whose entry is a bare float is caught too — the refusal is about the content, not only about the key.

`MaterialRecord.at(condition)` returns only the properties that claim a value at that temperature, so a table read
at 20 °C cannot quietly answer for 200 °C.

The values are nominal handbook figures at the stated condition, not certified material properties. A design that
depends on the last digit needs the mill certificate; what this table gives is the number that enters a model, with
a citation a reader can follow. It is on `pp.materials` alongside the ontology's `Material`, `Parameter` and
`ConstitutiveLaw`.
