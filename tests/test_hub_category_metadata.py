"""Passive category coverage for existing Hub tools; no dispatch or capability checks."""

from __future__ import annotations

import pytest

from pinneapple_hub.library.categories import category_of, key


@pytest.mark.parametrize(
    ("canonical", "expected"),
    [
        ("node:analysis.pipe.friction_factor", "classical"),
        ("node:analysis.pipe.darcy_pressure_drop", "classical"),
        ("node:analysis.acoustics.helmholtz_frequency", "classical"),
        ("node:analysis.thermal.fin_array_base_temperature", "classical"),
        ("node:lpm.design_space", "surrogates"),
        ("fn:pp.lpm.families", "surrogates"),
        ("fn:pp.generate_part", "design"),
        ("lib:pinneapple_analysis.inverse_problems.structural_dynamics:damage_candidates", "inverse"),
        ("lib:pinneapple_veriphysics.evidence_graph:verifier_for", "verification"),
        ("lib:pinneapple_veriphysics.evidence_graph:registered_kinds", "verification"),
        # Retain existing, semantically distinct analysis and Futures assignments.
        ("node:analysis.physics_learning", "checks"),
        ("node:futures.atlas", "verification"),
        ("node:futures.run", "verification"),
        ("node:futures.ask", "verification"),
        ("fn:pp.futures.ask", "verification"),
    ],
)
def test_existing_canonical_tool_categories(canonical, expected):
    prefix, name = canonical.split(":", 1)
    subkind = {"node": "flow node", "fn": "function", "lib": "library call"}[prefix]
    item = {"id": f"tool:{name}", "kind": "tool", "subkind": subkind, "name": name}
    if prefix == "lib":
        item["extra"] = {"calls": name}

    assert key(item) == canonical
    assert category_of(item) == expected
