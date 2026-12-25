"""Discovery-only regression for the retired TC50 rotating preset."""
import ast
import json
from pathlib import Path

import pytest

from pinneapple_catalog.methods import get_method, list_methods, method_status
from pinneapple_physics.pde_environment.presets import solid_mechanics
from pinneapple_physics.pde_environment.presets.registry import get_preset, list_presets

ROOT = Path(__file__).resolve().parents[1]
RETIRED = "threaded_coupling_tc50_rotating"


def test_registry_absence_and_other_keys_stay_visible():
    names = list_presets()
    assert RETIRED not in names
    assert {"threaded_coupling_tc50_box", "threaded_coupling_tc50_pin"} <= set(names)
    assert not hasattr(solid_mechanics, RETIRED + "_default")
    with pytest.raises(KeyError, match="Unknown problem preset"):
        get_preset(RETIRED)


def test_method_id_retired_without_reindexing_others():
    assert "P2.12" not in {m.id for m in list_methods()}
    assert "von_mises_2d" in get_method("P2.13").name
    assert "P2.12" not in method_status()


def test_active_discovery_sources_and_dedicated_runners():
    for file in (
        "src/pinneapple_app/backend/core/problem_registry.py",
        "src/pinneapple_core/onboarding/catalog.py",
        "src/pinneapple_problemdesign/knowledge/physics_knowledge.py",
    ):
        tree = ast.parse((ROOT / file).read_text())
        assert not any(
            isinstance(x, ast.Constant) and isinstance(x.value, str) and RETIRED in x.value
            for x in ast.walk(tree)
        )
    calls = json.loads((ROOT / "src/pinneapple_flow/autocalls.json").read_text())["calls"]
    assert all(RETIRED not in call["target"] for call in calls)
    for fn in ("drill_pipe_rotating_pipeline.py", "run_simulations_rotating.py"):
        assert not (ROOT / "examples/use_cases/solid_mechanics" / fn).exists()
