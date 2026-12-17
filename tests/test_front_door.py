"""The front door: what ``pp`` advertises, and where everything else went.

``pp.__all__`` used to be an inventory -- 298 names, every one of them presented as equally
important, which is the same as presenting none of them as important. It is now the short list a
tutorial types, and the rest of the platform is reachable through ``pp.advanced`` (same objects,
second way in; nothing was removed from ``pp``).

The list below is frozen on purpose. Adding a name to the doorway should be a decision that edits
this tuple, not something that happens by re-exporting a symbol in passing.
"""
from __future__ import annotations

import pytest

import pinneapple as pp

FRONT_DOOR = (
    "__version__",
    "info",
    # the first screen of the README: what this machine needs, what to run, a project of your own
    "doctor",
    "recommend",
    "new",
    "card",
    "trust_card",
    "quickstart",
    # a problem and its door
    "get_preset",
    "list_presets",
    "register_preset",
    "PhysicalProblem",
    "solve",
    "compare",
    "Solution",
    "Comparison",
    "Experiment",
    "list_methods",
    "register_method",
    "MethodNotAvailable",
    # models
    "build_model",
    "list_models",
    "load_checkpoint",
    # the ten namespaces, plus the ones the guides actually open with
    "problem",
    "geometry",
    "mesh",
    "dataset",
    "surrogate",
    "lpm",
    "veriphysics",
    "uq",
    "twin",
    "deploy",
    "zoo",
    "presets",
    "data",
    "models",
    "solvers",
    "design",
    "viz",
    "decision",
    "validate",
    # the PDE a user reads and the boundaries it carries
    "SymbolicPDE",
    "HardBC",
    "PeriodicBC",
    # everything else, one attribute away
    "advanced",
)


def test_the_front_door_is_the_frozen_list():
    assert tuple(pp.__all__) == FRONT_DOOR


def test_every_name_in_the_front_door_resolves():
    broken = []
    for name in FRONT_DOOR:
        try:
            getattr(pp, name)
        except Exception as exc:  # noqa: BLE001 - report every failure, not only the first
            broken.append(f"{name}: {type(exc).__name__}: {exc}")
    assert not broken, "the front door names things that do not resolve:\n" + "\n".join(broken)


def test_the_front_door_stays_a_door():
    """A budget, not a tautology: the point of the short list is that it is short."""
    assert len(pp.__all__) <= 50, f"{len(pp.__all__)} names is an inventory again, not a front door"


def test_star_import_yields_exactly_the_front_door():
    namespace: dict = {}
    exec("from pinneapple import *", namespace)  # noqa: S102 - the syntax being tested
    exported = set(namespace) - {"__builtins__"}
    assert exported == set(FRONT_DOOR)


def test_advanced_forwards_the_parents_own_tables():
    assert pp.advanced.namespaces() == sorted(pp._SUBMODULES)
    assert pp.advanced.attributes() == sorted(set(pp._LAZY_ATTRS) | pp._EAGER_ATTRS)


def test_advanced_keeps_every_alias_reachable():
    """Nothing moved out of ``pp``: the forty-ninth submodule is still where it was, and here too."""
    for name in sorted(pp._SUBMODULES):
        assert getattr(pp.advanced, name) is getattr(pp, name), name


def test_advanced_refuses_an_unknown_name_and_says_where_to_look():
    with pytest.raises(AttributeError) as caught:
        _ = pp.advanced.definitely_not_a_namespace
    message = str(caught.value)
    assert "definitely_not_a_namespace" in message
    assert "pinneapple.__all__" in message


def test_dir_of_advanced_lists_what_it_forwards():
    listed = set(dir(pp.advanced))
    assert set(pp._SUBMODULES) <= listed
    assert set(pp._LAZY_ATTRS) <= listed


def test_interactive_discovery_stays_small_after_opening_advanced_modules():
    visible = set(pp.__all__) - {"__version__"}
    assert {name for name in dir(pp) if not name.startswith("_")} == visible
    # Opening a lazy module caches it in pp.__dict__. It must not grow the front door.
    assert pp.advanced.train is pp.train
    assert pp.advanced.Trainer is pp.Trainer
    assert {name for name in dir(pp) if not name.startswith("_")} == visible


def test_eager_legacy_exports_remain_reachable():
    from pinneapple import Trainer, build_digital_twin
    assert Trainer is pp.advanced.Trainer is pp.Trainer
    assert build_digital_twin is pp.advanced.build_digital_twin is pp.build_digital_twin
    for name in pp._EAGER_ATTRS:
        assert getattr(pp.advanced, name) is getattr(pp, name), name
    assert pp._EAGER_ATTRS <= set(dir(pp.advanced))
    assert {"namespaces", "attributes"} <= set(dir(pp.advanced))
