"""Resolve the real FieldBench library against metadata-only row providers."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def row_library(monkeypatch):
    # Resolve is a catalog operation: load just its source file so this test
    # does not import model implementations or require their optional extras.
    package = "_fieldbench_outer_options_fixture"
    namespace = ModuleType(package)
    namespace.__path__ = []
    monkeypatch.setitem(sys.modules, package, namespace)
    path = Path(__file__).resolve().parents[1] / "src/pinneapple_arena/fieldbench/library.py"
    spec = importlib.util.spec_from_file_location(f"{package}.library", path)
    library = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, library)
    spec.loader.exec_module(library)
    builds = []

    def row(name, options=None, **metadata):
        def build():
            builds.append(name)
            return options or {}

        return {"name": name, "family": "fixture", "build": build, **metadata}

    def native(*, scale, model_options, **kwargs):
        options = model_options or {}
        names = ["native_a", "native_b"]
        if scale == "paper":
            names.append("paper_only")
        return [row(name, options.get(name)) for name in names]

    providers = {
        "models": ("build_model_specs", native),
        "external": ("build_external_specs", lambda **kwargs: [row("external")]),
        "ptv3": ("build_ptv3_specs", lambda **kwargs: [row("ptv3", source="pointcept")]),
    }
    for suffix, (function, provider) in providers.items():
        name = f"{package}.{suffix}"
        module = ModuleType(name)
        setattr(module, function, provider)
        monkeypatch.setitem(sys.modules, name, module)

    return library, builds


@pytest.mark.parametrize(
    ("names", "key"),
    [
        (["native_a"], "misspelled"),
        (["native_a"], "native_b"),
        (["native_a"], "paper_only"),
        (["external"], "external"),
        (["ptv3"], "ptv3"),
        (None, "misspelled"),
        (None, "external"),
        (None, "paper_only"),
    ],
)
def test_nonempty_options_require_selected_supported_native_row(row_library, names, key):
    library, builds = row_library
    with pytest.raises(ValueError, match=key):
        library.resolve(names, model_options={key: {"width": 4}})
    assert builds == []


def test_empty_external_and_unknown_options_do_not_change_resolution(row_library):
    library, builds = row_library
    specs = library.resolve(
        ["external", "native_a", "ptv3"],
        model_options={"external": {}, "ptv3": {}, "misspelled": {}, "native_b": {}},
    )
    assert [spec["name"] for spec in specs] == ["external", "native_a", "ptv3"]
    assert builds == []


def test_selected_native_options_are_preserved_and_lazy(row_library):
    library, builds = row_library
    options = {"native_b": {"width": 4}, "paper_only": {"width": 8}}
    specs = library.resolve(["paper_only", "native_b"], scale="paper", model_options=options)
    assert builds == []
    assert [spec["name"] for spec in specs] == ["paper_only", "native_b"]
    assert specs[0]["build"]() == options["paper_only"]
    assert specs[1]["build"]() == options["native_b"]


def test_none_selects_every_available_row(row_library):
    library, builds = row_library
    specs = library.resolve(None, model_options={"native_b": {"width": 4}, "external": {}})
    assert [spec["name"] for spec in specs] == ["native_a", "native_b", "external", "ptv3"]
    assert builds == []
    assert specs[1]["build"]() == {"width": 4}


def test_existing_selection_errors_remain(row_library):
    library, builds = row_library
    with pytest.raises(KeyError, match="Unknown architecture"):
        library.resolve(["unknown"])
    with pytest.raises(ValueError, match="at least one"):
        library.resolve([])
    with pytest.raises(ValueError, match="distinct"):
        library.resolve(["native_a", "native_a"])
    assert builds == []
