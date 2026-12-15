"""The module map in the README and the one in docs/architecture are the same map, and it covers the library.

A map that drifts is worse than no map: it is the first thing a reader uses to decide where a feature lives. These
tests pin the three rules the map claims -- nine folders, none of them holding a single module, and every real
package in exactly one place -- and pin the two copies to each other.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ALIASES = {"pinneapple_models", "pinneapple_solvers", "pinneapple_train"}


def _tree(path: Path, heading: str) -> str:
    text = path.read_text(encoding="utf-8")
    start = text.index(heading)
    opening = text.index("```", start)
    closing = text.index("```", opening + 3)
    return text[opening + 3: closing].strip("\n")


def _readme_tree() -> str:
    return _tree(REPO / "README.md", "## Module map")


def _doc_tree() -> str:
    return _tree(REPO / "docs" / "architecture" / "module_map.md", "# Module map")


def _groups(tree: str) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    current = None
    for line in tree.splitlines():
        top = re.match(r"^[├└]── (.+?)\s*$", line)
        if top:
            current = top.group(1)
            groups[current] = []
            continue
        child = re.match(r"^[│ ]*[├└]── (pinneapple_[a-z0-9_]+)", line)
        if child and current:
            groups[current].append(child.group(1))
    return groups


def _packages() -> set[str]:
    """Every ``pinneapple*`` directory under src/ -- the thing a reader sees in the repository listing.

    Two of them are not importable modules on their own: ``pinneapple_app`` holds the app's Dockerfiles and
    backend, and ``pinneapple_integrations`` holds one package per integrated tool. They are still rows of the map,
    because a map that omits them is a map of something other than the repository.
    """
    return {
        path.name
        for path in (REPO / "src").iterdir()
        if path.is_dir() and path.name.startswith("pinneapple")
    }


def test_the_two_copies_of_the_map_are_the_same():
    assert _readme_tree() == _doc_tree(), (
        "README.md and docs/architecture/module_map.md show different trees; edit both, or edit the one and copy it"
    )


def test_there_are_nine_folders():
    assert len(_groups(_doc_tree())) == 9


def test_no_folder_holds_a_single_module():
    thin = {name: modules for name, modules in _groups(_doc_tree()).items() if len(modules) < 2}
    assert not thin, f"a folder of one is a heading pretending to be a category: {thin}"


def test_every_real_package_appears_exactly_once():
    listed = [module for modules in _groups(_doc_tree()).values() for module in modules]
    repeated = {name for name in listed if listed.count(name) > 1}
    assert not repeated, f"listed more than once: {sorted(repeated)}"

    expected = _packages() - ALIASES - {"pinneapple"}
    missing = expected - set(listed)
    extra = set(listed) - expected
    assert not missing, f"packages the map never mentions: {sorted(missing)}"
    assert not extra, f"the map names something that is not a package: {sorted(extra)}"


def test_the_aliases_are_stated_rather_than_drawn_as_peers():
    tree = _doc_tree()
    for alias in ALIASES:
        assert alias not in tree, f"{alias} is an alias; say so below the tree instead of drawing it"
    note = (REPO / "docs" / "architecture" / "module_map.md").read_text(encoding="utf-8")
    for alias in ALIASES:
        assert alias in note, f"{alias} is not mentioned anywhere in the map document"


def test_all_library_directories_are_under_src():
    assert not any(p.is_dir() and p.name.startswith("pinneapple") for p in REPO.iterdir())
    assert (REPO / "src" / "pinneapple" / "__init__.py").is_file()
