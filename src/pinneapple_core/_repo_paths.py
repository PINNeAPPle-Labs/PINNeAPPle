"""Locate source files without confusing a checkout with installed packages."""
from pathlib import Path


def checkout_root(file: str, package_parent_depth: int) -> Path:
    candidate = Path(file).resolve().parents[package_parent_depth]
    if candidate.name == "src" and (candidate.parent / "pyproject.toml").is_file():
        return candidate.parent
    return candidate


def source_root(root: Path) -> Path:
    """Support a src checkout, installed package roots and temporary flat test fixtures."""
    root = Path(root)
    return root / "src" if (root / "src" / "pinneapple").is_dir() else root
