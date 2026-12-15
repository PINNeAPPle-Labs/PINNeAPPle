"""Keep source navigation complete and its relative links resolvable."""
import re
from pathlib import Path

from scripts.generate_directory_readmes import ROOT, SRC, expected, source_dirs


def test_generated_readmes_are_current():
    for path, content in expected().items():
        assert path.is_file(), path.relative_to(ROOT)
        assert path.read_text(encoding="utf-8") == content, path.relative_to(ROOT)


def test_source_index_covers_every_package():
    index = (SRC / "README.md").read_text()
    for folder in source_dirs():
        assert (folder / "README.md").is_file(), folder.relative_to(ROOT)
        if folder.parent == SRC:
            assert f"({folder.name}/README.md)" in index


def test_navigation_relative_links():
    guides = list(expected()) + [
        ROOT / folder / "README.md"
        for folder in (
            "templates", "tests", "notebooks", "apps", "benchmarks", "data",
            "research", "experiments", "projects", "docker", "tools", "api",
            "lab", "paper", "constraints", "changelog.d",
        )
    ]
    for guide in guides:
        # Check markdown navigation links, ignoring docstring prose containing URLs.
        for target in re.findall(r"\]\(([^\s()]+)\)", guide.read_text()):
            if target.startswith(("#", "http:", "https:", "mailto:")):
                continue
            path = guide.parent / target.split("#", 1)[0]
            assert path.exists(), (guide.relative_to(ROOT), target)
