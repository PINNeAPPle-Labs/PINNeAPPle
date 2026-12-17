"""Install the canonical PINNeAPPle Agent Skills into project agent directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copytree

SOURCE = Path(__file__).resolve().parents[1] / ".agents" / "skills"
DESTINATIONS = {
    "codex": Path(".agents") / "skills",
    "claude": Path(".claude") / "skills",
}


def snapshot(folder: Path) -> dict[str, bytes]:
    """Compare the full contents without following symbolic links."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Not a regular skill directory: {folder}")
    result = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symbolic links are not supported: {path}")
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = path.read_bytes()
        elif not path.is_dir():
            raise ValueError(f"Unexpected file type: {path}")
    return result


def install(project: Path, agent: str, selected: list[str] | None = None) -> list[str]:
    """Preflight all copies before creating any; never overwrite local edits."""
    project = project.resolve()
    if not project.is_dir():
        raise ValueError(f"Project directory does not exist: {project}")
    sources = sorted(
        path for path in SOURCE.glob("pinneapple-*")
        if path.is_dir() and (path / "SKILL.md").is_file()
    )
    if not sources:
        raise ValueError(f"No canonical skills found at {SOURCE}")
    if selected:
        names = {path.name for path in sources}
        unknown = sorted(set(selected) - names)
        if unknown:
            raise ValueError("Unknown skills: " + ", ".join(unknown))
        sources = [path for path in sources if path.name in selected]

    agents = list(DESTINATIONS) if agent == "both" else [agent]
    planned = []
    messages = []
    for key in agents:
        relative = DESTINATIONS[key]
        destination = project / relative
        for parent in (project / relative.parts[0], destination):
            if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                raise ValueError(f"Not a regular project directory: {parent}")
        for source in sources:
            target = destination / source.name
            source_files = snapshot(source)
            if target.is_symlink():
                raise ValueError(f"Refusing to overwrite symbolic link: {target}")
            if target.exists():
                if snapshot(target) != source_files:
                    raise ValueError(
                        f"Refusing to overwrite modified skill: {target}. "
                        "Review/back up the existing copy before reinstalling."
                    )
                messages.append(f"Unchanged: {target}")
            else:
                planned.append((source, target))

    for source, target in planned:
        target.parent.mkdir(parents=True, exist_ok=True)
        copytree(source, target)
        messages.append(f"Installed: {target}")
    return messages


def selected_names(skills: list[str] | None, categories: list[str] | None) -> list[str] | None:
    """Resolve a union of explicit names and catalog categories; validate before copying."""
    if not skills and not categories:
        return None
    available = {
        path.parent.name for path in SOURCE.glob("pinneapple-*/SKILL.md")
        if path.is_file()
    }
    names = set(skills or [])
    if categories:
        catalog = json.loads((SOURCE / "catalog.json").read_text(encoding="utf-8"))
        entries = catalog["skills"]
        known_categories = {entry["category"] for entry in entries}
        unknown_categories = sorted(set(categories) - known_categories)
        if unknown_categories:
            raise ValueError("Unknown categories: " + ", ".join(unknown_categories))
        names.update(entry["name"] for entry in entries if entry["category"] in categories)
    unknown = sorted(names - available)
    if unknown:
        raise ValueError("Unknown skills: " + ", ".join(unknown))
    if not names:
        raise ValueError("No skills selected")
    return sorted(names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("codex", "claude", "both"), default="both")
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="Existing target project directory")
    parser.add_argument("--skill", action="append", help="Install only this skill; repeat to select several")
    parser.add_argument("--category", action="append", help="Select a catalog category; repeat to combine categories and skills")
    parser.add_argument("--list", action="store_true", help="List the selected canonical skills without installing")
    args = parser.parse_args()
    try:
        selected = selected_names(args.skill, args.category)
        if args.list:
            for path in sorted(SOURCE.glob("pinneapple-*/SKILL.md")):
                if selected is None or path.parent.name in selected:
                    print(path.parent.name)
            return 0
        for message in install(args.project, args.agent, selected):
            print(message)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Skill installation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
