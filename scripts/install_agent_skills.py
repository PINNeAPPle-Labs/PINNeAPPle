"""Install the canonical PINNeAPPle Agent Skills into project agent directories."""

from __future__ import annotations

import argparse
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("codex", "claude", "both"), default="both")
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="Existing target project directory")
    parser.add_argument("--skill", action="append", help="Install only this skill; repeat to select several")
    parser.add_argument("--list", action="store_true", help="List the canonical skills without installing")
    args = parser.parse_args()
    if args.list:
        for path in sorted(SOURCE.glob("pinneapple-*/SKILL.md")):
            print(path.parent.name)
        return 0
    try:
        for message in install(args.project, args.agent, args.skill):
            print(message)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Skill installation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
