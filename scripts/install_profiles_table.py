"""Render or check the optional-dependency table in the installation guide."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- optional-extras:start -->", "<!-- optional-extras:end -->"
PROFILES = {"start", "cfd", "research", "enterprise", "all"}


def render() -> str:
    with (ROOT / "pyproject.toml").open("rb") as f:
        extras = tomllib.load(f)["project"]["optional-dependencies"]
    rows = [START, "| Extra | Role | Direct requirements |", "|---|---|---|"]
    for name, deps in sorted(extras.items()):
        role = "Profile" if name in PROFILES else "Advanced"
        names = [re.split(r"[<>=!~; ]", dep, maxsplit=1)[0] for dep in deps]
        reqs = ", ".join(f"`{n}`" for n in names) or "Base only"
        rows.append(f"| `{name}` | {role} | {reqs} |")
    return "\n".join([*rows, END])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "docs/getting_started/installation.md"
    original = path.read_text(encoding="utf-8")
    pattern = re.escape(START) + r".*?" + re.escape(END)
    updated, count = re.subn(pattern, lambda _: render(), original, flags=re.S)
    if count != 1:
        parser.error("expected exactly one extras table")
    if args.check:
        if updated != original:
            print("Extra dependency table is stale; run python scripts/install_profiles_table.py")
        return int(updated != original)
    path.write_text(updated, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
