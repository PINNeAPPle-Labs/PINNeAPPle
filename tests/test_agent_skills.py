"""Dependency-free regression checks for the Agent Skills pack and installer."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents" / "skills"
INSTALLER = ROOT / "scripts" / "install_agent_skills.py"
CATALOG = json.loads((SKILLS / "catalog.json").read_text(encoding="utf-8"))
EXPECTED = {skill["name"] for skill in CATALOG["skills"]}
BY_NAME = {skill["name"]: skill for skill in CATALOG["skills"]}


def invoke(project: Path, agent: str = "both", installer: Path = INSTALLER, *extra: str):
    return subprocess.run(
        [sys.executable, str(installer), "--agent", agent, "--project", str(project), *extra],
        capture_output=True, text=True, check=False,
    )


class AgentSkillsTest(unittest.TestCase):
    def test_skill_metadata_and_repository_references(self):
        skills = {path.parent.name: path for path in SKILLS.glob("*/SKILL.md")}
        self.assertEqual(set(skills), EXPECTED)
        self.assertEqual(CATALOG["schema"], "pinneapple-agent-skills/v1")
        self.assertEqual(len(EXPECTED), len(CATALOG["skills"]))
        self.assertGreaterEqual(len(EXPECTED), 500)
        self.assertEqual(len({skill["description"] for skill in CATALOG["skills"]}), len(EXPECTED))
        for name, path in skills.items():
            with self.subTest(skill=name):
                raw = path.read_text(encoding="utf-8")
                match = re.match(r"^---\n(.*?)\n---\n", raw, re.S)
                self.assertIsNotNone(match)
                values = dict(line.split(": ", 1) for line in match.group(1).splitlines())
                self.assertEqual(values["name"], name)
                self.assertRegex(name, r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
                self.assertLessEqual(len(name), 64)
                self.assertTrue(0 < len(values["description"]) <= 1024)
                self.assertEqual(values["license"], "Apache-2.0")
                self.assertEqual(values["description"], BY_NAME[name]["description"])
                self.assertIn("## Ground every claim", raw)
                self.assertIn("## Deliver", raw)
                refs = raw.split("## Repository references\n", 1)[1]
                paths = re.findall(r"^- `([^`]+)` —", refs, re.M)
                self.assertGreaterEqual(len(paths), 3)
                self.assertEqual(len(paths), len(set(paths)))
                self.assertEqual(paths, BY_NAME[name]["references"])
                for reference in paths:
                    self.assertFalse(Path(reference).is_absolute())
                    self.assertNotIn("..", Path(reference).parts)
                    self.assertTrue((ROOT / reference).is_file(), reference)

    def test_install_both_and_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            first = invoke(project)
            self.assertEqual(first.returncode, 0, first.stderr)
            for agent in (".agents", ".claude"):
                destination = project / agent / "skills"
                self.assertEqual({p.name for p in destination.iterdir()}, EXPECTED)
                for name in EXPECTED:
                    self.assertEqual(
                        (destination / name / "SKILL.md").read_bytes(),
                        (SKILLS / name / "SKILL.md").read_bytes(),
                    )
            second = invoke(project)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(second.stdout.count("Unchanged:"), 2 * len(EXPECTED))

    def test_single_agent_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            result = invoke(project, "claude")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((project / ".agents").exists())
            original = project / ".claude" / "skills" / "pinneapple-discover" / "SKILL.md"
            original.write_text("local edit", encoding="utf-8")
            result = invoke(project)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Refusing to overwrite", result.stderr)
            self.assertEqual(original.read_text(encoding="utf-8"), "local edit")
            self.assertFalse((project / ".agents").exists())

    def test_selective_install_and_unknown_skill(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            missing = invoke(project, "codex", INSTALLER, "--skill", "pinneapple-invented")
            self.assertNotEqual(missing.returncode, 0)
            self.assertFalse((project / ".agents").exists())
            result = invoke(
                project, "codex", INSTALLER, "--skill", "pinneapple-discover",
                "--skill", "pinneapple-veriphysics",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                {p.name for p in (project / ".agents" / "skills").iterdir()},
                {"pinneapple-discover", "pinneapple-veriphysics"},
            )
            self.assertFalse((project / ".claude").exists())
            listed = subprocess.run(
                [sys.executable, str(INSTALLER), "--list"], capture_output=True, text=True, check=False,
            )
            self.assertEqual(listed.returncode, 0, listed.stderr)
            self.assertEqual(set(listed.stdout.splitlines()), EXPECTED)

    def test_category_install_and_list(self):
        expected = {
            item["name"]
            for item in CATALOG["skills"]
            if item["category"] in {"trust", "models"}
        } | {"pinneapple-discover"}
        options = (
            "--category", "trust", "--category", "models",
            "--skill", "pinneapple-discover",
        )
        listed = subprocess.run(
            [sys.executable, str(INSTALLER), "--list", *options],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertEqual(set(listed.stdout.splitlines()), expected)
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            unknown = invoke(project, "codex", INSTALLER, "--category", "invented")
            self.assertNotEqual(unknown.returncode, 0)
            self.assertIn("Unknown categories", unknown.stderr)
            self.assertFalse((project / ".agents").exists())
            result = invoke(project, "codex", INSTALLER, *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                {p.name for p in (project / ".agents" / "skills").iterdir()},
                expected,
            )

    def test_markdown_catalog_links_match_json(self):
        raw = (SKILLS / "CATALOG.md").read_text(encoding="utf-8")
        linked = re.findall(r"^- \[(pinneapple-[a-z0-9-]+)\]\((pinneapple-[a-z0-9-]+)/SKILL\.md\)", raw, re.M)
        self.assertEqual(len(linked), len(EXPECTED))
        self.assertEqual({name for name, target in linked}, EXPECTED)
        self.assertTrue(all(name == target for name, target in linked))

    def test_existing_codex_source_is_not_copied_over_itself(self):
        # Fixture models a PINNeAPPle checkout without mutating this checkout.
        from shutil import copytree

        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            copytree(SKILLS, project / ".agents" / "skills")
            scripts = project / "scripts"
            scripts.mkdir()
            installer = scripts / INSTALLER.name
            installer.write_bytes(INSTALLER.read_bytes())
            result = invoke(project, "both", installer)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count("Unchanged:"), len(EXPECTED))
            self.assertEqual(result.stdout.count("Installed:"), len(EXPECTED))


if __name__ == "__main__":
    unittest.main()
