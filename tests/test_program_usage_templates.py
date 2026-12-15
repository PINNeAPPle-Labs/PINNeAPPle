"""The usage templates are documentation that claims a call works; this is the claim's check.

Every phase of the program has one file in ``docs/program/usage/``, and every python block in it is executed by
``scripts/program/usage_check.py``. A template that drifted from the code fails here — which is the only thing that
makes a usage guide worth reading six months after it was written.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
USAGE = ROOT / "docs" / "program" / "usage"
HEADING = re.compile(r"^#\s+(\d+)\s+—\s+(.+)$", re.M)
BLOCK = re.compile(r"```python\n(.*?)```", re.S)

PHASES = [f"{number:02d}" for number in range(1, 45)]


def _files() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in sorted(USAGE.glob("*.md")):
        heading = HEADING.search(path.read_text())
        if heading:
            found[heading.group(1)] = path
    return found


def test_every_phase_has_a_usage_template():
    found = _files()
    missing = [phase for phase in PHASES if phase not in found]
    assert not missing, f"phases with no usage template: {missing}"


def test_every_template_has_at_least_one_block_and_says_where_the_code_lives():
    for path in _files().values():
        text = path.read_text()
        assert BLOCK.search(text), f"{path.name} has no python block"
        assert "## Where it lives" in text, f"{path.name} does not say where the code lives"


def test_no_template_carries_a_placeholder():
    # a template with "..." in it is documentation of a call nobody made
    for path in _files().values():
        for code in BLOCK.findall(path.read_text()):
            body = "\n".join(line for line in code.splitlines() if not line.strip().startswith("#"))
            assert "..." not in body, f"{path.name} carries a placeholder:\n{body}"


def test_every_block_runs():
    finished = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "program" / "usage_check.py"), "--timeout", "300"],
        cwd=ROOT, capture_output=True, text=True,
    )
    report = finished.stdout + finished.stderr
    assert finished.returncode == 0, f"a template does not run:\n{report[-4000:]}"
    assert " 0 failed" in report, report[-2000:]


def test_the_guide_is_generated_from_the_same_files(tmp_path):
    out = tmp_path / "guide.pdf"
    finished = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "program" / "usage_guide.py"), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert finished.returncode == 0, finished.stderr[-2000:]
    assert out.exists() and out.stat().st_size > 20_000, "the guide is not a document"


@pytest.mark.parametrize("phase", ["01", "12", "40"])
def test_a_template_is_runnable_on_its_own(phase):
    path = _files().get(phase)
    assert path is not None, f"phase {phase} has no template"
    finished = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "program" / "usage_check.py"), "--only", phase, "--timeout", "300"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert finished.returncode == 0, finished.stdout[-2000:]
