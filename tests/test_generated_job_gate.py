"""The local stand-in for the ``generated`` job must run what the job runs (#964).

``scripts/check_generated.py`` exists because the docs step of that job could not be reproduced locally: nothing told
a contributor that the last step needs ``requirements-docs.txt``. The risk of a hand-written stand-in is drift — a
step added to the workflow and not to the script (or the reverse) keeps reporting PASS while covering less.

This test reads both sides and fails when they disagree, so the script cannot quietly stop meaning the same thing as
the job. It is text-level on purpose: the workflow is a YAML file, and the only facts worth pinning are the commands
and the flags, which do not need a YAML parser to read.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"
SCRIPT = ROOT / "scripts" / "check_generated.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("check_generated", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _generated_job_text() -> str:
    """The ``generated:`` job of the workflow, as text, up to the next job at the same indentation."""
    text = WORKFLOW.read_text(encoding="utf-8")
    match = re.search(r"^  generated:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)", text, re.MULTILINE | re.DOTALL)
    assert match, "the workflow no longer has a `generated:` job"
    return match.group(1)


def _workflow_module_commands() -> set[tuple[str, ...]]:
    """Every module invocation in the job, normalized to ``(-m, module, *args)``.

    The job writes three shapes: ``python -m mod ...`` inside a block, ``run: python -m mod ...`` inline, and an
    env-prefixed one-line command (``PINNEAPPLE_DOCS_STRICT=1 mkdocs build --clean``). All three reduce to the same
    invocation, which is what the script has to run.
    """
    commands: set[tuple[str, ...]] = set()
    for line in _generated_job_text().splitlines():
        stripped = line.strip()
        # A step's command arrives either bare inside a `run: |` block or inline after `run:`.
        for lead in ("- run: ", "run: "):
            if stripped.startswith(lead):
                stripped = stripped[len(lead):]
        argv = stripped.split()
        if not argv or argv[0].startswith("#"):
            continue
        # drop leading shell env assignments (`PINNEAPPLE_DOCS_STRICT=1 ...`)
        while argv and re.fullmatch(r"[A-Z_][A-Z0-9_]*=\S*", argv[0]):
            argv = argv[1:]
        if not argv:
            continue
        if argv[0] in ("python", "python3"):
            argv = argv[1:]
            if argv[:1] != ["-m"]:
                continue
            invocation = tuple(argv)
        elif argv[0] == "mkdocs":
            # the one-line env-prefixed command: `PINNEAPPLE_DOCS_STRICT=1 mkdocs build --clean`
            invocation = ("-m", *argv)
        else:
            # `rm docs/...`, `test -s site/...`: shell assertions the script performs in Python, not module calls
            continue
        # `-m pip install ...` is setup, not a gate: the step it installs into is the one compared.
        if invocation[1] != "pip":
            commands.add(invocation)
    return commands


def test_the_script_runs_every_module_command_of_the_job() -> None:
    script_commands = _load_script().module_commands()
    workflow_commands = _workflow_module_commands()
    missing_in_script = workflow_commands - script_commands
    assert not missing_in_script, (
        "the `generated` job runs commands scripts/check_generated.py does not: "
        f"{sorted(missing_in_script)}"
    )
    missing_in_workflow = script_commands - workflow_commands
    assert not missing_in_workflow, (
        "scripts/check_generated.py runs commands the `generated` job does not: "
        f"{sorted(missing_in_workflow)}"
    )


def test_the_docs_build_is_strict_on_both_sides() -> None:
    text = _generated_job_text()
    assert "PINNEAPPLE_DOCS_STRICT=1 mkdocs build --clean" in text, "the job stopped building the docs strictly"
    assert ("-m", "mkdocs", "build", "--clean") in _load_script().module_commands()


def test_every_generated_file_the_script_checks_off_is_checked_off_by_the_job() -> None:
    script = _load_script()
    job_text = _generated_job_text()
    for path in script.TRACKED_MUST_BE_EMPTY:
        assert path in job_text, f"the job's `git ls-files` no longer names {path}"
    for page in script.SITE_PAGES:
        assert page in job_text, f"the job no longer asserts that {page} was built"


def test_the_docs_step_refuses_with_the_install_command_instead_of_a_traceback(monkeypatch, capsys) -> None:
    script = _load_script()
    monkeypatch.setattr(script, "missing_docs_modules", lambda: ["mkdocs", "mkdocs_gen_files"])
    code = script.main([])
    captured = capsys.readouterr()
    assert code == 2, "a missing docs toolchain is a distinct outcome, not a failed gate"
    assert "pip install -r requirements-docs.txt" in captured.err
    assert "--skip-docs" in captured.err


def test_skip_docs_does_not_require_the_docs_toolchain(monkeypatch, capsys) -> None:
    script = _load_script()
    called: list[str] = []

    def fake_run_sequence(commands):
        called.extend(" ".join(command) for command in commands)
        return True, 0.0, ""

    monkeypatch.setattr(script, "_run_sequence", fake_run_sequence)
    monkeypatch.setattr(script, "_check_nothing_tracked", lambda: (True, 0.0, ""))
    assert script.main(["--skip-docs"]) == 0
    assert len(called) == 5, "the five module commands: hub, flow coverage, example-flows check and doc, studio"
    assert not any("mkdocs" in command for command in called)
