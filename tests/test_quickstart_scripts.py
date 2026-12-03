"""The thirteen quickstart scripts run, and the numbers the guide quotes still hold (#954).

``examples/quickstart/`` holds the scripts that ``GETTING_STARTED.md`` quotes number for number, and nothing in CI ran
them: the manifest gate validates ``experiment.json``, the app-helper check only reads the calls, and the notebook
covers the same recipes but not the ``.py`` files. An API rename could break ``02_solve_and_compare.py`` and turn the
guide into a lie silently.

Two layers, because they answer different questions:

* **Smoke (this file, in ``tests.yml``).** Each script runs to completion with ``PINNEAPPLE_QUICKSTART_SMOKE=1``, the
  switch the scripts read to shrink every budget. It proves the code path still exists and still prints what the guide
  quotes — not the accuracy, which a smoke budget cannot produce.
* **Guide numbers (opt-in, ``PINNEAPPLE_QUICKSTART_FULL=1``, nightly).** The same scripts at their full budget, with
  the accuracy claims the guide makes asserted as bounds. The guide's own text sets each bound: "800 epochs gives
  ~15 % relative error" is a claim about ``relL2 < 0.35``, not about a digit.

Relationship to #960: the smoke run proves "it runs", this file's second layer proves "the numbers hold", and neither
pretends to be the other.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
QUICKSTART = ROOT / "examples" / "quickstart"
TIMEOUT_S = 600

# What each script must print, independent of the training budget. A pattern is a fact about the recipe's structure
# (the decision it reaches, the file it writes, the line it reports), not about a digit a shorter budget moves.
EXPECTATIONS: dict[str, tuple[str, ...]] = {
    "01_first_look.py": (r"pinneapple \d+\.\d+", r"problem presets", r"conditions  :"),
    "02_solve_and_compare.py": (r"analytic : analytic", r"pinn\s+: neural", r"relL2\(u\)"),
    "03_trust_card.py": (r"correct field: APPROVED", r"scaled field : REJECT", r"\[FAIL\] boundary condition"),
    "04_own_problem_and_data.py": (r"relative L2: \d", r"dataset    :", r"every point really is inside|inner r="),
    "05_inverse_problem.py": (r"truth inside the CI\s+: True", r"95% CI", r"best: "),
    "06_use_the_model.py": (r"reload equal : True", r"saved\s+: runs/quickstart_field\.csv"),
    "07_benchmark_models.py": (r"ARENA RESULTS", r"VanillaPINN", r"SIREN", r"HashGridMLP"),
    "08_uncertainty_and_validation.py": (r"95% interval width", r"pinn\.exact", r"pinn\.boundary"),
    "09_industrial_preset.py": (r"t_close=2\.0 s -> NOT OK", r"preset\.validate\(\): True"),
    "10_digital_twin.py": (r"history records : \d+", r"anomalies\s+: \d+"),
    "11_visualisation.py": (r"-> runs/visualisation/01_field_1d\.png", r"04_field_4d"),
    "12_text_to_twin.py": (r"held-out relative L2:", r"twin\s+:", r"artefacts : runs/text_to_twin"),
    "13_variants_benchmark_inverse.py": (r"recovered r = ", r"trust card, surrogate field vs solver field"),
}

def _scripts() -> list[str]:
    return sorted(path.name for path in QUICKSTART.glob("*.py"))


def _run(script: str, *, smoke: bool) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["MPLBACKEND"] = "Agg"
    env["PINNEAPPLE_QUICKSTART_SMOKE"] = "1" if smoke else "0"
    return subprocess.run(
        [sys.executable, str(QUICKSTART / script)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
    )


def test_every_script_in_the_folder_has_an_expectation() -> None:
    """A new recipe without an entry here would run untested, which is the state #954 was filed about."""
    missing = sorted(set(_scripts()) - set(EXPECTATIONS))
    assert not missing, f"these quickstart scripts have no entry in EXPECTATIONS: {missing}"
    stale = sorted(set(EXPECTATIONS) - set(_scripts()))
    assert not stale, f"EXPECTATIONS names scripts the folder no longer has: {stale}"


def test_the_guide_and_the_folder_name_the_same_recipes() -> None:
    """``GETTING_STARTED.md`` links the recipes by number; a renamed script leaves a dead link behind."""
    guide = (ROOT / "GETTING_STARTED.md").read_text(encoding="utf-8")
    for script in _scripts():
        recipe = script.split("_")[0]
        assert f"| {recipe} |" in guide, f"the guide has no recipe row for {recipe} ({script})"


@pytest.mark.parametrize("script", _scripts())
def test_quickstart_script_runs_and_prints_what_the_guide_quotes(script: str) -> None:
    if script == "11_visualisation.py" and importlib.util.find_spec("imageio") is None:
        # The 4-D recipe writes a GIF through imageio, an optional dependency the Colab job installs. The CI step
        # sets PINNEAPPLE_REQUIRE_QUICKSTART=1 so this skip cannot hide a broken recipe in the job that matters.
        if os.environ.get("PINNEAPPLE_REQUIRE_QUICKSTART") == "1":
            pytest.fail("11_visualisation needs imageio, and this run forbids skipping it")
        pytest.skip("imageio is not installed: the 4-D recipe cannot write its GIF")

    result = _run(script, smoke=True)
    output = result.stdout + result.stderr
    assert result.returncode == 0, f"{script} exited {result.returncode}\n{output[-4000:]}"
    for pattern in EXPECTATIONS[script]:
        assert re.search(pattern, output, re.MULTILINE), (
            f"{script} no longer prints /{pattern}/; the guide quotes that line\n{output[-3000:]}"
        )


def test_the_four_dimension_recipe_writes_its_figures() -> None:
    """The visualisation recipe is the one whose product is files, so its files are the assertion."""
    if importlib.util.find_spec("imageio") is None:
        pytest.skip("imageio is not installed")
    out = ROOT / "runs" / "visualisation"
    before = {path.name: path.stat().st_mtime_ns for path in out.glob("*")} if out.is_dir() else {}
    result = _run("11_visualisation.py", smoke=True)
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    for name in ("01_field_1d.png", "02_field_2d.png", "03_volume_3d.png", "04_field_4d.gif"):
        path = out / name
        assert path.is_file() and path.stat().st_size > 0, f"{name} was not written"
        assert before.get(name) != path.stat().st_mtime_ns, f"{name} was not rewritten by this run"


# --------------------------------------------------------------------------------------------
# The second layer: the guide's numbers, at the budget the guide used. Nightly, not on push.
# --------------------------------------------------------------------------------------------

FULL_BUDGET = os.environ.get("PINNEAPPLE_QUICKSTART_FULL") == "1"

requires_full_budget = pytest.mark.skipif(
    not FULL_BUDGET,
    reason="the guide's numbers need the full budget: set PINNEAPPLE_QUICKSTART_FULL=1 (nightly)",
)


def _pinn_relative_l2(output: str) -> float:
    """The ``relL2(u)`` of the ``pinn`` row in the comparison table ``pp.compare`` prints."""
    match = re.search(r"^pinn\s+neural\s+ok\s+\S+\s+\S+\s+\d+\s+([\d.eE+-]+)$", output, re.MULTILINE)
    assert match, f"the comparison table has no pinn row:\n{output[-2000:]}"
    return float(match.group(1))


@requires_full_budget
def test_02_the_pinn_lands_in_the_accuracy_the_guide_states() -> None:
    """The guide says 800 epochs gives ~15 % relative error on burgers_1d. The bound is that claim, not the digit."""
    result = _run("02_solve_and_compare.py", smoke=False)
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    error = _pinn_relative_l2(result.stdout)
    assert error < 0.35, f"800-epoch PINN relative L2 is {error:.3e}; the guide claims ~15 % (0.15)"


@requires_full_budget
def test_04_the_custom_problem_reaches_the_guide_accuracy() -> None:
    """The guide quotes 2.705e-04 on the heat equation against its closed form; the bound is 1e-2."""
    result = _run("04_own_problem_and_data.py", smoke=False)
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    match = re.search(r"relative L2: ([\d.eE+-]+)", result.stdout)
    assert match, result.stdout[-2000:]
    error = float(match.group(1))
    assert error < 1e-2, f"the heat PINN reaches {error:.3e}; the guide quotes 2.705e-04"


@requires_full_budget
def test_05_the_inverse_parameter_is_recovered() -> None:
    """The guide quotes h = 24.97 W/m²K against a true 25.0, with the truth inside the interval."""
    result = _run("05_inverse_problem.py", smoke=False)
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    assert "truth inside the CI   : True" in result.stdout
    match = re.search(r"h = ([\d.]+) W/m²K", result.stdout)
    assert match, result.stdout[-2000:]
    assert abs(float(match.group(1)) - 25.0) / 25.0 < 0.05, f"recovered h = {match.group(1)} against a true 25.0"


@requires_full_budget
def test_09_the_industrial_case_keeps_its_verdict() -> None:
    """The guide quotes a slow closure inside the rating and a fast one over it. The verdict is the number."""
    result = _run("09_industrial_preset.py", smoke=False)
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    assert "t_close=2.0 s -> NOT OK" in result.stdout
    assert "preset.validate(): True" in result.stdout


@requires_full_budget
def test_10_the_twin_flags_the_injected_fault() -> None:
    """The recipe injects a fault partway through the run; the guide shows it flagged."""
    result = _run("10_digital_twin.py", smoke=False)
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    match = re.search(r"anomalies\s+: (\d+)", result.stdout)
    assert match, result.stdout[-2000:]
    assert int(match.group(1)) >= 1, "the injected fault was not flagged"


@requires_full_budget
def test_13_the_inverse_recovers_the_radius_and_the_field_is_checked() -> None:
    """The guide quotes the recovered radius against the true 0.24 and a trust card on the surrogate field."""
    result = _run("13_variants_benchmark_inverse.py", smoke=False)
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    match = re.search(r"recovered r = ([\d.]+)", result.stdout)
    assert match, result.stdout[-2000:]
    recovered = float(match.group(1))
    assert abs(recovered - 0.24) / 0.24 < 0.10, f"recovered r = {recovered:.4f} against a true 0.24"
    assert "trust card, surrogate field vs solver field:" in result.stdout
