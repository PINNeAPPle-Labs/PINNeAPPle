"""Run the actual getting-started scripts with a small training and sampling budget."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "examples" / "quickstart"
OUTPUT = {
    "01_first_look": ("coordinates :", "PDE         : burgers"),
    "02_solve_and_compare": ("pinn.predict at 3 points", "analytic at the same ones"),
    "03_trust_card": ("correct field: APPROVED", "scaled field : REJECT"),
    "04_own_problem_and_data": ("relative L2:", "dataset    :", "inner r=0.30"),
    "05_inverse_problem": ("truth inside the CI   : True", "held-out sensors RMSE"),
    "06_use_the_model": ("reload equal : True", "saved        :"),
    "07_benchmark_models": ("VanillaPINN    L2", "SIREN          L2", "HashGridMLP    L2"),
    "08_uncertainty_and_validation": ("95% interval width :", "pinn.exact: relative L2 error"),
    "09_industrial_preset": ("t_close=2.0 s -> NOT OK", "preset.validate(): True"),
    "10_digital_twin": ("field mean", "history records"),
    "11_visualisation": ("[4-D] a field", "all figures in"),
    "12_text_to_twin": ("held-out relative L2:", "updates, field mean"),
    "13_variants_benchmark_inverse": ("recovered r =", "surrogate field vs solver field", "decision:"),
}


def test_every_quickstart_recipe_has_an_output_contract():
    assert {script.stem for script in RECIPES.glob("*.py")} == set(OUTPUT)


@pytest.mark.parametrize("name", OUTPUT)
def test_quickstart_recipe(name, tmp_path):
    env = {**os.environ, "PINNEAPPLE_QUICKSTART_SMOKE": "1", "MPLBACKEND": "Agg",
           "MPLCONFIGDIR": str(tmp_path / ".matplotlib"), "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONUTF8": "1"}
    run = subprocess.run([sys.executable, str(RECIPES / f"{name}.py")], cwd=tmp_path,
                         env=env, capture_output=True, encoding="utf-8", timeout=120, check=False)
    assert run.returncode == 0, f"{run.stdout[-2000:]}\n{run.stderr[-4000:]}"
    for marker in OUTPUT[name]:
        assert marker in run.stdout, run.stdout[-4000:]
    if name == "02_solve_and_compare":
        assert re.search(r"(?m)^analytic\s+analytic\s+ok.*\b0\.000e\+00\s*$", run.stdout)
    if name == "05_inverse_problem":
        match = re.search(r"(?m)^h = (\d+(?:\.\d+)?) ", run.stdout)
        assert match is not None and float(match[1]) == pytest.approx(25.0, abs=0.5)
    if name == "10_digital_twin":
        assert re.search(r"history records\s*:\s*[1-9]\d*", run.stdout)
    for rel in {
        "06_use_the_model": ("runs/quickstart_field.csv", "runs/quickstart_field.npz",
                             "runs/quickstart_model.pt"),
        "11_visualisation": ("runs/visualisation/01_field_1d.png", "runs/visualisation/02_field_2d.png",
                             "runs/visualisation/03_volume_3d.png", "runs/visualisation/04_field_4d.gif"),
    }.get(name, ()):
        assert (tmp_path / rel).stat().st_size > 0
