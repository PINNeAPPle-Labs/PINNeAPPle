"""Execute release documentation snippets directly, and verify API reference partitioning."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import runpy
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "docs" / "getting_started" / "tasks"
PAGES = ("pinn", "operator", "validate", "industrial", "step", "fem", "inverse", "uncertainty")


@pytest.mark.parametrize("page", PAGES)
def test_task_documentation_runs_as_written(page, tmp_path):
    blocks = re.findall(r"(?ms)^~~~python\n(.*?)^~~~$", (TASKS / f"{page}.md").read_text(encoding="utf-8"))
    assert len(blocks) == 1
    script = tmp_path / "check_task.py"
    script.write_text(blocks[0], encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))),
               MPLBACKEND="Agg", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1")
    result = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True,
                            encoding="utf-8", timeout=120, check=False)
    assert result.returncode == 0, result.stdout[-3000:] + "\n" + result.stderr[-4000:]


def test_reference_is_generated_from_the_frozen_core(monkeypatch):
    output = {}

    @contextlib.contextmanager
    def capture(path, _mode):
        f = io.StringIO()
        yield f
        output[Path(path).as_posix()] = f.getvalue()

    mock = types.ModuleType("mkdocs_gen_files")
    mock.open = capture
    monkeypatch.setitem(sys.modules, "mkdocs_gen_files", mock)
    generator = runpy.run_path(str(ROOT / "tools" / "gen_api_docs.py"), run_name="_pinneapple_api_test")
    generator["write_core_reference"]()
    frozen = json.loads((ROOT / "api" / "core.json").read_text(encoding="utf-8"))
    assert "pinneapple.solve" in output["api/core/index.md"]
    expected = {name.split(".")[0] for name in frozen["modules"]}
    assert set(output) == {"api/core/index.md", "api/experimental.md"} | {
        f"api/core/{name}.md" for name in expected
    }
    for module, symbols in frozen["modules"].items():
        page = output[f"api/core/{module.split('.')[0]}.md"]
        assert f"## {module}\n" in page
        for name in symbols:
            assert f"`{name}`" in page or f"`{name}(" in page
    assert "pinneapple_quantum" not in output["api/core/index.md"]
    assert "pinneapple_quantum" in output["api/experimental.md"]



def test_mkdocs_run_path_generates_reference_without_replacing_navigation(monkeypatch):
    written = set()

    @contextlib.contextmanager
    def capture(path, _mode):
        written.add(Path(path).as_posix())
        yield io.StringIO()

    mock = types.ModuleType("mkdocs_gen_files")
    mock.open = capture
    monkeypatch.setitem(sys.modules, "mkdocs_gen_files", mock)
    runpy.run_path(str(ROOT / "tools" / "gen_api_docs.py"))
    assert {"api/core/index.md", "api/experimental.md", "api/index.md"} <= written
    assert "SUMMARY.md" not in written
