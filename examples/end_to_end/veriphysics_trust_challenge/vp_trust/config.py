"""The declared settings of the challenge, read from ``configs/challenge.json``.

Everything a verdict depends on -- the design space, the sampling lattice, the model families and, above all, the
tolerances -- is a file, not a constant in the analysis code. The tolerances carry the evidence they were derived
from, because a tolerance that cannot say where it came from is a number someone tuned.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.dirname(HERE)
CONFIG_PATH = os.path.join(EXAMPLE, "configs", "challenge.json")
#: ``VP_TRUST_RESULTS``/``VP_TRUST_RUNS`` redirect the outputs, which is how the tests and a dry run exercise the
#: stages without touching the committed results or the campaign on disk.
RESULTS = os.environ.get("VP_TRUST_RESULTS", os.path.join(EXAMPLE, "results"))
RUNS = os.environ.get("VP_TRUST_RUNS", os.path.join(EXAMPLE, "_runs"))
FIGURES = os.path.join(RESULTS, "figures")

__all__ = ["load", "acceptance", "tolerance", "RESULTS", "RUNS", "FIGURES", "EXAMPLE", "REPO"]


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def acceptance() -> dict[str, dict[str, Any]]:
    """check id -> {tolerance, unit, justification}, in the order the file declares them."""
    return load()["acceptance"]["checks"]


def tolerance(check: str) -> float:
    return float(acceptance()[check]["tolerance"])


@lru_cache(maxsize=1)
def repo_root() -> str:
    """The PINNeAPPle checkout this example lives in (the folder that holds ``pinneapple/``)."""
    path = EXAMPLE
    for _ in range(6):
        path = os.path.dirname(path)
        if os.path.isdir(os.path.join(path, "pinneapple")):
            return path
    raise RuntimeError("could not find the PINNeAPPle checkout above the example")


REPO = repo_root()
