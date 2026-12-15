"""Explicit CAD/simulation pairing and leakage-resistant case splitting."""

import csv
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    case_id: str
    geometry_id: str
    geometry: Path
    simulation: Path


def load_manifest(path):
    path = Path(path)
    cases = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            case = Case(
                row["case_id"].strip(),
                row["geometry_id"].strip(),
                (path.parent / row["geometry"]).resolve(),
                (path.parent / row["simulation"]).resolve(),
            )
            if not case.case_id or not case.geometry_id:
                raise ValueError("Case and geometry identifiers must be nonempty")
            for file in (case.geometry, case.simulation):
                if not file.is_file():
                    raise FileNotFoundError(file)
            cases.append(case)
    if not cases or len({c.case_id for c in cases}) != len(cases):
        raise ValueError("Manifest must contain unique, nonempty cases")
    return tuple(cases)


def split_cases(cases, *, fractions=(0.7, 0.15, 0.15), seed=0):
    """Keep every geometry group in exactly one partition."""
    cases = tuple(cases)
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("Expected three positive fractions summing to one")
    groups = sorted({c.geometry_id for c in cases})
    if len(groups) < 3:
        raise ValueError("At least three geometry groups are required")
    random.Random(seed).shuffle(groups)
    n = len(groups)
    a = min(n - 2, max(1, round(n * fractions[0])))
    b = min(n - 1, a + max(1, round(n * fractions[1])))
    return {
        name: tuple(c for c in cases if c.geometry_id in selected)
        for name, selected in zip(
            ("train", "validation", "test"),
            map(set, (groups[:a], groups[a:b], groups[b:])),
            strict=True,
        )
    }
