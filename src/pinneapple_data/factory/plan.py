"""One factory run: the designs, the solver each one is going to, and the manifest that records both (#2023, #2025).

:func:`plan` does not run a solver. It builds the designs, asks the solver matrix which backend answers each of them,
writes the design table as a CSV, and records everything in a versioned manifest -- which is the part a campaign
needs to reproduce a dataset, and the part that is cheap to review before an hour of solver time is spent.

    from pinneapple_data.factory import DesignSpace, Need, plan

    manifest = plan(space, Need(physics="cfd", dimension=3, fidelity="high"),
                    n=100, seed=7, out_dir="runs/pipe", factory="laminar-pipe")
    manifest.verify()             # [] -- the tree is the one the manifest describes

A request no solver can answer stops the plan before anything is written: the recommendation says why, and a dataset
whose cases have no solver is not a dataset.
"""
from __future__ import annotations

import csv
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .design import DesignError, DesignSpace, Sample
from .manifest import Manifest, ManifestError
from .solvers import MATRIX, Need, Recommendation, SolverCapability, recommend

#: the file the design table is written to inside the plan's folder
DESIGN_TABLE = "designs.csv"


def design_table(sample: Sample) -> list[dict[str, Any]]:
    """The sample as rows a CSV and a diff can hold: the index, the geometry hash and every parameter."""
    return [{"index": d.index, **d.values, "design_hash": d.hash} for d in sample.designs]


def write_design_table(sample: Sample, path: str | Path) -> Path:
    """Write the design table as CSV, its columns in the order the space declares its parameters."""
    rows = design_table(sample)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return p


def plan(space: DesignSpace, need: Need, *, n: int, seed: int = 0, out_dir: str | Path = ".",
         factory: str = "dataset-factory", method: str = "sobol", matrix: Mapping[str, SolverCapability] | None = None,
         pool: int | None = None) -> Manifest:
    """Build ``n`` designs, choose the backend, write the table and the manifest; return the manifest.

    The manifest records the space's declaration, the sample (with what it had to refuse), the recommendation (the
    whole ranking, not only the winner, so the choice can be argued with), and the SHA-256 of the table it wrote.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    sample = space.sample(n, seed=seed, method=method, pool=pool)
    rec: Recommendation = recommend(need, matrix=matrix)
    if not rec.chosen:
        refused = "; ".join(f"{r.solver}: {' / '.join(r.blockers)}" for r in rec.ranking if not r.eligible)
        raise DesignError(f"no solver can run a {need.physics} case at {need.fidelity} fidelity ({refused})")

    table = write_design_table(sample, root / DESIGN_TABLE)
    manifest = Manifest(factory=factory, root=root, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        parameters={"space": space.declaration(), "need": need.to_dict(),
                                    "sampling": {"method": method, "seed": seed, "requested": n}},
                        designs=design_table(sample),
                        solvers={"chosen": rec.chosen, "fallback": rec.fallback,
                                 "ranking": [r.to_dict() for r in rec.ranking],
                                 "matrix": {k: MATRIX[k].to_dict() for k in sorted(MATRIX)}},
                        notes=[f"{len(sample)} of {n} designs, {sample.duplicates} duplicate points dropped",
                               f"{sum(sample.rejected.values())} candidates refused by the constraints",
                               f"backend {rec.chosen}" + (f" (fallback {rec.fallback})" if rec.fallback else "")])
    manifest.add_path(table, kind="output", note="the sampled designs, one row each, with their geometry hash")
    manifest.write()
    return manifest


def verify(out_dir: str | Path) -> list[str]:
    """Every way the folder no longer matches its manifest (empty when it does)."""
    from .manifest import MANIFEST_FILE
    path = Path(out_dir) / MANIFEST_FILE
    if not path.is_file():
        raise ManifestError(f"{path} does not exist: nothing to verify")
    return Manifest.read(path).verify()


__all__ = ["DESIGN_TABLE", "design_table", "write_design_table", "plan", "verify"]
