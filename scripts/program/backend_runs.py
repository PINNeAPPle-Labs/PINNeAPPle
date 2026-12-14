"""Run OpenFOAM, CalculiX and FEniCSx end to end through the solver contract and record what came back.

Phase 07 of the 44-phase program asks for a geometry-to-mesh-to-simulation run for each of the three backends,
"recorded with its output", and for a missing backend to be reported BLOCKED rather than mocked. This script is the
record: it runs each backend through the same :class:`~pinneapple_simulation.external_solvers.contract.SolverCase`,
keeps the environment report, the status, the version, the scalars and the field shapes, and writes them to
``docs/program/backend_runs.json``.

A backend that cannot run is recorded as ``blocked`` with the environment report's own words -- never as a run that
produced numbers. Nothing here is a benchmark: the numbers are the backends' answers to one small case each, kept so
the record can be read against a later run.

    python scripts/program/backend_runs.py            # writes docs/program/backend_runs.json
    python scripts/program/backend_runs.py --print    # ... and prints the table
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

#: One case per backend: the neutral case each one documents it can take. OpenFOAM runs the cavity, CalculiX the
#: cantilever it is checked against beam theory with, and FEniCSx the conduction case whose closed form the bridge's
#: own docstring names -- a plane-stress cantilever locks in bending with P1 triangles, so it is not the case to
#: record a number from.
CASES = {"openfoam": "cavity", "calculix": "cantilever", "fenicsx": "conduction"}


def _case(name: str):
    """The neutral case for one backend. OpenFOAM's is a case directory, so it is built from the shipped cavity."""
    from pinneapple_core.workflows.templates import CASES_DIR
    from pinneapple_simulation.external_solvers.contract import SolverCase

    if name == "cavity":
        return SolverCase.case_directory(CASES_DIR / "cavity", solver="icoFoam",
                                         edits=[{"file": "system/controlDict", "key": "endTime", "value": "1"}])
    return {"cantilever": SolverCase.cantilever, "conduction": SolverCase.conduction}[name]()


def run_one(backend: str) -> dict:
    """One backend, from the environment probe to the fields, with every answer it gave kept."""
    from pinneapple_simulation.external_solvers import get_solver

    record: dict = {"backend": backend, "case": CASES[backend]}
    with tempfile.TemporaryDirectory(prefix=f"pp-{backend}-") as workdir:
        solver = get_solver(backend, workdir=workdir)
        report = solver.check_environment()
        record["environment"] = {"ok": report.ok, "version": report.version, "executable": report.executable,
                                 "requirements": [r.line() for r in report.requirements]}
        if not report.ok:
            record["status"] = "blocked"
            record["why"] = report.why()
            return record
        started = time.time()
        try:
            solver.prepare(_case(CASES[backend]))
            solver.run()
            status = solver.wait(timeout=900.0)
            record["status"] = "converged" if status.ok else "failed"
            record["state"] = str(status.state)
            record["evidence"] = list(status.evidence)[:5]
            if status.ok:
                results = solver.results()
                record["version"] = results.version
                record["scalars"] = {k: (float(v) if isinstance(v, (int, float)) else v)
                                     for k, v in results.scalars.items()}
                record["fields"] = {name: list(array.shape) for name, array in results.fields.items()}
                record["units"] = dict(results.units)
                record["provenance"] = dict(results.provenance)
        except Exception as error:                     # noqa: BLE001 - the record is the point
            record["status"] = "failed"
            record["error"] = f"{type(error).__name__}: {error}"
            record["traceback"] = traceback.format_exc().splitlines()[-4:]
        record["elapsed_s"] = round(time.time() - started, 2)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "docs" / "program" / "backend_runs.json"))
    parser.add_argument("--print", dest="show", action="store_true")
    args = parser.parse_args(argv)

    runs = [run_one(backend) for backend in CASES]
    document = {"generated_on": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "machine": platform.platform(), "python": sys.version.split()[0], "runs": runs}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.show:
        for run in runs:
            print(f"{run['backend']:<10} {run['status']:<10} {run.get('version') or '':<10} "
                  f"{run.get('elapsed_s', '')} s  {run.get('why') or run.get('error') or ''}")
        print(f"wrote {out}")
    return 0 if all(run["status"] == "converged" for run in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
