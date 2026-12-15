"""Run the FEniCS bridge in the interpreter that has dolfinx, when this one does not.

DOLFINx is not pip-installable into an arbitrary environment on macOS: it needs PETSc, MPI and VTK built together, so
in practice it lives in a conda environment of its own. Until now this repository could only *detect* such an
environment -- ``list_available_solver_families()`` shells out to it and solves a tiny Poisson problem to prove it
works -- and then had to say that no execution path existed. That is the gap this module closes.

Nothing is reimplemented. The child process imports the same
:class:`~pinneapple_simulation.numerical_solvers.fenics_bridge.FEnicsBridge` this process would have imported, builds
the same specification, and solves it; the only difference is which interpreter runs the code. The payload is JSON and
the answer comes back as ``.npz`` because a ``ProblemSpec`` is not picklable in general (its conditions carry
callables) while the bridge's own specification -- a kind, a rectangle, a parameter dict and boundary conditions that
are a type, a side and a value -- is exactly JSON.

Two things are asked of the environment before it is used, and both are asked by running it: that ``dolfinx`` imports,
and that ``torch`` does too, because the bridge is a ``torch.nn.Module`` and returns a tensor. An environment with
dolfinx but no torch is a real thing on this machine (``pp-solvers``) and it cannot run the bridge, so it is not a
candidate. The probe is a real import in the child, never a guess from the environment's name.

    from pinneapple_simulation.external_solvers.fenics.remote import find, run

    python = find()                 # None when no environment on this machine can run the bridge
    result = run(spec, (32, 32), python=python)
    result["fields"]["u"], result["dofs"]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from pinneapple_core._repo_paths import checkout_root

#: The repository root, put on the child's ``PYTHONPATH`` so it imports this checkout and not an installed copy.
ROOT = checkout_root(__file__, 3)

#: What the child has to be able to do: import both, and say which versions. ``torch`` is not decoration -- the
#: bridge subclasses ``torch.nn.Module`` and returns a tensor, so an environment without it fails on the first line.
PROBE = ("import dolfinx, torch; print('OK', dolfinx.__version__, torch.__version__)")

#: The payload keys the child understands. Kept as a tuple so :func:`run` can refuse an incomplete specification
#: here rather than in a subprocess whose traceback the caller would have to read.
KEYS = ("kind", "domain_bounds", "conditions", "parameters", "mesh")


def interpreters() -> list[str]:
    """Every interpreter on this machine that might have dolfinx: conda's environments, then this one.

    The list is a set of candidates, not an answer -- each is probed by :func:`probe` before it is used. The current
    interpreter is last so an environment set up on purpose wins over the one running this code.
    """
    found: list[str] = []
    try:
        from pinneapple_analysis.verification.solver_orchestration import (
            _discover_conda_dolfinx_candidates,
        )

        found.extend(_discover_conda_dolfinx_candidates())
    except Exception:  # the discovery is a convenience; its absence is not a reason to stop
        pass
    found.append(sys.executable)
    seen: set[str] = set()
    return [p for p in found if p and not (p in seen or seen.add(p))]


def probe(python: str, *, timeout: float = 60.0) -> tuple[bool, str]:
    """Whether ``python`` can run the bridge, and what it said. A real import in that interpreter, not a guess."""
    try:
        done = subprocess.run([python, "-c", PROBE], capture_output=True, text=True, timeout=timeout)
    except Exception as error:
        return False, f"{type(error).__name__}: {error}"
    if done.returncode == 0 and done.stdout.startswith("OK"):
        return True, done.stdout.strip()
    return False, (done.stderr or done.stdout).strip()[-400:]


def find(*, python: str | None = None, timeout: float = 60.0) -> str | None:
    """The first interpreter that can run the bridge, or ``None``.

    ``python`` pins the choice: when it is given and cannot run the bridge, the answer is ``None`` rather than the
    next candidate, because a caller that named an interpreter asked about that one.
    """
    if python is not None:
        return python if probe(python, timeout=timeout)[0] else None
    for candidate in interpreters():
        if probe(candidate, timeout=timeout)[0]:
            return candidate
    return None


def payload(spec: Any, mesh: tuple[int, int]) -> dict[str, Any]:
    """The JSON the child needs, read off a specification in the shape the bridge reads.

    ``conditions`` is a mapping of name to ``{"type", "side", "value"}``; anything else about a condition (a
    ``location_fn``, a selector) is not carried, because a callable cannot cross a process boundary and pretending
    otherwise would silently drop it.
    """
    conditions: dict[str, Any] = {}
    for name, condition in dict(getattr(spec, "conditions", {}) or {}).items():
        conditions[str(name)] = {"type": str(getattr(condition, "type", "dirichlet")),
                                 "side": getattr(condition, "side", None),
                                 "value": getattr(condition, "value", 0.0)}
    return {"kind": str(getattr(spec, "kind", "")),
            "domain_bounds": [float(v) for v in getattr(spec, "domain_bounds", (0.0, 0.0, 1.0, 1.0))],
            "conditions": conditions,
            "parameters": dict(getattr(spec, "parameters", {}) or {}),
            "mesh": [int(mesh[0]), int(mesh[1])]}


def run(spec: Any, mesh: tuple[int, int], *, python: str | None = None, workdir: str | Path | None = None,
        timeout: float = 900.0) -> dict[str, Any]:
    """Solve ``spec`` in the interpreter that has dolfinx and return its fields, dof count and any error.

    Raises :class:`RuntimeError` when no interpreter can run the bridge, and when the child fails in a way that is not
    the solve itself (a traceback is reported with its last lines, so the caller reads the cause and not "exit 1").
    A solve that fails inside the bridge is *not* an exception: the bridge reports it in ``extras["error"]``, and that
    is returned as ``error`` so a caller can tell "the environment is wrong" from "this case did not solve".
    """
    import tempfile

    import numpy as np

    chosen = find(python=python)
    if chosen is None:
        raise RuntimeError(
            "no interpreter on this machine can run the FEnicsBridge: it needs both dolfinx and torch, and "
            f"none of {interpreters()} has them. Install with `conda install -c conda-forge fenics-dolfinx mpich "
            "pyvista` into an environment that also has torch, or set PINNEAPPLE_FENICS_PYTHON to one that does."
        )
    body = payload(spec, mesh)
    missing = [key for key in KEYS if key not in body]
    if missing:  # pragma: no cover - payload() always writes all five; kept so a future edit fails loudly
        raise ValueError(f"the payload is missing {missing}")

    with tempfile.TemporaryDirectory(dir=workdir) as scratch:
        request = Path(scratch) / "spec.json"
        answer = Path(scratch) / "answer.npz"
        request.write_text(json.dumps(body), encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(ROOT) + (os.pathsep + os.environ["PYTHONPATH"]
                                                       if os.environ.get("PYTHONPATH") else ""))
        done = subprocess.run([chosen, "-m", __name__, str(request), str(answer)], capture_output=True, text=True,
                              timeout=timeout, env=env, cwd=scratch)
        if done.returncode != 0 or not answer.is_file():
            tail = (done.stderr or done.stdout).strip().splitlines()[-6:]
            raise RuntimeError(f"the FEniCS interpreter {chosen} failed before solving: " + " | ".join(tail))
        with np.load(answer, allow_pickle=False) as data:
            fields = {key.split(":", 1)[1]: data[key] for key in data.files if key.startswith("field:")}
            coords = data["coords"] if "coords" in data.files else np.empty((0, 0))
            dofs = int(data["dofs"]) if "dofs" in data.files else 0
            error = str(data["error"]) if "error" in data.files else ""
    return {"python": chosen, "fields": fields, "coords": np.asarray(coords), "dofs": dofs, "error": error}


def _main(argv: list[str]) -> int:
    """The child: rebuild the specification, solve it with the bridge, write the fields out."""
    from types import SimpleNamespace

    import numpy as np

    request, answer = Path(argv[0]), Path(argv[1])
    body = json.loads(request.read_text(encoding="utf-8"))
    conditions = {name: SimpleNamespace(**value) for name, value in body["conditions"].items()}
    spec = SimpleNamespace(kind=body["kind"], domain_bounds=tuple(body["domain_bounds"]),
                           conditions=conditions, parameters=dict(body["parameters"]))
    from pinneapple_simulation.numerical_solvers.fenics_bridge import FEnicsBridge

    bridge = FEnicsBridge(mesh_nx=body["mesh"][0], mesh_ny=body["mesh"][1], solver_backend="dolfinx")
    output = bridge.forward(spec)
    fields = dict(output.extras.get("fields") or {})
    coords = output.extras.get("dof_coordinates")
    np.savez(answer,
             **{f"field:{name}": np.asarray(value) for name, value in fields.items()},
             coords=np.asarray(coords) if coords is not None else np.empty((0, 0)),
             dofs=_dofs(output.extras.get("dofs")),
             error=str(output.extras.get("error") or ""))
    return 0


def _dofs(value: Any) -> int:
    """The dof count as one integer: the bridge reports it as a scalar or as the shape of the function space."""
    if value is None:
        return 0
    if isinstance(value, (tuple, list)):
        return int(value[0]) if value else 0
    return int(value)


if __name__ == "__main__":  # pragma: no cover - exercised through run()
    raise SystemExit(_main(sys.argv[1:]))
