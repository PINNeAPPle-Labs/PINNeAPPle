"""A drop-in ``ccx``: same command line, same ``.inp`` in, same ``.frd`` out, fields from a model.

Idea (user request, 2026-09-25): CalculiX (implicit) and OpenRadioss (explicit) already hide FEM
from engineers behind a deck -> solver -> results workflow. Putting a PINN/surrogate *where the
solver is* makes it usable from the tools engineers already have (PrePoMax, cgx, FreeCAD FEM,
ccx2paraview) with no new UI. Replacing the Fortran core of ccx is not practical; replacing the
executable at its input/output interface gives the same effect: point the pre-processor's
"CalculiX executable" setting at ``pinneapple-ccx`` (see :func:`main`).

Guard rail: a model only answers inside its validity envelope (bounding box of the geometry it
was trained on, and the load cases it covers, as declared by the model). Outside it, the real
``ccx`` runs (``--fallback``) or the call fails loudly; a silent extrapolation is never written.

A predictor is any callable ``predict(model: CalculixModel, coords: (N,3)) -> {"DISP": (N,3),
optional "STRESS": (N,6)}`` with an optional ``envelope`` attribute:
``{"bbox": [[xmin,ymin,zmin],[xmax,ymax,zmax]], "E": [lo, hi], "load": [lo, hi]}`` -- or, for the fitted envelope of
``pinneapple_analysis.uncertainty.applicability``, an optional ``applicability`` attribute: an
:class:`ApplicabilityDomain` fitted on the design rows of :func:`design_vector` (the bounding box of the mesh, the
Young modulus and the total load). The declared envelope is a box and two ranges; the fitted one also knows which
corner combinations were never solved. Every fallback to the real solver leaves a line in ``<job>.audit.jsonl``.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections.abc import Callable

import numpy as np

from .frd import write_frd
from .inp import CalculixModel, read_inp

DESIGN_KEYS = ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax", "E", "load")


class OutOfEnvelope(RuntimeError):
    pass


def design_vector(model: CalculixModel, coords: np.ndarray) -> dict[str, float]:
    """The case the model is asked about as named scalars -- the bounding box of the mesh, the Young modulus and the
    total magnitude of the point loads -- so an ``ApplicabilityDomain`` can be fitted on the jobs the model was
    trained on and checked against a new ``.inp``."""
    lo, hi = np.asarray(coords, float).min(0), np.asarray(coords, float).max(0)
    return {"xmin": float(lo[0]), "ymin": float(lo[1]), "zmin": float(lo[2]),
            "xmax": float(hi[0]), "ymax": float(hi[1]), "zmax": float(hi[2]),
            "E": float(model.E), "load": float(sum(abs(v) for _, _, v in model.cloads))}


def check_envelope(model: CalculixModel, coords: np.ndarray, envelope: dict | None, tol: float = 1e-6,
                   applicability=None) -> None:
    """Raise :class:`OutOfEnvelope` when the case is outside the model's envelope: the fitted applicability domain
    when the predictor carries one, and/or the declared ``{"bbox", "E", "load"}`` dictionary."""
    problems: list[str] = []
    if applicability is not None:
        row = design_vector(model, coords)
        unknown = [n for n in applicability.names if n not in row]
        if unknown:
            raise ValueError(f"the applicability domain is fitted on {unknown}, which a CalculiX job does not "
                             f"define; use names from {list(DESIGN_KEYS)}")
        x = np.array([[row[n] for n in applicability.names]])
        in_domain, distance = applicability.check(x)
        if not in_domain[0]:
            shown = ", ".join(f"{n}={row[n]:.6g}" for n in applicability.names)
            problems.append(f"design ({shown}) outside the fitted envelope: nearest training design "
                            f"{distance[0]:.3g} standard deviations away")
    if not envelope:
        if problems:
            raise OutOfEnvelope("; ".join(problems))
        return
    if "bbox" in envelope:
        lo, hi = (np.asarray(v, float) for v in envelope["bbox"])
        span = np.maximum(hi - lo, 1e-12)
        if np.any(coords.min(0) < lo - tol * span) or np.any(coords.max(0) > hi + tol * span):
            problems.append(f"geometry {coords.min(0).round(6).tolist()}..{coords.max(0).round(6).tolist()} "
                            f"outside {lo.tolist()}..{hi.tolist()}")
    if "E" in envelope and not (envelope["E"][0] <= model.E <= envelope["E"][1]):
        problems.append(f"E={model.E:g} outside {envelope['E']}")
    if "load" in envelope and model.cloads:
        total = sum(abs(v) for _, _, v in model.cloads)
        if not (envelope["load"][0] <= total <= envelope["load"][1]):
            problems.append(f"total point load {total:g} outside {envelope['load']}")
    if problems:
        raise OutOfEnvelope("; ".join(problems))


def predict_to_frd(inp_path: str, predictor: Callable, frd_path: str | None = None) -> str:
    """Read ``inp_path``, predict nodal fields, write the matching ``.frd``; returns its path."""
    model = read_inp(inp_path)
    ids, coords = model.node_array()
    check_envelope(model, coords, getattr(predictor, "envelope", None),
                   applicability=getattr(predictor, "applicability", None))
    fields = predictor(model, coords)
    for k, v in fields.items():
        if np.asarray(v).shape[0] != len(ids):
            raise ValueError(f"predictor returned {k} with {np.asarray(v).shape[0]} rows for {len(ids)} nodes")
    frd_path = frd_path or os.path.splitext(inp_path)[0] + ".frd"
    return write_frd(frd_path, ids, coords, model.elements, model.element_type, fields,
                     source=f"pinneapple virtual ccx: {getattr(predictor, '__name__', type(predictor).__name__)}")


def load_predictor(spec: str) -> Callable:
    """``"package.module:attr"`` -> the predictor object (a callable, optionally with ``envelope``)."""
    mod, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(mod), attr or "predictor")
    return obj() if isinstance(obj, type) else obj


def _audit(workdir: str, job: str, event: str, reason: str, predictor: str | None) -> None:
    """One line in ``<job>.audit.jsonl`` per case the model did not answer: which job, why, and who answered."""
    from pinneapple_analysis.uncertainty.prediction import append_audit
    append_audit(os.path.join(workdir, job + ".audit.jsonl"),
                 {"model": predictor, "event": event, "job": job, "reason": reason,
                  "action": "ccx" if event == "fallback" else "refuse"})


def main(argv=None) -> int:
    """``pinneapple-ccx -i job [--predictor pkg.mod:obj] [--fallback]`` (mirrors ``ccx -i job``).

    The predictor can also come from ``PINNEAPPLE_CCX_PREDICTOR`` so that a pre-processor that only
    passes ``-i job`` can still use it.
    """
    ap = argparse.ArgumentParser(prog="pinneapple-ccx")
    ap.add_argument("-i", dest="job", required=True)
    ap.add_argument("--predictor", default=os.environ.get("PINNEAPPLE_CCX_PREDICTOR"))
    ap.add_argument("--fallback", action="store_true", default=os.environ.get("PINNEAPPLE_CCX_FALLBACK") == "1",
                    help="run the real ccx when the model cannot answer (no predictor / out of envelope)")
    a, _ = ap.parse_known_args(argv)
    inp = a.job if a.job.endswith(".inp") else a.job + ".inp"
    job = os.path.splitext(os.path.basename(inp))[0]
    workdir = os.path.dirname(os.path.abspath(inp))
    log = {"job": job, "mode": None}
    try:
        if not a.predictor:
            raise OutOfEnvelope("no predictor configured")
        frd = predict_to_frd(inp, load_predictor(a.predictor))
        log.update(mode="surrogate", frd=frd, predictor=a.predictor)
        print(f" pinneapple virtual ccx: {job}.frd written by {a.predictor}\n\n Job finished")
        code = 0
    except OutOfEnvelope as e:
        _audit(workdir, job, "refused" if not a.fallback else "fallback", str(e), a.predictor)
        if not a.fallback:
            print(f" pinneapple virtual ccx: cannot answer ({e}); rerun with --fallback to use ccx", file=sys.stderr)
            return 2
        from .runner import run_ccx
        r = run_ccx(workdir, job)
        log.update(mode="ccx_fallback", reason=str(e), returncode=r.returncode)
        print(r.stdout)
        code = r.returncode
    with open(os.path.join(workdir, job + ".pinneapple.json"), "w") as f:
        json.dump(log, f, indent=1)  # provenance: which answer the engineer got, and why
    return code


if __name__ == "__main__":
    raise SystemExit(main())
