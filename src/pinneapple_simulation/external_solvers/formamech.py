"""Optional FormaMech 0.4 structural FEM and PI-GINOT inference."""
from __future__ import annotations

from importlib.metadata import version
from time import monotonic

from .contract import (
    MODULE, OPAQUE, CaseUnsupported, ExternalSolver, RunHandle,
    SolverCase, SolverResults, classify_run, register_solver,
)


def _check_version():
    installed = version("formamech")
    if installed != "0.4.0":
        raise RuntimeError(f"Expected formamech 0.4.0, found {installed}")
    return installed


def predict_bundle(path, document, *, confidence=False):
    """Return the complete native verdict, including refusals. Never infer acceptance."""
    _check_version()
    from formamech.bundle import load_bundle, predict
    from formamech.cli import parse_request

    inputs, queries = parse_request(document)
    return predict(load_bundle(path), inputs, queries, confidence=confidence).document()


def fem_case(request, *, engine="torch-fem-3d", ledger=None):
    """Wrap a native FemRequest3D without relabeling nonlinear physics as linear."""
    return SolverCase(physics=OPAQUE, parameters=dict(request=request, engine=engine, ledger=ledger))


def displacement_case(result, *, points, normals, **design):
    """Build an LPM displacement target at volume nodes. Supply surface points in metres."""
    import numpy as np
    from pinneapple import lpm

    if result.backend != "formamech" or result.units.get("U") != "m":
        raise ValueError("Expected FormaMech SI results")
    return lpm.case(points=points, normals=normals, query=np.column_stack(
        [result.coords[k] for k in "xyz"]), target=result.fields["U"], **design)


def _convert(request, result, installed):
    import numpy as np

    if result.request_id != request.request_id or result.mesh_id != request.mesh.mesh_id:
        raise ValueError("Mismatched request or mesh")
    if not result.converged:
        raise ValueError(f"Newton solve failed: {result.reason}")
    xyz = np.asarray(request.mesh.nodes, dtype=float) * 1e-3
    u = np.asarray(result.nodal_displacement, dtype=float) * 1e-3
    stress = np.asarray(result.nodal_von_mises_mpa, dtype=float) * 1e6
    if not len(xyz) or xyz.shape != (len(xyz), 3) or u.shape != xyz.shape or stress.shape != (len(xyz),):
        raise ValueError("Invalid nodal dimensions")
    diagnostics = [result.min_det_f, result.final_residual_norm]
    if not all(np.isfinite(a).all() for a in (xyz, u, stress, diagnostics)):
        raise ValueError("Non-finite FEM output")
    if result.min_det_f <= 0 or result.final_residual_norm < 0 or (stress < 0).any():
        raise ValueError("Invalid determinant, residual or equivalent stress")
    return SolverResults(
        backend="formamech", version=installed,
        coords={axis: xyz[:, i] for i, axis in enumerate("xyz")},
        fields={"U": u, "von_mises": stress},
        units={"U": "m", "von_mises": "Pa", "max_displacement": "m",
               "x": "m", "y": "m", "z": "m"},
        scalars={"max_displacement": float(np.linalg.norm(u, axis=1).max()),
                 "min_det_f": float(result.min_det_f), "residual": float(result.final_residual_norm)},
        provenance={"physics_domain": "structural", "engine": result.backend_name,
                    "mesh_id": result.mesh_id, "request_hash": request.request_hash},
    )


@register_solver
class FormaMechBackend(ExternalSolver):
    """Synchronous finite-strain FEM. The ledger records numerical checks only."""

    name = kind = "formamech"

    def _requirements(self):
        def probe():
            installed = _check_version()
            from formamech.fem.backend_3d import FemRequest3D
            return callable(FemRequest3D), installed, ""
        return (self._probe(MODULE, self.name, probe, fix="Install pinneapple[formamech]"),)

    def prepare(self, case):
        self.case = self.handle = self._result = None
        self._require_case_supported(case, physics=(OPAQUE,), dimension=3)
        if (case.source or case.geometry or case.material or case.mesh or case.loads
                or case.boundary_conditions or set(case.parameters) != {"request", "engine", "ledger"}):
            raise CaseUnsupported("Use fem_case with all loads and constraints on FemRequest3D")
        if case.parameters["engine"] not in ("torch-fem-3d", "scikit-fem-3d"):
            raise CaseUnsupported("Unsupported FormaMech engine")
        _check_version()
        from formamech.fem.backend_3d import FemRequest3D
        if not isinstance(case.parameters["request"], FemRequest3D):
            raise CaseUnsupported("Expected FemRequest3D")
        self.case = case
        return self.workdir

    def _start(self, timeout):
        self.handle = self._result = None
        if timeout is not None:
            raise CaseUnsupported("In-process FormaMech cannot enforce a timeout")
        from formamech import solve_3d
        from pinneapple_veriphysics.ledger import EvidenceLedger

        start = monotonic()
        params = self.case.parameters
        request = params["request"]
        ledger = params["ledger"] if params["ledger"] is not None else EvidenceLedger()
        installed = _check_version()
        with ledger.run(f"formamech.numerics.{request.request_id}", inputs_sha256=request.request_hash,
                        tool=self.name, tool_version=installed) as entry:
            raw = solve_3d(request, backend=params["engine"])
            entry.outputs = {"engine": raw.backend_name, "converged": bool(raw.converged)}
            try:
                converted = _convert(request, raw, installed)
            except ValueError as exc:
                entry.passed = False
                entry.outputs["reason"] = str(exc)
                log = f"rejected: {exc}"
            else:
                entry.passed = True
                entry.outputs.update(converted.scalars)
                self._result = converted
                log = "accepted"
        self.log_path.write_text(log, encoding="utf-8")
        handle = RunHandle.new(self.name, self.workdir, log_path=self.log_path)
        handle.status = classify_run(backend=self.name, log=log, returncode=int(self._result is None),
                                     converged=("^accepted$",), divergence=("^rejected",),
                                     elapsed_s=monotonic() - start, version=installed)
        return handle

    def _classify(self, handle, returncode):
        return handle.status

    def _results(self):
        return self._result
