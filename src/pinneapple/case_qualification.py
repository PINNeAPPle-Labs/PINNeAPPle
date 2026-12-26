"""Opt-in admission of civil scientific case datasets using artifact-bound evidence.

This is an evidence contract, not a numerical verifier or certification. The
caller supplies measurements and independently reviewed acceptance limits.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from pinneapple_veriphysics.trust_policy import CheckEvidence, TrustPolicy
from .ingestion_audit import sha256
from .simulation_fields import read_fields

CHECKS = ("artifacts", "problem", "solver", "mesh_convergence", "time_convergence",
          "reference", "conservation", "fields", "projection", "provenance", "identity")
POLICY = TrustPolicy("case-admission-1", CHECKS)
SCOPE = "surrogate-training"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and np.isfinite(value))


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _record(value):
    return isinstance(value, dict) and bool(value)


def _measured(value, limit):
    if value is None or limit is None:
        return "missing"
    return "pass" if _finite(value) and _finite(limit) and 0 <= value <= limit else "fail"


def _combine(values):
    return "fail" if "fail" in values else "missing" if "missing" in values else "pass"


@dataclass(frozen=True)
class Qualification:
    """Evidence records keyed by case ID, plus explicit engineering tolerances.

    QoI and conservation names and units are part of the contract. The
    verifier must compute the measurements from the bound artifacts before
    constructing this profile; this module cannot authenticate a verifier.
    """
    records: dict
    qoi_limits: dict
    conservation_limits: dict
    residual_limit: float
    projection_limit: float
    qoi_units: dict
    conservation_units: dict

    def __post_init__(self):
        if not _record(self.qoi_limits) or not _record(self.conservation_limits):
            raise ValueError("Explicit QoI and conservation limits required")
        if any(not _finite(v) or v < 0 for v in (
            *self.qoi_limits.values(), *self.conservation_limits.values(),
            self.residual_limit, self.projection_limit
        )):
            raise ValueError("Limits must be finite and nonnegative")
        if (set(self.qoi_units) != set(self.qoi_limits)
                or set(self.conservation_units) != set(self.conservation_limits)
                or not all(_nonempty(x) for x in (*self.qoi_units.values(),
                                                  *self.conservation_units.values()))):
            raise ValueError("Declare the unit of each acceptance limit")

    def evaluate(self, dataset, *, targets, coordinates=None, edges=None):
        """Return per-case TrustPolicy decisions; no normalization or training."""
        hashes = {}
        run_ids = []
        results = []
        for c in dataset.cases:
            if c.geometry.is_file():
                hashes.setdefault(sha256(c.geometry), set()).add(c.geometry_id)
            record = self.records.get(c.case_id, {})
            provenance = record.get("provenance", {}) if isinstance(record, dict) else {}
            run_ids.append(provenance.get("run_id") if isinstance(provenance, dict) else None)
            results.append(sha256(c.simulation) if c.simulation.is_file() else None)
        duplicates = {c.case_id for c,r,d in zip(dataset.cases, run_ids, results)
                      if (r is not None and run_ids.count(r) > 1)
                      or (d is not None and results.count(d) > 1)}
        return tuple(_case_decision(self, dataset, c, hashes, duplicates, targets, coordinates, edges)
                     for c in dataset.cases)


class QualificationError(ValueError):
    pass


def _case_decision(profile, dataset, case, aliases, duplicates, targets, coords, edges):
    record = profile.records.get(case.case_id, {})
    if not isinstance(record, dict):
        record = {}
    states = {}
    artifact_state = []
    actual = {}
    paths = {}
    artifacts = record.get("artifacts", {})
    if not isinstance(artifacts, dict):
        artifacts = {}
    for role in ("geometry", "result", "mesh", "solver_log", "reference",
                 "convergence", "conservation", "projection"):
        entry = artifacts.get(role)
        if not isinstance(entry, dict) or not _nonempty(entry.get("sha256")):
            artifact_state.append("missing")
            continue
        try:
            path = Path(entry["path"]).resolve()
            expected = {"geometry": case.geometry, "result": case.simulation}.get(role)
            if expected is not None and path != expected.resolve():
                artifact_state.append("fail")
                continue
            paths[role] = path
            actual[role] = sha256(path)
            artifact_state.append("pass" if actual[role] == entry["sha256"]
                                  and path.stat().st_size > 0 else "fail")
        except (OSError, KeyError, TypeError, ValueError):
            artifact_state.append("fail")
    # A claimed independent reference cannot simply be the simulated field.
    if actual.get("reference") and actual["reference"] == actual.get("result"):
        artifact_state.append("fail")
    # Sidecars are verifier exports, not unbound status flags. Their measured
    # values and associated result hash must exactly match the admitted record.
    for role, keys in (("convergence", ("mesh_convergence", "time_convergence")),
                       ("conservation", ("conservation",)),
                       ("projection", ("projection",))):
        if role in paths:
            try:
                sidecar = json.loads(paths[role].read_text())
                consistent = sidecar["result_sha256"] == actual.get("result") and all(
                    sidecar.get(key) == record.get(key) for key in keys)
                artifact_state.append("pass" if consistent else "fail")
            except (OSError, KeyError, TypeError, ValueError):
                artifact_state.append("fail")
    states["artifacts"] = _combine(artifact_state)
    problem = record.get("problem", {})
    if not isinstance(problem, dict):
        problem = {}
    required = ("equations", "inputs", "boundary_conditions", "materials")
    def quantities(section):
        return (_record(section) and all(isinstance(v, dict) and
                _nonempty(v.get("unit")) and ("value" in v or _nonempty(v.get("type")))
                for v in section.values()))
    states["problem"] = (
        "pass" if _nonempty(problem.get("equations")) and all(
            quantities(problem.get(k)) for k in required[1:])
        and problem.get("analysis") in ("steady", "transient") else "missing")
    solver = record.get("solver", {})
    if not isinstance(solver, dict):
        solver = {}
    outcome = solver.get("status")
    states["solver"] = _combine([
        "pass" if outcome == "converged" else "missing" if outcome is None else "fail",
        _measured(solver.get("residual"), profile.residual_limit),
        "pass" if _nonempty(solver.get("name")) and _nonempty(solver.get("version"))
        else "missing"])
    def convergence(key):
        val = record.get(key)
        if not isinstance(val, dict):
            return "missing"
        resolution = val.get("resolution")
        if not isinstance(resolution, list) or len(resolution) < 3:
            return "missing"
        if not all(_finite(x) and x > 0 for x in resolution) or not all(
                a > b for a, b in zip(resolution, resolution[1:])):
            return "fail"
        checks = []
        for q, limit in profile.qoi_limits.items():
            raw_qoi = val.get("qoi", {})
            measurements = raw_qoi.get(q, {}) if isinstance(raw_qoi, dict) else {}
            values = measurements.get("values", []) if isinstance(measurements, dict) else []
            if not isinstance(values, list) or len(values) != len(resolution) or not _nonempty(measurements.get("unit")):
                checks.append("missing")
                continue
            if measurements["unit"] != profile.qoi_units[q] or not all(_finite(x) for x in values):
                checks.append("fail")
                continue
            previous, final = abs(values[-3] - values[-2]), abs(values[-2] - values[-1])
            checks.append("pass" if final <= previous and final <= limit else "fail")
        return _combine(checks)
    states["mesh_convergence"] = convergence("mesh_convergence")
    states["time_convergence"] = ("pass" if problem.get("analysis") == "steady" else
                                   convergence("time_convergence"))
    def measure_group(key, limits, units):
        group = record.get(key, {})
        checks = []
        for q, limit in limits.items():
            m = group.get(q, {}) if isinstance(group, dict) else {}
            if not isinstance(m, dict) or not _nonempty(m.get("unit")):
                checks.append("missing")
                continue
            checks.append(_measured(m.get("error"), limit) if m["unit"] == units[q] else "fail")
        return _combine(checks)
    states["reference"] = _combine([
        measure_group("reference", profile.qoi_limits, profile.qoi_units),
        "pass" if _nonempty(record.get("reference_source")) and
        record.get("reference_kind") in ("experiment", "independent_solver", "analytic")
        else "missing"])
    states["conservation"] = measure_group("conservation", profile.conservation_limits, profile.conservation_units)
    try:
        fields = read_fields(case.simulation, fields=dataset.fields)
        units = record.get("field_units", {})
        targets = tuple(targets)
        shape = [fields[k].shape[:-1] for k in targets]
        valid = bool(shape) and len(set(shape)) == 1 and all(fields[k].ndim >= 2 for k in targets)
        if coords:
            valid = valid and fields[coords].ndim == 2 and len(fields[coords]) == shape[0][0]
        if edges:
            e = fields[edges]
            valid = valid and e.ndim == 2 and e.shape[0] == 2 and e.dtype.kind in "iu"
            valid = valid and np.all(e >= 0) and np.all(e < shape[0][0])
        states["fields"] = ("fail" if not valid else "pass" if isinstance(units, dict)
                            and all(_nonempty(units.get(k)) for k in fields) else "missing")
    except (ValueError, OSError, KeyError, IndexError, TypeError, ImportError):
        states["fields"] = "fail"
    projection = record.get("projection", {})
    if not isinstance(projection, dict):
        projection = {}
    method = projection.get("method")
    states["projection"] = _combine([
        "pass" if method in ("identity", "interpolation", "conservative") else "missing",
        _measured(projection.get("error"), profile.projection_limit)])
    if method == "identity" and projection.get("error") not in (None, 0):
        states["projection"] = "fail"
    provenance = record.get("provenance", {})
    states["provenance"] = ("pass" if isinstance(provenance, dict) and all(
        _nonempty(provenance.get(x)) for x in ("run_id", "verifier", "configuration_id"))
        else "missing")
    gh = actual.get("geometry")
    states["identity"] = ("missing" if gh is None else "fail" if len(aliases.get(gh, ())) > 1 or case.case_id in duplicates
                          else "pass")
    # Bind declared metadata, the actual file bytes, case identity and profile.
    try:
        artifact_hash = _digest({
            "case": [case.case_id, case.geometry_id], "record": record,
            "actual": actual, "field_mapping": dataset.fields, "targets": list(targets),
            "coords": coords, "edges": edges,
            "limits": [profile.qoi_limits, profile.conservation_limits,
                       profile.residual_limit, profile.projection_limit, profile.qoi_units,
                       profile.conservation_units]})
    except (TypeError, ValueError):
        artifact_hash = _digest({"case": case.case_id, "invalid_metadata": True})
        states["provenance"] = "fail"
    evidence = tuple(CheckEvidence(k, f"{case.case_id}:{k}:{artifact_hash}", artifact_hash,
                                   states[k]) for k in CHECKS)
    return POLICY.evaluate(artifact_hash, SCOPE, evidence,
                           expires_at=datetime.now(timezone.utc) + timedelta(hours=1))


def require_qualified(dataset, *, targets, coordinates=None, edges=None):
    profile = dataset.qualification
    if not isinstance(profile, Qualification):
        raise QualificationError("Strict admission requires Qualification")
    decisions = profile.evaluate(dataset, targets=targets, coordinates=coordinates, edges=edges)
    if not decisions or len({c.case_id for c in dataset.cases}) != len(decisions):
        raise QualificationError("Empty or duplicate cases")
    refused = [(c.case_id, d.verdict.value, d.reasons) for c, d in zip(dataset.cases, decisions)
               if not d.permits(d.artifact_hash, SCOPE, POLICY.version)]
    if refused:
        raise QualificationError(f"Training data not admitted: {refused}")
    return tuple(d.artifact_hash for d in decisions)


def _fingerprint(prepared):
    h = hashlib.sha256()
    def add(x):
        if isinstance(x, np.ndarray):
            if x.dtype.kind not in "iuf":
                raise QualificationError("Unsupported prepared data type")
            h.update(json.dumps([x.shape, str(x.dtype)]).encode())
            h.update(x.tobytes(order="C"))
        elif isinstance(x, dict):
            h.update(b"{")
            for key in sorted(x):
                add(key)
                add(x[key])
            h.update(b"}")
        elif isinstance(x, (tuple, list)):
            h.update(b"[")
            for item in x:
                add(item)
            h.update(b"]")
        else:
            h.update(json.dumps(x, allow_nan=False).encode() + b"\0")
    add(prepared.architecture)
    add(prepared.normalizer.mean)
    add(prepared.normalizer.scale)
    add(prepared.partitions)
    return h.hexdigest()


@dataclass(frozen=True)
class Admission:
    source: object
    targets: tuple
    coordinates: str | None
    edges: str | None
    hashes: tuple
    fingerprint: str


def bind_prepared(prepared, source, *, targets, coordinates, edges, hashes):
    return Admission(source, tuple(targets), coordinates, edges, hashes, _fingerprint(prepared))


def enforce_admission(prepared):
    admission = getattr(prepared, "admission", None)
    if admission is None:
        return  # legacy, explicitly unqualified workflow
    if not isinstance(admission, Admission):
        raise QualificationError("Invalid admission record")
    current = require_qualified(admission.source, targets=admission.targets,
                                coordinates=admission.coordinates, edges=admission.edges)
    if current != admission.hashes or _fingerprint(prepared) != admission.fingerprint:
        raise QualificationError("Qualification or preparation changed since admission")
