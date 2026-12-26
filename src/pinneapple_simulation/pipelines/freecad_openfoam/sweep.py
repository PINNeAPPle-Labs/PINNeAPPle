"""Parameter sweeps / designs of experiments over the inputs of a :class:`.pipeline.PipelineSpec`, and a surrogate
of the results measured on held-out cases.

* :func:`doe`: Latin hypercube, Sobol or full-factorial designs within the input bounds (``scipy.stats.qmc``).
* :class:`Sweep`: one run folder per case (``cases/<id>``), each run by the automation
  :class:`~pinneapple_tools.automation.Runner` in its **own process** (``python -m
  pinneapple_simulation.pipelines.freecad_openfoam run``), ``parallel`` cases at a time. A rerun resumes: a case
  whose run passed or was rejected by its criteria is not run again, a failed or interrupted one resumes after its
  last passed step. ``table()`` collects inputs, state and every numeric output of the post step.
* :func:`fit_surrogate`: :func:`pinneapple_analysis.surrogate.run_study` on the table (every applicable method at
  equal budget, the best chosen on validation data, errors measured on held-out cases it never saw).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .pipeline import PipelineSpec

__all__ = ["doe", "Sweep", "fit_surrogate", "case_id"]


def doe(bounds: dict[str, tuple[float, float]], n: int, method: str = "lhs", seed: int = 0,
        fixed: dict[str, float] | None = None) -> list[dict[str, float]]:
    """``n`` points in the box ``bounds`` (name -> (low, high)): ``lhs`` (Latin hypercube), ``sobol`` or ``grid``
    (``n`` levels per input, n**d points); ``fixed`` values are added to every point."""
    from scipy.stats import qmc
    names = list(bounds)
    lo = np.array([bounds[k][0] for k in names], float)
    hi = np.array([bounds[k][1] for k in names], float)
    d = len(names)
    if method == "lhs":
        U = qmc.LatinHypercube(d=d, seed=seed).random(n)
    elif method == "sobol":
        U = qmc.Sobol(d=d, scramble=True, seed=seed).random(n)
    elif method == "grid":
        g = np.meshgrid(*[np.linspace(0, 1, n)] * d, indexing="ij")
        U = np.stack([x.ravel() for x in g], 1)
    else:
        raise ValueError(f"method {method!r} is not lhs, sobol or grid")
    X = lo + U * (hi - lo)
    return [{**{k: float(round(v, 6)) for k, v in zip(names, row, strict=True)}, **(fixed or {})} for row in X]


def case_id(i: int, inputs: dict[str, float]) -> str:
    return f"c{i:03d}"


@dataclass
class Sweep:
    """``spec`` run at every point of ``design`` (list of input dicts) under ``folder``."""
    spec: PipelineSpec
    design: list[dict[str, float]]
    folder: str | Path
    ids: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.folder = Path(self.folder)
        if not self.ids:
            self.ids = [case_id(i, d) for i, d in enumerate(self.design)]
        if len(self.ids) != len(self.design) or len(set(self.ids)) != len(self.ids):
            raise ValueError("one unique id per design point")
        if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", i) for i in self.ids):
            raise ValueError("case IDs must be safe directory names")
        self.design = [self.spec.to_workflow().resolve_inputs(d) for d in self.design]
        reserved = {"id", "state", "geometry_group", "case_sha256", "evidence_sha256",
                    "evidence_status"}
        if any(reserved.intersection(d) for d in self.design):
            raise ValueError("design input collides with reserved evidence columns")

    def _identity(self) -> dict:
        document = self.spec.document
        cad = None
        if document:
            path = Path(document).resolve()
            if not path.is_file():
                raise ValueError(f"CAD document not found: {path}")
            cad = _file_sha(path)
        # Scope: source of this pipeline, complete spec and resolved inputs;
        # external runtime/environment is recorded by Runner, not authenticated.
        source = {p.name: _file_sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
        spec = self.spec.to_dict()
        context = {"spec": spec, "document_sha256": cad, "pipeline_source": source}
        geometry = {"template": self.spec.template, "document_sha256": cad,
                    "solid": self.spec.solid}
        return {"schema": 1, "context": context,
                "cases": [{"id": i, "inputs": d, "case_sha256": _digest([context, d]),
                           "geometry_group": _digest([geometry, {k: d[k] for k in self.spec.parameters}])}
                          for i, d in zip(self.ids, self.design, strict=True)]}

    def _assert_identity(self) -> dict:
        identity = self._identity()
        manifest = self.folder / "sweep_identity.json"
        if not manifest.is_file() or json.loads(manifest.read_text()) != identity:
            raise ValueError("sweep identity missing or changed; use a new folder (do not reuse old results)")
        return identity

    def save(self) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        identity = self._identity()
        manifest = self.folder / "sweep_identity.json"
        if manifest.exists():
            self._assert_identity()
        else:
            if any((self.folder / "cases").glob("*/run.json")):
                raise ValueError("legacy results lack a sweep identity; use a new folder")
            # Exclusive creation prevents a different design claiming this folder.
            try:
                with manifest.open("x", encoding="utf-8") as f:
                    json.dump(identity, f, allow_nan=False, indent=1)
            except FileExistsError:
                self._assert_identity()
        _atomic_json(self.folder / "pipeline.json", self.spec.to_dict())
        p = self.folder / "design.json"
        _atomic_json(p, [{"id": i, "inputs": d} for i, d in zip(self.ids, self.design, strict=True)])
        return p

    @classmethod
    def load(cls, folder: str | Path) -> Sweep:
        folder = Path(folder)
        spec = PipelineSpec.load(folder / "pipeline.json")
        rows = json.loads((folder / "design.json").read_text())
        return cls(spec, [r["inputs"] for r in rows], folder, [r["id"] for r in rows])

    def _case_identity(self, cid: str) -> dict:
        if cid not in self.ids:
            raise ValueError(f"unknown case ID: {cid}")
        return self._assert_identity()["cases"][self.ids.index(cid)]

    def _certificate(self, cid: str) -> dict:
        expected = self._case_identity(cid)
        out = self.folder / "cases" / cid
        run_path, measured_path = out / "run.json", out / "post" / "measured.json"
        run = json.loads(run_path.read_text())
        workflow = self.spec.to_workflow(out)
        if run.get("inputs") != expected["inputs"] or run.get("workflow") != workflow.to_dict():
            raise ValueError(f"{cid}: run inputs/workflow disagree with sweep identity")
        checks = run.get("criteria") or []
        if (run.get("state") not in ("passed", "rejected")
                or len(checks) != len(workflow.criteria)
                or any(type(c.get("passed")) is not bool for c in checks)
                or (run["state"] == "passed") != all(c["passed"] for c in checks)
                or [(s.get("id"), s.get("state")) for s in run.get("steps", [])]
                   != [(s.id, "passed") for s in workflow.steps]):
            raise ValueError(f"{cid}: incomplete or inconsistent numerical criteria")
        direct = json.loads((out / "pipeline_identity.json").read_text())
        context = self._assert_identity()["context"]
        if (direct.get("spec") != context["spec"] or direct.get("inputs") != expected["inputs"]
                or direct.get("document_sha256") != context["document_sha256"]
                or direct.get("source_sha256") != context["pipeline_source"]):
            raise ValueError(f"{cid}: direct run identity disagrees with sweep")
        measured = json.loads(measured_path.read_text())["measured"]
        if not isinstance(measured, dict):
            raise ValueError(f"{cid}: measured outputs missing")
        from pinneapple_tools.automation.record import file_record

        # The preparation directory is intentionally mutated by native solvers.
        # Its immutable scripts and subsequent CAD/mesh/final fields/logs/post
        # artifacts are checked against the original Runner receipts.
        for step in run["steps"]:
            records = step.get("artifacts") or []
            if not records:
                raise ValueError(f"{cid}: missing artifact receipts for {step['id']}")
            for artifact in records:
                relative = Path(artifact["path"])
                if step["id"] == "case" and relative.as_posix() == "case/case":
                    continue
                actual = (out / relative).resolve()
                if relative.is_absolute() or not actual.is_relative_to(out.resolve()) or not actual.exists():
                    raise ValueError(f"{cid}: missing or unsafe artifact path {relative}")
                current = file_record(actual, out)
                if (current.sha256, current.bytes, current.kind) != (
                        artifact.get("sha256"), artifact.get("bytes"), artifact.get("kind")):
                    raise ValueError(f"{cid}: native evidence artifact changed: {relative}")
        # Runner records SHA256 for declared artifacts, including measured.json.
        post = next(s for s in run["steps"] if s["id"] == "post")
        measured_sha = _file_sha(measured_path)
        matches = [a for a in post.get("artifacts", []) if str(a.get("path", "")).endswith("post/measured.json")]
        if len(matches) != 1 or matches[0].get("sha256") != measured_sha:
            raise ValueError(f"{cid}: measured outputs differ from solver run artifact")
        return {"case_sha256": expected["case_sha256"], "state": run["state"],
                "run_sha256": _file_sha(run_path), "measured_sha256": measured_sha,
                "pipeline_identity_sha256": _file_sha(out / "pipeline_identity.json")}

    def state(self, cid: str) -> str:
        p = self.folder / "cases" / cid / "run.json"
        if not p.is_file():
            return "pending"
        self._case_identity(cid)
        raw = json.loads(p.read_text()).get("state", "pending")
        if raw not in ("passed", "rejected"):
            return raw
        seal = p.parent / "evidence.json"
        if not seal.is_file() or json.loads(seal.read_text()) != self._certificate(cid):
            raise ValueError(f"{cid}: terminal result has missing or changed evidence; use a new folder")
        return raw

    def pending(self) -> list[str]:
        return [c for c in self.ids if self.state(c) not in ("passed", "rejected")]

    def _run_one(self, cid: str, inputs: dict[str, float], log) -> tuple[str, str, float]:
        out = self.folder / "cases" / cid
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "pinneapple_simulation.pipelines.freecad_openfoam", "run",
               str(self.folder / "pipeline.json"), str(out), "--inputs", json.dumps(inputs)]
        t0 = time.time()
        with open(out / "log.pipeline", "a") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        p = out / "run.json"
        st = json.loads(p.read_text()).get("state", "pending") if p.is_file() else "pending"
        if st in ("passed", "rejected"):
            _atomic_json(out / "evidence.json", self._certificate(cid))
        log(f"{cid} {json.dumps(inputs)}: {st} in {time.time() - t0:.0f} s")
        return cid, st, time.time() - t0

    def run(self, parallel: int = 1, log=print) -> list[dict[str, Any]]:
        """Run every pending case (``parallel`` processes at a time) and return :meth:`table`."""
        self.save()
        todo = [(c, d) for c, d in zip(self.ids, self.design, strict=True) if c in set(self.pending())]
        log(f"{len(todo)} of {len(self.ids)} cases to run ({len(self.ids) - len(todo)} already done)")
        with ThreadPoolExecutor(max_workers=max(1, int(parallel))) as ex:
            list(ex.map(lambda a: self._run_one(*a, log), todo))
        rows = self.table()
        (self.folder / "sweep.json").write_text(json.dumps(rows, indent=1))
        _csv(rows, self.folder / "sweep.csv")
        return rows

    def table(self) -> list[dict[str, Any]]:
        """One row per case: id, state, inputs and the numeric outputs of the post step."""
        identity = self._assert_identity()
        rows = []
        for cid, d in zip(self.ids, self.design, strict=True):
            state = self.state(cid)
            ident = identity["cases"][self.ids.index(cid)]
            row: dict[str, Any] = {"id": cid, "state": state, **d,
                                  "geometry_group": ident["geometry_group"],
                                  "case_sha256": ident["case_sha256"],
                                  "evidence_status": "unavailable"}
            if state in ("passed", "rejected"):
                cert = self._certificate(cid)
                row.update(evidence_status="integrity_checked",
                           evidence_sha256=_digest(cert))
                p = self.folder / "cases" / cid / "post" / "measured.json"
                m = json.loads(p.read_text())["measured"]
                row.update({k: v for k, v in m.items() if type(v) in (int, float)
                            and np.isfinite(v) and k not in row})
            rows.append(row)
        return rows


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _file_sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, indent=1, allow_nan=False)
            f.flush()
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def _csv(rows: list[dict[str, Any]], path: Path) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def fit_surrogate(rows: list[dict[str, Any]], inputs: list[str], outputs: list[str], *, test_frac: float = 0.25,
                  val_frac: float = 0.15, seed: int = 0, budget: float = 5.0, methods: Any = "auto",
                  states: tuple[str, ...] = ("passed",), source: str = "FreeCAD -> OpenFOAM sweep",
                  group: str = "geometry_group", shift_frac: float = 0.15):
    """Fit a research surrogate with disjoint geometry groups and solver-accepted labels only.

    Use the table emitted by Sweep, or import an explicitly documented independent numerical
    source with matching group/identity/evidence metadata. CSV provenance is not authentication.
    No missing fields, rejected/failed labels, duplicate identities, or random point split.
    """
    import pandas as pd

    from pinneapple_analysis import surrogate
    from pinneapple_analysis.surrogate.search import real_data_splits

    if not 0 < shift_frac < 1:
        raise ValueError("a nonempty unseen geometry shift split is required")
    if tuple(states) != ("passed",):
        raise ValueError("only solver-accepted cases may train the CFD screening surrogate")
    if not inputs or not outputs or set(inputs) & set(outputs) or len(set(inputs + outputs)) != len(inputs + outputs):
        raise ValueError("distinct nonempty input/output fields required")
    reserved = {"id", "state", group, "case_sha256", "evidence_sha256", "evidence_status"}
    if reserved.intersection(inputs + outputs):
        raise ValueError("identity/evidence columns cannot be model features or targets")
    use = [r for r in rows if r.get("state") == "passed"]
    if not use:
        raise ValueError("no solver-accepted cases")
    if any(r.get("evidence_status") != "integrity_checked" for r in use):
        raise ValueError("passed labels need integrity-checked numerical evidence; rebuild legacy sweeps")
    for r in use:
        for k in ("case_sha256", "evidence_sha256"):
            if not isinstance(r.get(k), str) or not re.fullmatch(r"[0-9a-f]{64}", r[k]):
                raise ValueError("missing case/evidence fingerprint")
        if not isinstance(r.get(group), str) or not r[group].strip():
            raise ValueError("geometry grouping is required")
        for k in inputs + outputs:
            try:
                finite = not isinstance(r.get(k), (bool, np.bool_)) and np.isfinite(float(r[k]))
            except (KeyError, TypeError, ValueError):
                finite = False
            if not finite:
                raise ValueError(f"case {r.get('id')}: missing/nonfinite input or output {k!r}")
    if len({r["case_sha256"] for r in use}) != len(use):
        raise ValueError("duplicate case fingerprints")
    # Duplicate modeled inputs, even across nominal groups, mean an omitted condition
    # or duplicated case. Do not allow those labels to cross the split.
    if group != "geometry_group":
        by_geometry = {}
        for r in use:
            geometry = r.get("geometry_group")
            if not isinstance(geometry, str) or not geometry:
                raise ValueError("custom groups must preserve original geometry_group")
            by_geometry.setdefault(geometry, set()).add(r[group])
        if any(len(labels) > 1 for labels in by_geometry.values()):
            raise ValueError("custom group fragments a physical geometry")
    points = [tuple(float(r[k]) for k in inputs) for r in use]
    if len(set(points)) != len(points):
        raise ValueError("duplicate model inputs; include all varying physical conditions or deduplicate")
    df = pd.DataFrame(use)
    meta = {"source": source, "evidence_authenticated": False, "excluded_rows": len(rows) - len(use),
            "case_sha256": [r["case_sha256"] for r in use],
            "evidence_sha256": [r["evidence_sha256"] for r in use]}
    data = surrogate.from_table(df, inputs, outputs, group=group, meta=meta)
    splits = real_data_splits(data, seed=seed, test_frac=test_frac, val_frac=val_frac, shift_frac=shift_frac)
    parts = {name: sorted(set(data.groups[getattr(splits, name)].tolist()))
             for name in ("train", "val", "test", "shift")}
    splits.info.update(geometry_groups=parts,
                       case_sha256={name: [use[i]["case_sha256"] for i in getattr(splits, name)]
                                    for name in parts})
    st = surrogate.run_study(data, methods=methods, budget=budget, seeds=[seed], splits=splits)
    from pinneapple_analysis.surrogate.study import evaluate
    target_mean = data.Y[splits.train].mean(0)
    scale = data.Y[splits.train].std(0) + 1e-12
    baseline = {name: evaluate("scalar", np.broadcast_to(target_mean, data.Y[getattr(splits, name)].shape),
                               data.Y[getattr(splits, name)], scale, data.output_names)
                for name in ("val", "test", "shift")}
    st.limitations["train_only_mean_baseline"] = baseline
    if st.model is not None:
        st.model.card["train_only_mean_baseline"] = baseline
    st.trust.update(numerical_decision=st.trust.get("decision"), qualification="not_qualified",
                    deployment_authorized=False, evidence_authenticated=False)
    if st.trust.get("decision") == "APPROVED":
        st.trust["decision"] = "REVIEW"
    if st.model is not None:
        m = st.model
        m.card.update(trust=st.trust, cfd_qualification="not_qualified", deployment_authorized=False,
                      evidence_authenticated=False)
        # Keep generic model persistence API. The specialized entrypoint refuses OOD.
    st.notes.append("Geometry groups are disjoint; the shift groups are unseen, not necessarily extrapolative. "
                    "Numerical solver checks and CSV hashes are not field validation or deployment approval.")
    return st


def predict_screened(study, inputs):
    """Research predictions only, using the training envelope; refuse OOD rows."""
    if study.model is None:
        raise ValueError("no trained model")
    result = study.model.predict(inputs, ood_policy="refuse")
    return {**result, "qualification": "not_qualified", "deployment_authorized": False}
