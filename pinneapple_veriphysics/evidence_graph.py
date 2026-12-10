"""The Evidence Graph: what has been verified, on which version, against what, and whether it is still true.

The rest of VeriPhysics answers one question at a time -- is this residual small, is this conservation law satisfied, is
this interval honest. An engineering decision needs the other question: **is the evidence still about the thing I am
about to use?** That is what this module carries, and it is deliberately small:

* an :class:`Evidence` is one entity (a component, a dataset, a model, a solver, a pipeline stage) at one
  **content hash**, with the dependencies it was verified against (each pinned by its own hash), the metrics measured,
  the thresholds they were compared with, the domain the evidence holds in, the uncertainty, the assumptions, the
  status and the provenance;
* an :class:`EvidenceGraph` holds them, propagates **staleness** along the dependency edges, and re-verifies only what
  is stale (:meth:`EvidenceGraph.verify` with ``incremental=True``);
* a **pipeline gate** (:meth:`EvidenceGraph.require`) refuses to let an unverified or stale dependency pass, and says
  which one and why.

Why staleness is by content hash and not by date
------------------------------------------------
The claim this module makes is narrow and testable: evidence measured for entity ``e`` at hash ``h`` is evidence about
``e`` at hash ``h`` **and about nothing else**. Change a parameter of the component and its hash changes; every
dependent entity is then stale whether or not anyone edited it, and the report says which hash it was verified at. It
does not claim that evidence transfers between different entities, and it does not claim that a passed check at one
point in a domain holds at another -- that is what the validity domain field is for, and
:meth:`Evidence.covers` answers only that question.

What it does not do
-------------------
It decides nothing. A status here is the status the verification module produced, carried along; the graph adds the
propagation and the refusal, not a verdict of its own. And "approved" means the configured checks passed against the
configured thresholds at that hash -- never that the entity is correct.

References
----------
* Oberkampf, W.L. and Roy, C.J., *Verification and Validation in Scientific Computing*, Cambridge University Press,
  2010, ch. 2 -- the distinction between the evidence, the claim it supports and the context it holds in.
* ASME V&V 20-2009 -- the requirement that a validation comparison name its reference and its uncertainty.
* Wilkinson, M.D. et al., "The FAIR Guiding Principles for scientific data management and stewardship", *Scientific
  Data* 3, 2016 -- content-addressed artefacts and the provenance that makes them reusable.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .ledger import sha256_json, utc_now

__all__ = ["STATUSES", "VERDICT_TO_STATUS", "Evidence", "EvidenceGraph", "IncompleteEvidence", "entity_reference",
           "register_verifier", "verifier_for", "registered_kinds", "verify"]

#: The status an entity can carry here. ``stale`` and ``missing`` are the graph's own: they say "there is no
#: current evidence", which is not the same as "the evidence was bad".
STATUSES = ("approved", "rejected", "not run", "stale", "missing")

#: How a :class:`~.check_record.CheckReport` verdict becomes an evidence status.
VERDICT_TO_STATUS = {"pass": "approved", "warning": "approved with warnings", "fail": "rejected", "not run": "not run"}

_GATE_STATUSES = ("approved", "approved with warnings")


class IncompleteEvidence(RuntimeError):
    """Raised by :meth:`EvidenceGraph.require` when an entity cannot be used on the evidence available."""

    def __init__(self, entity_id: str, status: str, blocking: Sequence[str], message: str = "") -> None:
        self.entity_id, self.status, self.blocking = entity_id, status, tuple(blocking)
        detail = f"; blocking: {', '.join(self.blocking)}" if self.blocking else ""
        super().__init__(message or f"{entity_id} is {status}{detail}")


@dataclass(frozen=True)
class Evidence:
    """What was verified about one entity, at one content hash, against pinned dependencies.

    ``content_hash`` is the hash of the entity's own definition (a parameter set, a file, a code path). ``dependencies``
    are ``(entity_id, content_hash)`` pairs: the hashes this evidence was produced against, not "whatever those
    entities are now". ``covers`` answers the only question the validity domain can answer -- are these inputs inside
    the domain the evidence holds in.
    """

    entity_id: str
    kind: str
    content_hash: str
    status: str
    version: str = ""
    dependencies: tuple[tuple[str, str], ...] = ()
    reference: str = ""
    metrics: Mapping[str, float] = field(default_factory=dict)
    thresholds: Mapping[str, float] = field(default_factory=dict)
    validity_domain: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    uncertainty: float | None = None
    assumptions: tuple[str, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)
    stamp: str = ""
    message: str = ""

    def __post_init__(self) -> None:
        if not self.entity_id or not self.kind or not self.content_hash:
            raise ValueError("evidence needs an entity id, a kind and the content hash it is about")
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        object.__setattr__(self, "dependencies", tuple((str(a), str(b)) for a, b in self.dependencies))
        object.__setattr__(self, "metrics", {str(k): float(v) for k, v in self.metrics.items()})
        object.__setattr__(self, "thresholds", {str(k): float(v) for k, v in self.thresholds.items()})
        object.__setattr__(self, "validity_domain",
                           {str(k): (float(lo), float(hi)) for k, (lo, hi) in self.validity_domain.items()})
        object.__setattr__(self, "assumptions", tuple(str(a) for a in self.assumptions))
        object.__setattr__(self, "provenance", dict(self.provenance))
        if not self.stamp:
            object.__setattr__(self, "stamp", utc_now())

    @property
    def usable(self) -> bool:
        return self.status in _GATE_STATUSES

    def covers(self, inputs: Mapping[str, float]) -> tuple[bool, list[str]]:
        """Are these inputs inside the domain this evidence holds in? Missing domains are not "inside"."""
        outside = []
        for name, value in inputs.items():
            bounds = self.validity_domain.get(name)
            if bounds is None:
                outside.append(f"{name} (no validated domain declared)")
                continue
            lo, hi = bounds
            if not lo <= float(value) <= hi:
                outside.append(f"{name}={value:g} outside [{lo:g}, {hi:g}]")
        return (not outside), outside

    def to_dict(self) -> dict[str, Any]:
        return {"entity_id": self.entity_id, "kind": self.kind, "content_hash": self.content_hash,
                "status": self.status, "version": self.version,
                "dependencies": [list(d) for d in self.dependencies], "reference": self.reference,
                "metrics": dict(self.metrics), "thresholds": dict(self.thresholds),
                "validity_domain": {k: list(v) for k, v in self.validity_domain.items()},
                "uncertainty": self.uncertainty, "assumptions": list(self.assumptions),
                "provenance": dict(self.provenance), "stamp": self.stamp, "message": self.message}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Evidence:
        return cls(entity_id=d["entity_id"], kind=d["kind"], content_hash=d["content_hash"], status=d["status"],
                   version=d.get("version", ""), dependencies=tuple(tuple(x) for x in d.get("dependencies", ())),
                   reference=d.get("reference", ""), metrics=d.get("metrics", {}),
                   thresholds=d.get("thresholds", {}),
                   validity_domain={k: tuple(v) for k, v in (d.get("validity_domain") or {}).items()},
                   uncertainty=d.get("uncertainty"), assumptions=tuple(d.get("assumptions", ())),
                   provenance=d.get("provenance", {}), stamp=d.get("stamp", ""), message=d.get("message", ""))

    def __str__(self) -> str:
        head = f"{self.entity_id} [{self.kind}] {self.status} at {self.content_hash[:12]}"
        if self.dependencies:
            head += f" (against {', '.join(f'{a}@{b[:8]}' for a, b in self.dependencies)})"
        return head + (f" -- {self.message}" if self.message else "")


# --------------------------------------------------------------------------- the registry of verifiers
_VERIFIERS: dict[str, Callable[[Any], Any]] = {}
_SHIPPED_LOADED = False


def register_verifier(kind: str) -> Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
    """Declare the function that verifies entities of ``kind``. It returns an :class:`Evidence` or a ``CheckReport``."""

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        _VERIFIERS[str(kind)] = fn
        return fn

    return wrap


def _load_shipped() -> None:
    """Import the modules that register the verifiers the library ships, once.

    Done lazily (and here rather than at import time) because those modules import this one: at import time the two
    would import each other before either finished.
    """
    global _SHIPPED_LOADED
    if _SHIPPED_LOADED:
        return
    _SHIPPED_LOADED = True
    from . import verifiers  # noqa: F401 -- the import is the registration


def verifier_for(kind: str) -> Callable[[Any], Any] | None:
    found = _VERIFIERS.get(str(kind))
    if found is None:
        _load_shipped()
        found = _VERIFIERS.get(str(kind))
    return found


def registered_kinds() -> tuple[str, ...]:
    _load_shipped()
    return tuple(sorted(_VERIFIERS))


# --------------------------------------------------------------------------- entity identity
def entity_reference(entity: Any) -> tuple[str, str, str]:
    """``(entity_id, kind, content_hash)`` for any object.

    An entity may declare them (``entity_id``/``kind``/``content_hash`` attributes, or an ``entity_ref()`` method);
    otherwise the id is its ``name`` (or its class name), the kind is ``"<module>.<class>"`` and the hash is taken over
    its ``describe()`` when it has one -- so a component whose parameters changed gets a different hash without any
    bookkeeping, which is what makes the staleness propagation work.
    """
    ref = getattr(entity, "entity_ref", None)
    if callable(ref):
        out = ref()
        return (str(out[0]), str(out[1]), str(out[2]))
    entity_id = str(getattr(entity, "name", "") or type(entity).__name__)
    kind = str(getattr(entity, "kind", "") or f"{type(entity).__module__}.{type(entity).__name__}")
    declared = getattr(entity, "content_hash", None)
    if isinstance(declared, str) and declared:
        return (entity_id, kind, declared)
    describe = getattr(entity, "describe", None)
    payload = describe() if callable(describe) else {"class": kind, "repr": repr(entity)}
    return (entity_id, kind, sha256_json(payload))


def _as_evidence(value: Any, entity: Any, *, reference: str = "", provenance: Mapping[str, Any] | None = None,
                 dependencies: Sequence[tuple[str, str]] = ()) -> Evidence:
    """An :class:`Evidence` from whatever the verifier returned (evidence, check report, or a mapping)."""
    entity_id, kind, content_hash = entity_reference(entity)
    if isinstance(value, Evidence):
        return value
    report = getattr(value, "status", None)
    if report is not None and hasattr(value, "results"):                    # a CheckReport
        status = VERDICT_TO_STATUS.get(str(report), "not run")
        metrics = {r.name: float(r.value) for r in value.ran if r.value is not None}
        thresholds = {r.name: float(r.threshold) for r in value.ran if r.threshold is not None}
        notes = tuple(getattr(value, "notes", ()))
        message = value.render().splitlines()[1] if value.render() else ""
        return Evidence(entity_id, kind, content_hash, status, dependencies=tuple(dependencies), reference=reference,
                        metrics=metrics, thresholds=thresholds, assumptions=notes,
                        provenance=dict(provenance or {}), message=message)
    if isinstance(value, Mapping):
        return Evidence(entity_id, str(value.get("kind", kind)), str(value.get("content_hash", content_hash)),
                        str(value.get("status", "not run")),
                        dependencies=tuple(value.get("dependencies", ())) or tuple(dependencies),
                        reference=str(value.get("reference", reference)),
                        metrics=value.get("metrics", {}), thresholds=value.get("thresholds", {}),
                        validity_domain=value.get("validity_domain", {}), uncertainty=value.get("uncertainty"),
                        assumptions=tuple(value.get("assumptions", ())),
                        provenance=dict(provenance or {}), message=str(value.get("message", "")))
    raise TypeError(f"the verifier of {kind} returned {type(value).__name__}; expected Evidence, CheckReport or a "
                    "mapping")


# --------------------------------------------------------------------------- the graph
class EvidenceGraph:
    """The evidence of a run, with the dependency edges that decide what is still true.

    ``required`` lists the statuses a pipeline gate accepts (default: approved and approved-with-warnings). The graph
    never invents a status: everything in it came from a verifier, and what it adds is propagation, refusal and a
    report a reviewer can read.
    """

    def __init__(self, *, required: Sequence[str] = ("approved", "approved with warnings")) -> None:
        self.required = tuple(required)
        self._evidence: dict[str, Evidence] = {}
        self._stale: dict[str, str] = {}

    # -- population ------------------------------------------------------------------------------
    def add(self, evidence: Evidence) -> Evidence:
        """Record evidence. If the entity's hash differs from the one on file, everything downstream goes stale."""
        previous = self._evidence.get(evidence.entity_id)
        self._evidence[evidence.entity_id] = evidence
        self._stale.pop(evidence.entity_id, None)
        if previous is not None and previous.content_hash != evidence.content_hash:
            self._invalidate_dependents(evidence.entity_id,
                                        reason=(f"{evidence.entity_id} moved from {previous.content_hash[:12]} to "
                                                f"{evidence.content_hash[:12]}"))
        return evidence

    def verify(self, entity: Any, *, incremental: bool = True, force: bool = False,
               reference: str = "", **kwargs: Any) -> Evidence:
        """Verify ``entity`` -- and, when ``incremental``, first whatever it depends on that is missing or stale.

        An entity declares its dependencies through ``dependencies()`` or a ``dependencies`` attribute: the objects
        themselves, so the graph can verify them, or ``(entity_id, content_hash)`` pairs for evidence produced
        elsewhere. Only the objects are re-verified, and only when their evidence is absent, stale, or was produced at
        a different hash than the one they carry now -- verifying something whose hash has not moved is not repeated
        unless ``force``, which is the point of pinning hashes.
        """
        entity_id, kind, content_hash = entity_reference(entity)
        objects, pinned = [], []
        for dep in _dependencies_of(entity):
            if isinstance(dep, (tuple, list)):
                pinned.append((str(dep[0]), str(dep[1])))
                continue
            objects.append(dep)
            dep_id, _, dep_hash = entity_reference(dep)
            current = self._evidence.get(dep_id)
            if incremental and (self.status(dep_id) in ("missing", "stale")
                                or (current is not None and current.content_hash != dep_hash)):
                self.verify(dep, incremental=True, force=force, reference=reference)
            pinned.append((dep_id, dep_hash))
        if (not force and entity_id in self._evidence and self.status(entity_id) == "approved"
                and self._evidence[entity_id].content_hash == content_hash):
            return self._evidence[entity_id]
        verifier = verifier_for(kind)
        if verifier is None:
            return self.add(Evidence(entity_id, kind, content_hash, "not run", dependencies=tuple(pinned),
                                     reference=reference,
                                     message=f"no verifier is registered for {kind!r}; registered: "
                                             f"{', '.join(registered_kinds()) or 'none'}"))
        value = verifier(entity, **kwargs) if kwargs else verifier(entity)
        evidence = _as_evidence(value, entity, reference=reference, dependencies=tuple(pinned),
                                provenance={"verifier": getattr(verifier, "__name__", str(verifier))})
        return self.add(evidence)

    def invalidate(self, entity_id: str, reason: str = "invalidated by hand") -> list[str]:
        """Mark ``entity_id`` and everything that depends on it stale; returns the ids that changed."""
        changed = [entity_id] if entity_id in self._evidence else []
        self._stale[entity_id] = reason
        changed += self._invalidate_dependents(entity_id, reason=reason)
        return changed

    def _invalidate_dependents(self, entity_id: str, *, reason: str) -> list[str]:
        changed = []
        for eid, ev in self._evidence.items():
            if any(dep_id == entity_id for dep_id, _ in ev.dependencies) and eid not in self._stale:
                self._stale[eid] = reason
                changed.append(eid)
                changed += self._invalidate_dependents(eid, reason=reason)
        return changed

    # -- reading ---------------------------------------------------------------------------------
    def status(self, entity_id: str) -> str:
        """``approved`` / ``rejected`` / ``not run`` / ``stale`` / ``missing`` -- staleness first."""
        if entity_id in self._stale:
            return "stale"
        ev = self._evidence.get(entity_id)
        return "missing" if ev is None else ev.status

    def evidence(self, entity_id: str) -> Evidence | None:
        return self._evidence.get(entity_id)

    @property
    def entities(self) -> tuple[str, ...]:
        return tuple(self._evidence)

    def stale(self) -> dict[str, str]:
        """``{entity_id: why}`` for everything that is not current."""
        return dict(self._stale)

    def chain(self, entity_id: str) -> list[str]:
        """The transitive dependencies of ``entity_id``, dependencies first (a topological order)."""
        seen: list[str] = []

        def walk(eid: str) -> None:
            for dep_id, _ in self._evidence[eid].dependencies:
                if dep_id in seen:
                    continue
                if dep_id in self._evidence:
                    walk(dep_id)
                seen.append(dep_id)

        if entity_id in self._evidence:
            walk(entity_id)
        return seen

    def require(self, entity_id: str, inputs: Mapping[str, float] | None = None) -> Evidence:
        """The pipeline gate: refuse to hand out an entity whose evidence is not current and inside its domain."""
        status = self.status(entity_id)
        ev = self._evidence.get(entity_id)
        if ev is None or status not in self.required:
            blocking = [entity_id] + [e for e in self.chain(entity_id) if self.status(e) not in self.required]
            raise IncompleteEvidence(entity_id, status, blocking,
                                     message=(f"{entity_id} is {status}: "
                                              + (self._stale.get(entity_id, "") or
                                                 (ev.message if ev else "no evidence recorded"))))
        if inputs is not None:
            ok, outside = ev.covers(inputs)
            if not ok:
                raise IncompleteEvidence(entity_id, "outside its validity domain", outside,
                                         message=f"{entity_id} is outside its validity domain: {', '.join(outside)}")
        return ev

    # -- reporting -------------------------------------------------------------------------------
    def report(self) -> str:
        lines = [f"Evidence graph: {len(self._evidence)} entities, {len(self._stale)} stale"]
        for eid in self._evidence:
            lines.append(f"  {self._evidence[eid]}")
        for eid, why in self._stale.items():
            lines.append(f"  {eid}: STALE -- {why}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"required": list(self.required),
                "evidence": [e.to_dict() for e in self._evidence.values()],
                "stale": dict(self._stale)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EvidenceGraph:
        graph = cls(required=tuple(d.get("required", ("approved", "approved with warnings"))))
        for row in d.get("evidence", ()):
            graph._evidence[row["entity_id"]] = Evidence.from_dict(row)
        graph._stale = dict(d.get("stale", {}))
        return graph

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1, sort_keys=True)


def _dependencies_of(entity: Any) -> Iterable[Any]:
    deps = getattr(entity, "dependencies", ())
    return deps() if callable(deps) else deps


def verify(entity: Any, *, graph: EvidenceGraph | None = None, **kwargs: Any) -> Evidence:
    """Verify one entity -- through a graph, or on its own when no graph is given.

    A graph is what makes the dependency edges and the incremental re-verification available; without one, this is the
    single-entity call the rest of the library uses.
    """
    if graph is not None:
        return graph.verify(entity, **kwargs)
    entity_id, kind, content_hash = entity_reference(entity)
    verifier = verifier_for(kind)
    if verifier is None:
        return Evidence(entity_id, kind, content_hash, "not run",
                        message=f"no verifier is registered for {kind!r}")
    return _as_evidence(verifier(entity, **kwargs) if kwargs else verifier(entity), entity,
                        provenance={"verifier": getattr(verifier, "__name__", str(verifier))})
