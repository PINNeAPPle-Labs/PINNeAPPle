"""Which solver answers which request, said in rules a person can read and a test can repeat (#2025).

The ranking is deterministic: no model, no sampling, no hidden preference. Each candidate is checked against the
request for **blockers** (things that make it unable to answer at all) and then **scored** by declared preferences --
the fidelity it buys, the time it costs, the hardware it needs -- and every point and every refusal is written into the
ranking, so the answer to "why this one?" is the ranking itself, not an explanation written afterwards.

    from pinneapple_data.factory import recommend, Need

    rec = recommend(Need(physics="cfd", dimension=3, transient=True, fidelity="high"))
    rec.chosen                    # 'openfoam'
    print(rec.explain())          # the table, with the reason beside every row

There is no universal solver, and the matrix says so: each entry declares the physics, dimensions, regimes and
licences it really holds, and the ones it does not are blockers rather than low scores. A request nothing can answer
comes back with every refusal named.
"""
from __future__ import annotations

import importlib.util
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

#: fidelity levels, from the one that answers in milliseconds to the one that resolves the field
FIDELITY = ("analytical", "medium", "high")

#: the cost a run is allowed to take
COST = ("seconds", "minutes", "hours")

#: what a solver needs to run on
HARDWARE = ("cpu", "gpu", "any")

#: the licences a request may accept; ``"any"`` accepts every one
LICENCES = ("open-source", "gpl", "lgpl", "proprietary", "freeware")

_COST_RANK = {name: i for i, name in enumerate(COST)}
_FIDELITY_RANK = {name: i for i, name in enumerate(FIDELITY)}


@dataclass(frozen=True)
class SolverCapability:
    """What one solver really holds: the physics, the dimensions, the regime, and what it costs to run."""

    key: str
    label: str
    physics: frozenset[str]
    dimensions: frozenset[int]
    fidelity: str
    cost: str
    licence: str
    hardware: str = "cpu"
    transient: bool = True
    multiphase: bool = False
    contact: bool = False
    executables: tuple[str, ...] = ()          # binaries on PATH
    modules: tuple[str, ...] = ()              # importable Python packages
    notes: str = ""

    def __post_init__(self) -> None:
        if self.fidelity not in FIDELITY:
            raise ValueError(f"fidelity {self.fidelity!r} is not one of {FIDELITY}")
        if self.cost not in COST:
            raise ValueError(f"cost {self.cost!r} is not one of {COST}")
        if self.licence not in LICENCES:
            raise ValueError(f"licence {self.licence!r} is not one of {LICENCES}")
        if self.hardware not in HARDWARE:
            raise ValueError(f"hardware {self.hardware!r} is not one of {HARDWARE}")

    def installed(self) -> bool:
        """Whether this machine has what the solver needs -- the only availability question the matrix asks."""
        for exe in self.executables:
            if shutil.which(exe) is None:
                return False
        return all(importlib.util.find_spec(mod) is not None for mod in self.modules)

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "label": self.label, "physics": sorted(self.physics),
                "dimensions": sorted(self.dimensions), "fidelity": self.fidelity, "cost": self.cost,
                "licence": self.licence, "hardware": self.hardware, "transient": self.transient,
                "multiphase": self.multiphase, "contact": self.contact, "installed": self.installed(),
                "notes": self.notes}


#: the matrix. It is a claim about each solver, not a wish: an entry declares what the solver does, and the request
#: that falls outside it is refused with the reason.
MATRIX: dict[str, SolverCapability] = {c.key: c for c in (
    SolverCapability(
        "openfoam", "OpenFOAM", frozenset({"cfd", "heat", "multiphase", "combustion"}),
        frozenset({2, 3}), fidelity="high", cost="hours", licence="gpl", hardware="cpu",
        transient=True, multiphase=True, contact=False, executables=("simpleFoam", "interFoam"),
        notes="finite volume for incompressible and compressible flow; multiphase through interFoam"),
    SolverCapability(
        "fenicsx", "FEniCSx", frozenset({"pde", "heat", "elasticity", "cfd", "multiphysics"}),
        frozenset({1, 2, 3}), fidelity="high", cost="minutes", licence="lgpl", hardware="cpu",
        transient=True, multiphase=False, contact=True, modules=("dolfinx",),
        notes="finite element for a user-provided variational form; the case is Python, not a deck"),
    SolverCapability(
        "calculix", "CalculiX", frozenset({"structural", "thermal", "contact"}),
        frozenset({2, 3}), fidelity="high", cost="minutes", licence="gpl", hardware="cpu",
        transient=True, multiphase=False, contact=True, executables=("ccx",),
        notes="implicit finite element for solids and contact; the deck is the case"),
    SolverCapability(
        "opm_flow", "OPM Flow", frozenset({"reservoir", "porous"}),
        frozenset({3}), fidelity="high", cost="hours", licence="open-source", hardware="cpu",
        transient=True, multiphase=True, executables=("flow",),
        notes="black-oil reservoir simulation from an Eclipse deck"),
    SolverCapability(
        "analytical", "Closed-form analyses", frozenset({"pipe", "heat", "fin", "acoustics", "pde"}),
        frozenset({0, 1, 2, 3}), fidelity="analytical", cost="seconds", licence="open-source", hardware="any",
        transient=False, notes="the analyses of pinneapple_core.analysis: exact where they apply, and nowhere else"),
)}


@dataclass(frozen=True)
class Need:
    """What the request is: the physics, the geometry's dimension, the regime, and what the answer has to be worth."""

    physics: str
    dimension: int = 3
    transient: bool = False
    multiphase: bool = False
    contact: bool = False
    fidelity: str = "high"
    max_cost: str = "hours"
    licences: tuple[str, ...] = ("any",)
    hardware: str = "cpu"
    requires_installed: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if self.fidelity not in FIDELITY:
            raise ValueError(f"fidelity {self.fidelity!r} is not one of {FIDELITY}")
        if self.max_cost not in COST:
            raise ValueError(f"max_cost {self.max_cost!r} is not one of {COST}")
        if self.hardware not in HARDWARE:
            raise ValueError(f"hardware {self.hardware!r} is not one of {HARDWARE}")

    def to_dict(self) -> dict[str, Any]:
        return {"physics": self.physics, "dimension": self.dimension, "transient": self.transient,
                "multiphase": self.multiphase, "contact": self.contact, "fidelity": self.fidelity,
                "max_cost": self.max_cost, "licences": list(self.licences), "hardware": self.hardware,
                "requires_installed": self.requires_installed, "notes": self.notes}


@dataclass(frozen=True)
class Ranked:
    """One candidate: whether it can answer, how well it answers, and the sentence for each."""

    solver: str
    eligible: bool
    score: float
    reasons: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"solver": self.solver, "eligible": self.eligible, "score": round(self.score, 3),
                "reasons": list(self.reasons), "blockers": list(self.blockers)}


@dataclass(frozen=True)
class Recommendation:
    """The ranking, the one to use and the one to fall back on, with nothing in it a person cannot re-derive."""

    need: Mapping[str, Any]
    ranking: tuple[Ranked, ...]
    chosen: str = ""
    fallback: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"need": dict(self.need), "chosen": self.chosen, "fallback": self.fallback,
                "ranking": [r.to_dict() for r in self.ranking]}

    def explain(self) -> str:
        """The table a report prints: every candidate, its verdict, and the reason beside it."""
        lines = ["| solver | eligible | score | why |", "|---|---|---|---|"]
        for r in self.ranking:
            why = "; ".join(r.blockers or r.reasons) or "-"
            lines.append(f"| {r.solver} | {'yes' if r.eligible else 'no'} | {r.score:.2f} | {why} |")
        head = (f"chosen: {self.chosen or 'none'}"
                + (f"; fallback: {self.fallback}" if self.fallback else ""))
        return head + "\n\n" + "\n".join(lines)


def _blockers(cap: SolverCapability, need: Need) -> list[str]:
    """Every reason this solver cannot answer the request at all."""
    why = []
    if need.physics not in cap.physics:
        why.append(f"it does not hold {need.physics!r} (it holds {', '.join(sorted(cap.physics))})")
    if need.dimension not in cap.dimensions:
        why.append(f"it does not run a {need.dimension}-D case (it runs {sorted(cap.dimensions)})")
    if need.transient and not cap.transient:
        why.append("it is steady only")
    if need.multiphase and not cap.multiphase:
        why.append("it has no multiphase model")
    if need.contact and not cap.contact:
        why.append("it has no contact model")
    if _FIDELITY_RANK[cap.fidelity] < _FIDELITY_RANK[need.fidelity]:
        why.append(f"its fidelity is {cap.fidelity}, below the {need.fidelity} asked for")
    if "any" not in need.licences and cap.licence not in need.licences:
        why.append(f"its licence is {cap.licence}, outside {sorted(need.licences)}")
    if need.hardware != "any" and cap.hardware not in (need.hardware, "any"):
        why.append(f"it runs on {cap.hardware}, the request asks for {need.hardware}")
    if need.requires_installed and not cap.installed():
        why.append("it is not installed on this machine")
    return why


def _reasons(cap: SolverCapability, need: Need) -> tuple[float, list[str]]:
    """The score of an eligible candidate, with one sentence per rule that gave it points."""
    score, why = 0.0, []
    if cap.fidelity == need.fidelity:
        score += 3.0
        why.append(f"fidelity {cap.fidelity}, exactly what was asked")
    elif _FIDELITY_RANK[cap.fidelity] > _FIDELITY_RANK[need.fidelity]:
        score += 1.0
        why.append(f"fidelity {cap.fidelity}, more than the {need.fidelity} asked -- it costs more than it needs to")
    within = _COST_RANK[cap.cost] <= _COST_RANK[need.max_cost]
    if within:
        score += 2.0 - 0.5 * _COST_RANK[cap.cost]        # cheaper is better inside the budget
        why.append(f"cost {cap.cost}, within the {need.max_cost} budget")
    else:
        why.append(f"cost {cap.cost}, above the {need.max_cost} budget -- eligible, but a fallback at best")
    if need.physics in cap.physics:
        score += 1.0
        why.append(f"it is a {need.physics} solver")
    if cap.installed():
        score += 1.0
        why.append("installed on this machine")
    else:
        why.append("not installed: it would have to be provisioned first")
    return score, why


def recommend(need: Need, *, matrix: Mapping[str, SolverCapability] | None = None,
              exclude: Sequence[str] = ()) -> Recommendation:
    """Rank every solver against the request; the highest-scoring eligible one is the recommendation.

    ``matrix`` replaces the shipped one (a campaign with its own tooling), ``exclude`` drops a solver from the ranking
    (one under repair). Neither changes the rules -- only who is asked.
    """
    candidates = matrix if matrix is not None else MATRIX
    ranked: list[Ranked] = []
    for key in sorted(candidates):
        if key in exclude:
            continue
        cap = candidates[key]
        blockers = _blockers(cap, need)
        if blockers:
            ranked.append(Ranked(key, False, 0.0, (), tuple(blockers)))
            continue
        score, why = _reasons(cap, need)
        ranked.append(Ranked(key, True, score, tuple(why)))

    eligible = [r for r in ranked if r.eligible]
    eligible.sort(key=lambda r: (-r.score, _COST_RANK[candidates[r.solver].cost], r.solver))
    chosen = eligible[0].solver if eligible else ""
    fallback = ""
    if len(eligible) > 1:
        # the fallback is the next eligible one, cheapest first: what to reach for when the first is not there
        rest = sorted(eligible[1:], key=lambda r: (_COST_RANK[candidates[r.solver].cost], -r.score, r.solver))
        fallback = rest[0].solver
    return Recommendation(need.to_dict(), tuple(ranked), chosen, fallback)


def matrix_table(*, matrix: Mapping[str, SolverCapability] | None = None) -> str:
    """The capability matrix as the Markdown a document prints, with the availability of this machine."""
    rows = ["| solver | physics | dimensions | fidelity | cost | licence | installed |", "|---|---|---|---|---|---|---|"]
    for cap in (matrix if matrix is not None else MATRIX).values():
        rows.append(f"| {cap.key} | {', '.join(sorted(cap.physics))} | {', '.join(map(str, sorted(cap.dimensions)))} "
                    f"| {cap.fidelity} | {cap.cost} | {cap.licence} | {'yes' if cap.installed() else 'no'} |")
    return "\n".join(rows)


__all__ = ["FIDELITY", "COST", "HARDWARE", "LICENCES", "SolverCapability", "MATRIX", "Need", "Ranked",
           "Recommendation", "recommend", "matrix_table"]
