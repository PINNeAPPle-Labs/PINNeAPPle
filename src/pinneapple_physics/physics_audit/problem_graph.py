"""The knowledge graph of one problem, and the decisions it justifies.

:mod:`.knowledge` holds the catalogue: which phenomena exist, which equations represent them, which assumptions each
equation rests on. This module **instantiates** it for a case. ``ProblemGraph.from_problem(problem)`` reads the
case's features (from :func:`~.problem_profile.profile_features`: its own parameters plus the dimensionless numbers
they produce), asks the catalogue which phenomena that puts it in, which equation family the case belongs to
(:func:`~.problem_profile.case_equation`) and, for each assumption of that family, whether the case is ``VALID``,
``MARGINAL``, ``VIOLATED`` or ``UNKNOWN`` in it.

On top of that graph, :func:`justify_decisions` records the decisions a study has to take -- simulator, turbulence
model, mesh and resolution, model family -- as :class:`JustifiedDecision` objects: the options considered, the one
chosen, the graph nodes the choice rests on, the evidence (or its absence), a confidence and, for every option not
chosen, why it was rejected. Nothing is decided per problem: the rules read the graph, and an option loses when its
own equations or assumptions contradict the case.

The scoring and the hard exclusions go through :mod:`pinneapple_decision` (``PhysicsChoice`` constraints,
``RuleBasedBackend``, ``PhysicsDecider``), so a confidence here is the same L0-debiased probability the rest of the
decision layer reports, not a second scale invented in this module.

>>> import pinneapple as pp
>>> problem = pp.PhysicalProblem.from_preset("burgers_1d")
>>> graph = ProblemGraph.from_problem(problem)
>>> [p["phenomenon"] for p in graph.phenomena]
[]
>>> decisions = graph.decisions()
>>> [d.question for d in decisions]
['simulator', 'turbulence_model', 'mesh_resolution', 'model']
"""
from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .assumptions import (
    ASSUMPTIONS,
    STATUS_ORDER,
    UNKNOWN,
    VALID,
    VIOLATED,
    AssumptionCheck,
)
from .knowledge import EQUATIONS, KINDS, PhysicsKnowledgeGraph, default_graph
from .problem_profile import case_equation, case_family, profile_features

__all__ = ["ProblemGraph", "JustifiedDecision", "justify_decisions", "case_facts", "equation_family",
           "SIMULATORS", "TURBULENCE_MODELS", "MESH_STRATEGIES"]

#: Which physics family each entry of :data:`~.knowledge.EQUATIONS` belongs to. Written out one by one on purpose:
#: a family inferred from an entry's assumptions would turn "this equation assumes incompressible" into "this
#: equation is a fluid equation", which is a different claim.
EQ_FAMILIES: dict[str, tuple[str, ...]] = {
    "incompressible Navier-Stokes": ("fluid",),
    "Stokes equations": ("fluid",),
    "Hagen-Poiseuille / laminar correlations": ("fluid",),
    "RANS with eddy viscosity": ("fluid",),
    "smooth-pipe friction correlations (Blasius, Prandtl-Karman)": ("fluid",),
    "Colebrook-White correlation": ("fluid",),
    "compressible Navier-Stokes / Euler": ("fluid",),
    "Boussinesq natural convection": ("fluid",),
    "thin airfoil / vortex lattice": ("fluid",),
    "shallow water equations": ("fluid",),
    "heat equation (constant k)": ("heat",),
    "lumped thermal model": ("heat",),
    "advection-diffusion": ("scalar_transport",),
    "pure diffusion": ("scalar_transport", "potential"),
    "linear elasticity": ("solid",),
    "nonlinear elasticity / plasticity": ("solid",),
}


def equation_family(equation: str) -> tuple[str, ...]:
    """The physics families an entry of ``EQUATIONS`` belongs to (empty when it is not in the table)."""
    return EQ_FAMILIES.get(equation, ())


def _norm(x: Any) -> str:
    return str(x or "").strip().lower()


# ------------------------------------------------------------------------------------------------ the case graph
class ProblemGraph(PhysicsKnowledgeGraph):
    """The catalogue of physics, instantiated for one problem: the phenomena the case is in (with the number that
    triggered each one), the equation family it belongs to, the status of every assumption in the case, the
    mechanisms the case requires and those its equations represent.

    Subclasses :class:`~.knowledge.PhysicsKnowledgeGraph`, so every query of the catalogue works on it
    (``phenomena_triggered``, ``unrepresented``, ``explain``), and it adds the case's own answers:
    :meth:`equation_status`, :meth:`required_mechanisms`, :meth:`gaps`, :meth:`case_nodes`, :meth:`to_mermaid` (which
    draws only the case's part), :meth:`report` and :meth:`decisions`.
    """

    def __init__(self, problem_name: str = "", *, problem: Any = None, features: Mapping[str, float] | None = None,
                 derived: Mapping[str, Mapping[str, Any]] | None = None, case: Any = None):
        super().__init__()
        self.problem_name = problem_name or "case"
        self.problem = problem
        self.features: dict[str, float] = dict(features or {})
        self.derived: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (derived or {}).items()}
        self.case = case
        self.family = ""
        self.checks: dict[str, AssumptionCheck] = {}
        self.phenomena: list[dict[str, Any]] = []
        self.case_equations: tuple[str, ...] = ()
        self.declared: tuple[str, ...] = ()          # the assumptions the case type declares (CaseEquation)
        self.notes: list[str] = []

    # ------------------------------------------------------------------ building
    @classmethod
    def from_problem(cls, problem: Any, *, features: Mapping[str, float] | None = None,
                     preset: str | None = None) -> ProblemGraph:
        """Instantiate the catalogue for ``problem`` (a ``PhysicalProblem``, or anything with the same attributes:
        ``name``, ``pde``, ``parameters``, ``coords``, ``fields``, ``domain_bounds``, ``field_ranges``).

        ``features`` adds or overrides numbers the case does not carry itself (``eps_plus``, ``alpha_deg``...);
        ``preset`` names the case's equation family when the problem's own name and PDE kind do not.
        """
        case = case_equation(problem, preset=preset)
        feats, derived = profile_features(problem, extra=features, preset=preset)
        g = cls(getattr(problem, "name", ""), problem=problem, features=feats, derived=derived, case=case)
        base = default_graph().copy()
        g.nodes, g.edges = base.nodes, base.edges
        g.family = case_family(problem, case)

        for name, a in ASSUMPTIONS.items():
            chk = a.check(feats)
            g.checks[name] = chk
            if name in g.nodes:
                g.nodes[name].data.update(status=chk.status, score=chk.score)
        g.phenomena = g.phenomena_triggered(feats)
        for p in g.phenomena:
            if p["phenomenon"] in g.nodes:
                g.nodes[p["phenomenon"]].data["status"] = p["status"]
        for eq in EQUATIONS:
            g.nodes[eq].data["status"] = g.equation_status(eq)["status"]
        for name, info in g.derived.items():
            if name in g.nodes and g.nodes[name].kind != "parameter":
                continue                                  # an assumption or equation may share a name: never rewrite it
            g.nodes[name] = g.add_node(name, "parameter", **{"value": info.get("value"), "rule": info.get("rule", "")})

        if case is None:
            g.notes.append("no equation family: the case's name and PDE kind are in no CASE_EQUATIONS entry, so the "
                           "graph says only what the dimensionless numbers say")
        elif case.equation is None:
            g.notes.append(f"no equation family: {case.source}")
        else:
            g.case_equations = (case.equation,)
            g.declared = tuple(case.extra_assumptions)
            g.notes.append(f"equation family from {case.source}")
            if case.note:
                g.notes.append(case.note)
        return g

    # ------------------------------------------------------------------ queries over the case
    def equation_status(self, equation: str) -> dict[str, Any]:
        """The case's status in one entry of ``EQUATIONS``: the worst status over the entry's assumptions, the
        assumption that decides it, and the evidence of each one.

        An entry that declares no assumption is ``VALID`` here -- nothing in the code constrains it, which is a
        statement about the table and is reported as ``declared: "none"``. An entry whose assumptions have no
        feature in this case is ``UNKNOWN``: the case says nothing about it, which is never a pass.
        """
        if equation not in EQUATIONS:
            raise KeyError(f"{equation!r} is not an entry of EQUATIONS; known: {sorted(EQUATIONS)}")
        names, mechanisms = EQUATIONS[equation]
        checks = [self.checks[n] for n in names if n in self.checks]
        if checks:
            worst = max(checks, key=lambda c: STATUS_ORDER[c.status])
            status, deciding = worst.status, worst.name
        else:
            status, deciding = VALID, ""
        return {"equation": equation, "status": status, "deciding": deciding,
                "declared": list(names) or "none",
                "assumptions": [(c.name, c.status, list(c.evidence)) for c in checks],
                "mechanisms": list(mechanisms)}

    def represented_mechanisms(self) -> set[str]:
        """Mechanisms the case's own equations represent."""
        out: set[str] = set()
        for eq in self.case_equations:
            out |= set(EQUATIONS[eq][1])
        return out

    def required_mechanisms(self, include_near: bool = False) -> list[str]:
        """Mechanisms the phenomena the case is in require (``NEAR`` ones only when ``include_near``)."""
        taken = {"ACTIVE"} | ({"NEAR"} if include_near else set())
        out: list[str] = []
        for p in self.phenomena:
            if p["status"] in taken:
                for m in p["requires"]:
                    if m not in out:
                        out.append(m)
        return out

    def gaps(self) -> list[str]:
        """Required mechanisms the case's equations do not represent (what a model built on them would miss).

        Restricted to the mechanisms some equation of the catalogue actually represents: a phenomenon such as
        "laminar or transitional flow" requires the regime label "laminar or transitional regime", which is the
        *absence* of a turbulence model rather than a mechanism an equation can add, so it is not a gap.
        """
        known = {m for _, mechanisms in EQUATIONS.values() for m in mechanisms}
        have = self.represented_mechanisms()
        return [m for m in self.required_mechanisms() if m not in have and m in known]

    def status_of(self, assumption: str) -> str:
        return self.checks[assumption].status if assumption in self.checks else UNKNOWN

    def evidence_of(self, name: str) -> list[str]:
        """The evidence behind a node: an assumption's condition lines, or the rule of a derived number."""
        if name in self.checks:
            return list(self.checks[name].evidence)
        info = self.derived.get(name)
        if info:
            return [f"{name} = {info.get('value')!r} from {info.get('rule')}"]
        return [p["evidence"] for p in self.phenomena if p["phenomenon"] == name]

    def case_nodes(self) -> list[str]:
        """The nodes that belong to this case: its equation family, their assumptions and mechanisms, the phenomena
        it is in (with what triggered and what they require) and every assumption the case could actually check."""
        ids: list[str] = list(self.case_equations)
        for eq in self.case_equations:
            ids += [e.dst for e in self.out(eq, "assumes")] + [e.dst for e in self.out(eq, "represents")]
        for p in self.phenomena:
            ids.append(p["phenomenon"])
            ids += list(p["requires"]) + [e.dst for e in self.out(p["phenomenon"], "triggered_by")]
        for name, chk in self.checks.items():
            if chk.status != UNKNOWN:
                ids.append(name)
                ids += [e.dst for e in self.out(name, "valid_when")] + [e.dst for e in self.out(name, "breaks_into")]
        ids += [n for n in self.features if n in self.nodes]
        seen: set[str] = set()
        return [i for i in ids if i in self.nodes and not (i in seen or seen.add(i))]

    def to_mermaid(self, kinds: Sequence[str] = KINDS, ids: Sequence[str] | None = None) -> str:
        """The case's own part of the graph, as Mermaid source (``ids`` draws another selection)."""
        return super().to_mermaid(kinds, ids=self.case_nodes() if ids is None else ids)

    def report(self) -> str:
        """A readable account of the case: features with their rule, phenomena, equation status, gaps."""
        out = [f"# Problem graph: {self.problem_name}", ""]
        if self.notes:
            out += [f"- {n}" for n in self.notes] + [""]
        out.append("## Features")
        for name, value in sorted(self.features.items()):
            rule = self.derived.get(name, {}).get("rule", "")
            out.append(f"- {name} = {value:.4g}" + (f" ({rule})" if rule else ""))
        out.append("")
        out.append("## Phenomena")
        if not self.phenomena:
            out.append("- none of the catalogue's phenomena is triggered by the numbers given")
        for p in self.phenomena:
            out.append(f"- {p['phenomenon']}: {p['status']} ({p['evidence']})"
                       + (f"; requires {', '.join(p['requires'])}" if p.get("requires") else ""))
        out.append("")
        out.append("## Equations")
        if not self.case_equations:
            out.append("- the case's equation family is unknown (see the notes above)")
        for eq in self.case_equations:
            st = self.equation_status(eq)
            line = f"- {eq}: {st['status']}"
            if st["deciding"]:
                line += f" via {st['deciding']}"
            elif st["declared"] == "none":
                line += " (the EQUATIONS entry declares no assumption to check)"
            out.append(line)
            for name, status, ev in st["assumptions"]:
                out.append(f"    [{status}] {name}: {'; '.join(ev)}")
        if self.declared:
            out.append("")
            out.append("## Assumptions the case type declares on top of its equations")
            for name in self.declared:
                out.append(f"- [{self.status_of(name)}] {name}: {'; '.join(self.evidence_of(name))}")
        gaps = self.gaps()
        if gaps:
            out.append("")
            out.append("## Mechanisms the case requires and its equations do not represent")
            out += [f"- {m}" for m in gaps]
        return "\n".join(out)

    def __str__(self) -> str:
        return self.report()

    def decisions(self, **kwargs: Any) -> list[JustifiedDecision]:
        """The justified decisions for this case (see :func:`justify_decisions`)."""
        return justify_decisions(graph=self, **kwargs)


# ------------------------------------------------------------------------------------------------ facts for the
# decision layer
def _target_kind(problem: Any) -> str | None:
    """What the case asks for: ``"field"`` (a solution field), ``"kpi"`` (scalars only) or ``None`` when the case
    does not say."""
    quantities = list(getattr(problem, "quantities", ()) or ())
    if quantities and all(getattr(q, "field", None) is None for q in quantities):
        return "kpi"
    if getattr(problem, "fields", ()):
        return "field"
    return "kpi" if quantities else None


def case_facts(graph: ProblemGraph) -> dict[str, Any]:
    """The graph's answers in the keys the decision layer reads, plus the canonical facts
    :func:`pinneapple_decision.adapter.adapt_problem` infers from them (dimension, time dependence, representation).

    Every value here is a fact of the case or the rule that produced it; what the case does not say (how many
    reference simulations exist, whether an analytical solution is known) is simply absent, and the rules say so in
    their rationale instead of assuming it.
    """
    from pinneapple_decision.adapter import adapt_problem

    p = graph.problem
    facts: dict[str, Any] = {
        "description": graph.problem_name,
        "case_family": graph.family,
        "case_equations": list(graph.case_equations),
        "equation_status": {eq: graph.equation_status(eq) for eq in EQUATIONS},
        "assumption_status": {n: c.status for n, c in graph.checks.items()},
        "phenomena": [x["phenomenon"] for x in graph.phenomena],
        "active_phenomena": [x["phenomenon"] for x in graph.phenomena if x["status"] == "ACTIVE"],
        "required_mechanisms": graph.required_mechanisms(),
        "mechanism_gaps": graph.gaps(),
        "gap_phenomena": [x["phenomenon"] for x in graph.phenomena
                          if x["status"] == "ACTIVE" and set(x["requires"]) & set(graph.gaps())],
        "represented_mechanisms": sorted(graph.represented_mechanisms()),
        "features": dict(graph.features),
    }
    if "Re" in graph.features:
        facts["reynolds"] = graph.features["Re"]
    coords = [_norm(c) for c in (getattr(p, "coords", ()) or ())]
    spatial = [c for c in coords if c not in ("t", "time")]
    if spatial:
        facts["dimension"] = len(spatial)
    if any(c in ("t", "time") for c in coords):
        facts["time_dependent"] = True
    elif spatial:
        facts["time_dependent"] = False
    kind = _target_kind(p)
    if kind:
        facts["target_kind"] = kind
    if getattr(p, "fields", ()):
        facts["fields"] = list(p.fields)
    geometry = getattr(p, "geometry_kind", None) or getattr(p, "name", "")
    if geometry:
        facts["geometry"] = str(geometry)
    # the adapter fills what follows from those facts (representation from the geometry name, dimension from a name
    # that carries "2d"...) and lists the rest as unknown, which is what the rules report.
    return {**adapt_problem(facts).problem, **facts}


# ------------------------------------------------------------------------------------------------ justified decisions
@dataclass
class JustifiedDecision:
    """One decision of a study, with everything a reviewer needs to check it.

    ``options`` are all the alternatives, ``chosen`` the one taken, ``justification`` the sentence that explains it in
    terms of the case's physics, ``graph_nodes`` the nodes of the :class:`ProblemGraph` it rests on (so the reason can
    be read in the graph itself), ``evidence`` the numbers and checks used (empty when the case does not say enough,
    and then ``level`` says so), ``confidence`` the L0-debiased probability of the chosen option, and ``rejected``
    every other option with why it lost -- a hard contradiction from the graph, or the score gap.
    """
    question: str
    options: tuple[str, ...]
    chosen: str
    justification: str
    graph_nodes: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    confidence: float | None = None
    level: str = ""
    rejected: tuple[tuple[str, str], ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def evidence_missing(self) -> bool:
        """True when the choice rests on no evidence about the case (a decision under uncertainty)."""
        return not self.evidence

    def lines(self) -> list[str]:
        conf = "" if self.confidence is None else f" [confidence {self.confidence:.2f}, {self.level}]"
        out = [f"{self.question}: {self.chosen}{conf}", f"  why: {self.justification}"]
        if self.evidence:
            out += [f"  evidence: {e}" for e in self.evidence]
        else:
            out.append("  evidence: none -- the case does not say enough for this decision to be read from its physics")
        if self.graph_nodes:
            out.append("  graph: " + ", ".join(self.graph_nodes))
        for opt, why in self.rejected:
            out.append(f"  rejected {opt}: {why}")
        return out

    def __str__(self) -> str:
        return "\n".join(self.lines())

    def to_dict(self) -> dict[str, Any]:
        return {"question": self.question, "options": list(self.options), "chosen": self.chosen,
                "justification": self.justification, "graph_nodes": list(self.graph_nodes),
                "evidence": list(self.evidence), "confidence": self.confidence, "level": self.level,
                "rejected": [list(r) for r in self.rejected], "diagnostics": dict(self.diagnostics)}


# -- the option tables: which equations each option can solve, and which representation it gives -------------------
# A table like this is a statement about the library (which path runs what), not about a problem. The rules below read
# the case from the graph; these entries say what each alternative is capable of.
SIMULATORS: dict[str, dict[str, Any]] = {
    "openfoam": {
        "equations": ("incompressible Navier-Stokes", "RANS with eddy viscosity",
                      "compressible Navier-Stokes / Euler", "Boussinesq natural convection"),
        "outputs": "field", "relative_cost": 3,
        "implementation": "pinneapple_simulation.numerical_solvers.external_flow",
        "description": "finite-volume CFD on an OpenFOAM case (snappyHexMesh, simpleFoam); the field solver",
    },
    "calculix": {
        "equations": ("linear elasticity", "nonlinear elasticity / plasticity"),
        "outputs": "field", "relative_cost": 3,
        "implementation": "pinneapple_simulation.external_solvers.calculix",
        "description": "FEM solid mechanics through the CalculiX bridge (contact, preload, eigenfrequencies)",
    },
    "lbm": {
        "equations": ("incompressible Navier-Stokes", "Stokes equations", "advection-diffusion"),
        "outputs": "field", "relative_cost": 2,
        "implementation": "pinneapple_simulation.numerical_solvers.lbm",
        "description": "lattice Boltzmann: incompressible flow without a pressure Poisson solve",
    },
    "fem": {
        "equations": ("heat equation (constant k)", "pure diffusion", "advection-diffusion", "linear elasticity"),
        "outputs": "field", "relative_cost": 2,
        "implementation": "pinneapple_physics.solving",
        "description": "the library's own PDE solvers (finite differences/volumes on the problem's own domain)",
    },
    "closed_form": {
        "equations": ("Hagen-Poiseuille / laminar correlations", "smooth-pipe friction correlations (Blasius, "
                      "Prandtl-Karman)", "Colebrook-White correlation", "lumped thermal model",
                      "thin airfoil / vortex lattice", "Stokes equations"),
        "outputs": "kpi", "relative_cost": 1,
        "implementation": "pinneapple_physics.closed_form",
        "description": "a correlation or an analytic solution: one number, no field",
    },
}

TURBULENCE_MODELS: dict[str, dict[str, Any]] = {
    "laminar": {
        "assumption": "laminar", "relative_cost": 1,
        "implementation": "pinneapple_simulation.numerical_solvers.external_flow",
        "description": "no turbulence model: the laminar equations, valid below transition",
    },
    "kOmegaSST": {
        "assumption": "fully_turbulent", "relative_cost": 2,
        "implementation": "pinneapple_simulation.numerical_solvers.external_flow",
        "description": "RANS with k-omega SST (the repository's OpenFOAM default, with wall functions)",
    },
    "kEpsilon": {
        "assumption": "fully_turbulent", "relative_cost": 2,
        "implementation": "pinneapple_simulation.numerical_solvers.free_surface",
        "description": "RANS with k-epsilon: free shear and far-field flow, weaker at walls",
    },
    "LES": {
        "assumption": "fully_turbulent", "relative_cost": 3,
        "implementation": None,
        "description": "large eddy simulation: resolves the unsteady eddies, needs a wall-resolved mesh",
    },
    "none": {
        "assumption": None, "relative_cost": 1, "implementation": None,
        "description": "no turbulence model: no flow field is solved (a correlation answered, or the case is not a flow)",
    },
}

MESH_STRATEGIES: dict[str, dict[str, Any]] = {
    "wall_resolved": {
        "y_plus": "y+ <= 1", "relative_cost": 3,
        "implementation": "pinneapple_simulation.numerical_solvers.external_flow",
        "description": "wall-resolved hexahedral mesh: the viscous sublayer is meshed",
    },
    "wall_function": {
        "y_plus": "30 <= y+ <= 300", "relative_cost": 2,
        "implementation": "pinneapple_simulation.numerical_solvers.external_flow",
        "description": "hexahedral mesh with the first cell in the logarithmic layer, wall functions on the wall",
    },
    "body_fitted_wall_resolved": {
        "y_plus": "y+ <= 1", "relative_cost": 3,
        "implementation": "pinneapple_simulation.numerical_solvers.external_flow",
        "description": "body-fitted unstructured mesh (snappyHexMesh) with a resolved wall",
    },
    "no_wall_model": {
        "y_plus": None, "relative_cost": 2,
        "implementation": "pinneapple_simulation.external_solvers.calculix",
        "description": "no wall treatment: nothing is meshed (a correlation answered), or the case has no wall shear",
    },
}

#: The convergence evidence every mesh decision carries (Roache 1994; the library's own implementation).
_GCI = ("three-grid grid convergence study (GCI, Roache 1994) on the quantity of interest: "
        "pinneapple_analysis.verification.richardson_extrapolate")


def _equation_mechanisms(eq: str) -> set[str]:
    return set(EQUATIONS[eq][1]) if eq in EQUATIONS else set()


def _violation(p: Mapping[str, Any], eq: str) -> str:
    """Why ``eq``'s assumptions are violated in this case, in words that name the numbers."""
    st = (p.get("equation_status") or {}).get(eq) or {}
    for name, status, ev in st.get("assumptions", ()):
        if status == VIOLATED:
            return f"its assumption {name} is violated here ({'; '.join(ev)})"
    return "its assumptions are violated here"


def _flow_family(p: Mapping[str, Any]) -> bool:
    return p.get("case_family") == "fluid"


# -- shared machinery: constraints from the graph, rules that read it ------------------------------
def _constraints():
    """The constraint objects, resolved lazily so importing this module does not import the decision layer."""
    from pinneapple_decision.constraints import Constraint

    def _simulator(info, state, choice):
        p = state.problem
        opt = SIMULATORS[info.name]
        fam = p.get("case_family")
        if not fam:
            return "the case's physics family is unknown, so no solver can be matched to its equations"
        eqs = [e for e in opt["equations"] if fam in equation_family(e)]
        if not eqs:
            return f"it solves {', '.join(opt['equations'])}, none of which is a {fam} equation"
        good = [e for e in eqs if (p.get("equation_status", {}).get(e) or {}).get("status") != VIOLATED]
        if not good:
            return "; ".join(f"{e}: {_violation(p, e)}" for e in eqs)
        required = set(p.get("mechanism_gaps") or ())
        covered: set[str] = set()
        for e in good:
            covered |= _equation_mechanisms(e)
        if required - covered:
            return (f"none of its equations for a {fam} case represents {', '.join(sorted(required - covered))}, "
                    f"which the case's regime requires")
        if p.get("simulator") == "closed_form" and info.name != "closed_form":
            return "the simulator decision already answered this case with a correlation, so no field is solved"
        if opt["outputs"] == "kpi" and p.get("target_kind") == "field":
            return (f"it returns a scalar, and the case asks for the field {p.get('fields') or ''}".strip())
        return None

    def _turbulence(info, state, choice):
        p = state.problem
        opt = TURBULENCE_MODELS[info.name]
        name = opt["assumption"]
        if name is None:
            if _flow_family(p) and p.get("simulator") != "closed_form":
                return "the case is a flow solved as a field: some turbulence model or the laminar equations has to be chosen"
            return None
        if not _flow_family(p):
            return f"the case is not a flow ({p.get('case_family') or 'unknown family'}): it has no turbulence"
        if p.get("simulator") == "closed_form":
            return "the simulator decision answered this case with a correlation, which carries no turbulence model"
        status = (p.get("assumption_status") or {}).get(name, UNKNOWN)
        if info.name == "laminar":
            if status == VIOLATED:
                return (f"its assumption {name} is violated here ({_evidence(p, name)}); the case is in "
                        f"{', '.join(p.get('gap_phenomena') or p.get('active_phenomena') or ['turbulence'])}, "
                        "which needs turbulent transport")
            return None
        if "Re" not in (p.get("features") or {}):
            return "the case gives no Reynolds number, so no turbulence model can be justified for it"
        if not p.get("required_mechanisms"):
            return (f"the graph triggers no phenomenon that requires turbulent transport for this case "
                    f"(laminar assumption: {_evidence(p, 'laminar')})")
        if status == VIOLATED:
            return f"its assumption {name} is violated here ({_evidence(p, name)})"
        return None

    def _mesh(info, state, choice):
        p = state.problem
        flow = _flow_family(p)
        if p.get("simulator") == "closed_form":
            if info.name == "no_wall_model":
                return None
            return "the simulator decision answered this case with a correlation: no field is meshed"
        if info.name == "no_wall_model":
            if flow:
                return "the case is a flow solved as a field: the wall shear has to be resolved or modelled, not ignored"
            return None
        if not flow:
            return f"there is no wall shear in a {p.get('case_family') or 'non-flow'} case, so no wall treatment"
        if info.name == "body_fitted_wall_resolved" and p.get("geometry_complexity") == "simple":
            return f"the geometry is simple ({p.get('geometry')!r}): a body-fitted mesh buys nothing over a hexahedral one"
        if info.name == "wall_function" and p.get("turbulence_model") == "LES":
            return "the chosen turbulence model is LES, which resolves the sublayer: wall functions are not admissible"
        return None

    return {"simulator": Constraint("case_equations", _simulator),
            "turbulence_model": Constraint("case_regime", _turbulence),
            "mesh_resolution": Constraint("case_wall_treatment", _mesh)}


def _evidence(p: Mapping[str, Any], assumption: str) -> str:
    """The evidence line of an assumption as the case checked it (from ``case_facts``' statuses and the graph)."""
    return str((p.get("assumption_evidence") or {}).get(assumption, "no feature of the case checks it"))


def _simulator_rules(state, options: Sequence[str]):
    p = state.problem
    fam = p.get("case_family")
    scores = {o: 0.0 for o in options}
    why = [f"the case's equation family is {fam or 'unknown'}"
           + (f" ({', '.join(p.get('case_equations') or [])})" if p.get("case_equations") else "")]
    for o in options:
        opt = SIMULATORS[o]
        if opt["outputs"] == "kpi" and p.get("target_kind") != "field":
            scores[o] += 3.0
            why.append(f"{o} answers with a scalar, which is what the case asks for -> +3")
        elif o in ("openfoam", "calculix"):
            primary = "fluid" if o == "openfoam" else "solid"
            scores[o] += 2.0 if fam == primary else 1.0
            why.append(f"{o} is the library's {primary} field solver, and this case is {fam or 'of unknown family'} "
                       f"-> {2.0 if fam == primary else 1.0:+}")
        elif o == "lbm":
            scores[o] += 0.5 if fam == "fluid" else 0.0
            why.append("lbm is a field solver too, aimed at low-Mach flow (numerical_solvers/lbm_tunnel.py) -> "
                       f"{0.5 if fam == 'fluid' else 0.0:+}")
        elif o == "fem":
            scores[o] += 1.5 if fam in ("heat", "scalar_transport", "solid") else 0.5
            why.append("the in-house solvers are the cheapest field option and cover this equation -> "
                       f"{1.5 if fam in ('heat', 'scalar_transport', 'solid') else 0.5:+}")
    return scores, why


def _turbulence_rules(state, options: Sequence[str]):
    p = state.problem
    scores = {o: 0.0 for o in options}
    why = []
    turbulent = bool(p.get("mechanism_gaps"))
    solved_as_field = _flow_family(p) and p.get("simulator") != "closed_form"
    for o in options:
        if o == "laminar":
            scores[o] += 4.0 if not turbulent else 0.0
            why.append("the case is below transition: the laminar equations are the faithful model "
                       "(physics_audit.assumptions.laminar) -> +4" if not turbulent else
                       "laminar flow: no turbulent transport is required for this case -> +0")
        elif o == "kOmegaSST":
            scores[o] += 3.0 if turbulent else 0.0
            why.append("k-omega SST is the repository's wall-bounded RANS model (numerical_solvers/external_flow.py, "
                       "cfd_validation/tmr.py) -> +3" if turbulent else "k-omega SST: not needed -> +0")
        elif o == "kEpsilon":
            scores[o] += 1.5 if turbulent else 0.0
            why.append("k-epsilon is suited to free shear and far field, not to the near wall -> +1.5" if turbulent
                       else "k-epsilon: not needed -> +0")
        elif o == "LES":
            re = p.get("reynolds")
            big = re is not None and float(re) >= 1e5 and p.get("time_dependent") is True
            scores[o] += 3.0 if (turbulent and big) else (0.5 if turbulent else 0.0)
            why.append((f"Re = {float(re):.3g} >= 1e5 and the case is transient: LES resolves the unsteady eddies "
                        f"-> +3" if big else
                        "LES would resolve eddies the case does not need resolved at this Re or in a steady case "
                        "-> +0.5") if turbulent else "LES: not needed -> +0")
        else:
            scores[o] += 4.0 if not solved_as_field else 0.0
            why.append("no turbulence model for a case that solves no flow field -> +4" if not solved_as_field
                       else "-> +0")
    return scores, why


def _mesh_rules(state, options: Sequence[str]):
    p = state.problem
    chosen = p.get("turbulence_model")
    no_field = (not _flow_family(p)) or p.get("simulator") == "closed_form"
    scores = {o: 0.0 for o in options}
    why = [f"the turbulence decision chose {chosen or 'nothing'}"
           + (f"; the simulator is {p.get('simulator')}" if p.get("simulator") else "")]
    for o in options:
        if o == "no_wall_model":
            scores[o] += 3.0 if no_field else 0.0
            why.append("no wall model when nothing is meshed -> +3" if no_field else "-> +0")
        elif o == "wall_function":
            scores[o] += 3.0 if chosen in ("kOmegaSST", "kEpsilon") else 0.0
            why.append(f"the chosen model is {chosen}: its wall functions want 30 <= y+ <= 300 -> +3"
                       if chosen in ("kOmegaSST", "kEpsilon") else "-> +0")
        elif o == "wall_resolved":
            scores[o] += 3.0 if chosen == "LES" else (0.0 if no_field else 1.0)
            why.append("LES resolves the sublayer: y+ <= 1 -> +3" if chosen == "LES"
                       else ("a resolved wall is always admissible, at a higher cell count -> +1" if not no_field
                             else "-> +0"))
        else:
            scores[o] += 3.0 if (chosen == "LES" and p.get("geometry_complexity") == "complex") else 0.0
            why.append("body-fitted + resolved wall: the complex geometry and LES both ask for it -> +3"
                       if (chosen == "LES" and p.get("geometry_complexity") == "complex") else "-> +0")
    return scores, why


def _choice_for(question: str, p: Mapping[str, Any], options_missing: bool = False):
    """The :class:`PhysicsChoice` for one question, with the graph constraints attached."""
    from pinneapple_decision.schema import OptionInfo, PhysicsChoice

    cons = _constraints()
    if question == "simulator":
        opts = list(SIMULATORS)
        info = {o: OptionInfo(o, SIMULATORS[o]["description"], SIMULATORS[o]["implementation"],
                             relative_cost=SIMULATORS[o]["relative_cost"]) for o in opts}
        return PhysicsChoice(question, "Which simulator should solve this case?", opts, [cons["simulator"]], info)
    if question == "turbulence_model":
        opts = list(TURBULENCE_MODELS)
        info = {o: OptionInfo(o, TURBULENCE_MODELS[o]["description"], TURBULENCE_MODELS[o]["implementation"],
                             relative_cost=TURBULENCE_MODELS[o]["relative_cost"]) for o in opts}
        return PhysicsChoice(question, "Which turbulence treatment does this case need?", opts,
                             [cons["turbulence_model"]], info)
    if question == "mesh_resolution":
        opts = list(MESH_STRATEGIES)
        info = {o: OptionInfo(o, MESH_STRATEGIES[o]["description"], MESH_STRATEGIES[o]["implementation"],
                             relative_cost=MESH_STRATEGIES[o]["relative_cost"]) for o in opts}
        return PhysicsChoice(question, "Which mesh and wall resolution should the solver use?", opts,
                             [cons["mesh_resolution"]], info)
    raise KeyError(question)


def _model_choice(p: Mapping[str, Any]):
    """The model-family choice, from ``pinneapple_decision.selectors.ModelSelector`` (its catalogue, rules and
    constraints), restricted to the families that fit what the case has: with reference data a surrogate is
    admissible, without it only a physics-informed model can be trained."""
    from pinneapple_decision.selectors import ModelSelector
    from pinneapple_decision.tree import PHYSICS_INFORMED_MODELS, SURROGATE_MODELS

    with_data = p.get("has_reference_data") is True
    options = list(SURROGATE_MODELS if with_data else PHYSICS_INFORMED_MODELS)
    return ModelSelector.choice(options=options), with_data


def _justified(decision, choice, question: str, p: Mapping[str, Any], links: Sequence[str],
               extra_evidence: Sequence[str] = ()) -> JustifiedDecision:
    if decision.choice != question:
        raise ValueError(f"decision {decision.choice!r} is not the {question!r} one")
    scores = decision.diagnostics.get("scores") or {}
    rejected: list[tuple[str, str]] = []
    for opt in choice.options:
        if opt == decision.selected:
            continue
        if opt in decision.excluded:
            rejected.append((opt, f"excluded: {decision.excluded[opt]}"))
        else:
            gap = ""
            if opt in scores and decision.selected in scores:
                gap = f" (score {scores[opt]:.2f} against {scores[decision.selected]:.2f})"
            rejected.append((opt, f"not chosen: {_option_reason(question, opt, p)}{gap}"))
    justification = _sentence(question, decision.selected, p)
    return JustifiedDecision(question=question, options=tuple(choice.options), chosen=decision.selected,
                             justification=justification, graph_nodes=tuple(links),
                             evidence=tuple(list(extra_evidence) + list(decision.rationale)),
                             confidence=float(decision.probability), level=decision.level.value,
                             rejected=tuple(rejected),
                             diagnostics={"backend": decision.backend, "excluded": dict(decision.excluded),
                                          "scores": dict(scores)})


def _option_reason(question: str, option: str, p: Mapping[str, Any]) -> str:
    if question == "simulator":
        return "it is admissible here, and the rules scored it below the winner"
    if question == "turbulence_model":
        return "it is admissible, and the rules scored it below the winner for this regime"
    if question == "mesh_resolution":
        return "it is admissible, and the rules scored it below the winner"
    return "the model rules of pinneapple_decision.recommend_architecture ranked it lower"


def _sentence(question: str, chosen: str, p: Mapping[str, Any]) -> str:
    re_ = p.get("reynolds")
    re_txt = f"Re = {float(re_):.3g}" if re_ is not None else "Re (not given by the case)"
    fam = p.get("case_family") or "unknown family"
    if question == "simulator":
        return (f"the case is a {fam} problem whose equations are {', '.join(p.get('case_equations') or ['unknown'])}, "
                f"and it asks for a {p.get('target_kind') or 'unstated'} answer, so {chosen} is the "
                f"{SIMULATORS[chosen]['outputs']} option whose equations cover it")
    if question == "turbulence_model":
        if chosen == "laminar":
            if re_ is None:
                return ("the case gives no Reynolds number: the laminar equations are the default and the audit "
                        "reports the assumption as UNKNOWN rather than a pass")
            return (f"{re_txt} leaves the case below transition ({_evidence(p, 'laminar')}), so it needs no turbulent "
                    "transport and the laminar equations are the faithful model")
        return (f"{re_txt} puts the case in {', '.join(p.get('gap_phenomena') or ['turbulence'])}, which requires "
                f"{', '.join(p.get('mechanism_gaps') or ['turbulent transport'])}; {chosen} is the model the "
                f"library runs for that ({TURBULENCE_MODELS[chosen]['description']})")
    if question == "mesh_resolution":
        y = MESH_STRATEGIES[chosen]["y_plus"]
        return (f"with {p.get('turbulence_model') or 'no turbulence model'} chosen, the first cell has to sit at "
                f"{y or 'a spacing set by a convergence study'}, and the "
                f"{(p.get('geometry_complexity') or 'unstated')} geometry is meshed accordingly")
    if chosen == "none":
        return "no option survived the case's physics (see the rejections)"
    return (f"the case has {p.get('reference_data_note') or 'no stated set of reference simulations'} and "
            f"{re_txt}; the model rules put {chosen} first among the families that can be trained for it")


def _facts_with_evidence(graph: ProblemGraph) -> dict[str, Any]:
    """``case_facts`` plus the graph's own evidence strings, for the rules' rationale and the report."""
    p = case_facts(graph)
    p["assumption_evidence"] = {n: "; ".join(c.evidence) for n, c in graph.checks.items()}
    return p


def justify_decisions(problem: Any = None, *, graph: ProblemGraph | None = None, decider: Any = None,
                      features: Mapping[str, float] | None = None, preset: str | None = None
                      ) -> list[JustifiedDecision]:
    """The four decisions a study starts with -- simulator, turbulence model, mesh and resolution, model family --
    each justified by the case's graph.

    ``graph`` is the instantiated :class:`ProblemGraph` (built from ``problem`` when not given). ``decider`` is any
    :class:`pinneapple_decision.decider.PhysicsDecider`; the default is the rule backend, so the decisions are
    offline and reproducible. Each decision is taken in the light of the ones before it (the mesh depends on the
    turbulence model chosen), and every option that loses is recorded with the reason it lost.
    """
    from pinneapple_decision.backends import RuleBasedBackend
    from pinneapple_decision.constraints import NoFeasibleOptionError
    from pinneapple_decision.decider import PhysicsDecider
    from pinneapple_decision.schema import DecisionState
    from pinneapple_decision.selectors import ModelSelector

    g = graph if graph is not None else ProblemGraph.from_problem(problem, features=features, preset=preset)
    p = _facts_with_evidence(g)
    rules = {"simulator": _simulator_rules, "turbulence_model": _turbulence_rules,
             "mesh_resolution": _mesh_rules, "model": ModelSelector.rules}
    if decider is None:
        dec = PhysicsDecider(RuleBasedBackend(rules))
    else:
        dec = copy.copy(decider)
        if isinstance(getattr(dec, "backend", None), RuleBasedBackend):
            # a decider keeps the rules it already has; the four questions it has none for get this module's, so a
            # caller can plug in its own scoring without losing the decisions
            dec.backend = RuleBasedBackend({**rules, **decider.backend.rules})
    state = DecisionState(problem=dict(p), facts={"case_graph": {"family": g.family,
                                                                 "equations": list(g.case_equations),
                                                                 "phenomena": [x["phenomenon"] for x in g.phenomena]}})
    out: list[JustifiedDecision] = []

    def ask(question: str, choice, links: Sequence[str], extra_evidence: Sequence[str] = ()) -> JustifiedDecision:
        scores, why = rules[question](state, list(choice.options))
        try:
            decision = dec.decide(state, choice)
        except NoFeasibleOptionError as exc:
            # every option contradicted by the case: say so instead of choosing one anyway
            return JustifiedDecision(question=question, options=tuple(choice.options), chosen="",
                                     justification="no option survives the case's physics: "
                                                   + "; ".join(f"{k}: {v}" for k, v in exc.excluded.items()),
                                     graph_nodes=tuple(links), evidence=tuple(why), confidence=None,
                                     level="none", rejected=tuple(exc.excluded.items()))
        decision.diagnostics["scores"] = scores
        return _justified(decision, choice, question, p, links, extra_evidence)

    links_eq = list(g.case_equations) + [n for eq in g.case_equations for n in _eq_assumptions(g, eq)]
    links_req = list(g.required_mechanisms())
    sim = ask("simulator", _choice_for("simulator", p), links_eq + links_req + list(g.features))
    state.problem["simulator"] = sim.chosen
    out.append(sim)

    links_turb = [n for n in links_req + [x["phenomenon"] for x in g.phenomena]
                  + ["laminar", "fully_turbulent", "Re"] if n in g.nodes]
    turb = ask("turbulence_model", _choice_for("turbulence_model", p), links_turb)
    state.problem["turbulence_model"] = turb.chosen
    out.append(turb)

    links_mesh = [n for n in links_turb + ["turbulent transport (eddy viscosity)", "wall roughness"] if n in g.nodes]
    mesh = ask("mesh_resolution", _choice_for("mesh_resolution", p), links_mesh, extra_evidence=(_GCI,))
    state.problem["mesh_resolution"] = mesh.chosen
    out.append(mesh)

    choice, with_data = _model_choice(p)
    p["reference_data_note"] = ("reference simulations" if with_data else
                                "no reference simulation, which is what the physics-informed families train without")
    model = ask("model", choice, links_turb + links_eq)
    out.append(model)
    return out


def _eq_assumptions(graph: ProblemGraph, eq: str) -> list[str]:
    return [e.dst for e in graph.out(eq, "assumes")]
