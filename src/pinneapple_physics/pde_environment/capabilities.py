"""PDE family knowledge base — part of pinneapple_environment.

Maps natural-language problem descriptions and structured answers to known
PDE families, equation kinds, and parameter sets used by ProblemSpec.

Used by pinneapple_problemdesign.DesignAgent to identify PDE kind strings
from user-provided physics descriptions.

The keyword scorer is the first answer and stays the first answer. Only when
it scores nothing at all may a language model name a family, and only a
family this registry already knows is accepted -- see ``_propose_family``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # imported inside the functions that use it, pinneapple_llm is a sibling package
    from pinneapple_llm.assist import LLMAssist


# ---------------------------------------------------------------------------
# PDE family descriptor
# ---------------------------------------------------------------------------

@dataclass
class PDEFamily:
    """Descriptor for a known PDE family.

    Attributes
    ----------
    kind : str
        Canonical kind string accepted by compile_problem and ProblemSpec.
    aliases : list of str
        Alternative names / common descriptions that map to this family.
    description : str
        Human-readable description.
    default_params : dict
        Default parameter values (can be overridden by user).
    coords_hint : list of str
        Suggested coordinate names (e.g. ["x", "t"] for 1D transient).
    fields_hint : list of str
        Suggested field names.
    tags : list of str
        Domain tags for filtering (e.g. "cfd", "heat", "mechanics").
    """
    kind: str
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    default_params: dict[str, Any] = field(default_factory=dict)
    coords_hint: list[str] = field(default_factory=list)
    fields_hint: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, PDEFamily] = {}


def _reg(family: PDEFamily) -> PDEFamily:
    _REGISTRY[family.kind] = family
    for alias in family.aliases:
        _REGISTRY[alias.lower()] = family
    return family


# Heat / diffusion
_reg(PDEFamily(
    kind="heat_equation",
    aliases=["heat", "heat_1d", "diffusion", "heat equation", "thermal diffusion", "parabolic"],
    description="Transient heat (diffusion) equation: u_t = alpha * nabla^2 u",
    default_params={"alpha": 0.01},
    coords_hint=["x", "t"],
    fields_hint=["u"],
    tags=["heat", "diffusion"],
))

# Burgers
_reg(PDEFamily(
    kind="burgers",
    aliases=["burgers_1d", "viscous burgers"],
    description="Viscous Burgers equation: u_t + u * u_x = nu * u_xx",
    default_params={"nu": 0.01},
    coords_hint=["x", "t"],
    fields_hint=["u"],
    tags=["cfd", "nonlinear"],
))

# Inviscid Burgers — genuinely hyperbolic (no diffusion term), so it is kept
# as its own kind rather than aliased into "burgers" with nu defaulted away:
# shock formation and entropy-consistent solutions depend on nu being exactly
# zero, not just small.
_reg(PDEFamily(
    kind="inviscid_burgers",
    aliases=["inviscid burgers", "inviscid_burgers", "burgers inviscid"],
    description="Inviscid Burgers equation: u_t + u * u_x = 0",
    default_params={},
    coords_hint=["x", "t"],
    fields_hint=["u"],
    tags=["cfd", "nonlinear", "hyperbolic"],
))

# Poisson
_reg(PDEFamily(
    kind="poisson",
    aliases=["poisson_2d", "poisson equation", "electrostatics"],
    description="Poisson equation: -nabla^2 u = f",
    default_params={"f": 1.0},
    coords_hint=["x", "y"],
    fields_hint=["u"],
    tags=["elliptic", "heat"],
))

# Laplace
_reg(PDEFamily(
    kind="laplace",
    aliases=["laplace_2d", "laplace equation", "harmonic"],
    description="Laplace equation: nabla^2 u = 0",
    default_params={},
    coords_hint=["x", "y"],
    fields_hint=["u"],
    tags=["elliptic"],
))

# Navier-Stokes
_reg(PDEFamily(
    kind="navier_stokes",
    aliases=[
        "ns", "navier stokes", "incompressible flow", "cfd", "fluid dynamics",
        "navier_stokes_2d", "ns_incompressible_2d",
    ],
    description="Incompressible Navier-Stokes: rho(u_t + u*grad(u)) = -grad(p) + mu*nabla^2 u, div(u)=0",
    default_params={"Re": 100.0, "rho": 1.0, "mu": 0.01},
    coords_hint=["x", "y", "t"],
    fields_hint=["u", "v", "p"],
    tags=["cfd", "fluid"],
))

# Wave equation
_reg(PDEFamily(
    kind="wave",
    aliases=["wave equation", "acoustic", "second order hyperbolic"],
    description="Wave equation: u_tt = c^2 * nabla^2 u",
    default_params={"c": 1.0},
    coords_hint=["x", "t"],
    fields_hint=["u"],
    tags=["wave", "hyperbolic"],
))

# Helmholtz
_reg(PDEFamily(
    kind="helmholtz",
    aliases=["helmholtz equation", "frequency domain wave"],
    description="Helmholtz equation: nabla^2 u + k^2 u = f",
    default_params={"k": 1.0},
    coords_hint=["x", "y"],
    fields_hint=["u"],
    tags=["wave", "elliptic"],
))

# Fisher-KPP — single scalar reaction-diffusion field
_reg(PDEFamily(
    kind="fisher_kpp",
    aliases=["fisher", "fisher-kpp", "fisher kpp", "kpp"],
    description="Fisher-KPP equation: u_t = D * nabla^2 u + r * u * (1 - u)",
    default_params={"D": 0.001, "r": 1.0},
    coords_hint=["x", "t"],
    fields_hint=["u"],
    tags=["diffusion", "biology"],
))

# Gray-Scott / Turing patterns — two coupled activator-inhibitor fields;
# the differential diffusivity Du != Dv (not a single scalar D) is what
# actually produces the patterns, so these need their own two-field kind
# rather than sharing Fisher-KPP's single-field template.
_reg(PDEFamily(
    kind="reaction_diffusion",
    aliases=["reaction diffusion", "gray scott", "gray-scott", "turing", "turing pattern"],
    description=(
        "Gray-Scott reaction-diffusion: "
        "u_t = Du * nabla^2 u - u*v^2 + F*(1-u); "
        "v_t = Dv * nabla^2 v + u*v^2 - (F+k)*v"
    ),
    default_params={"Du": 2e-5, "Dv": 1e-5, "F": 0.04, "k": 0.06},
    coords_hint=["x", "y", "t"],
    fields_hint=["u", "v"],
    tags=["diffusion", "biology"],
))

# Darcy flow
_reg(PDEFamily(
    kind="darcy",
    aliases=["darcy flow", "porous media", "darcy equation"],
    description="Darcy flow: -div(K * grad(p)) = f",
    default_params={"K": 1.0},
    coords_hint=["x", "y"],
    fields_hint=["p"],
    tags=["cfd", "porous"],
))

# Linear elasticity
_reg(PDEFamily(
    kind="linear_elasticity",
    aliases=["elasticity", "solid mechanics", "stress strain", "structural"],
    description="Linear elasticity: div(sigma) + b = 0",
    default_params={"E": 200e9, "nu": 0.3},
    coords_hint=["x", "y"],
    fields_hint=["u", "v"],
    tags=["mechanics", "structural"],
))

# Black-Scholes
_reg(PDEFamily(
    kind="black_scholes",
    aliases=["black scholes", "option pricing", "finance pde"],
    description="Black-Scholes PDE for option pricing",
    default_params={"r": 0.05, "sigma": 0.2},
    coords_hint=["S", "t"],
    fields_hint=["V"],
    tags=["finance"],
))

# SIR
_reg(PDEFamily(
    kind="sir",
    aliases=["sir model", "epidemiology", "epidemic"],
    description="SIR epidemiological ODE system",
    default_params={"beta": 0.3, "gamma": 0.1},
    coords_hint=["t"],
    fields_hint=["S", "I", "R"],
    tags=["biology", "ode"],
))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_pde_families() -> list[str]:
    """Return sorted list of canonical PDE kind strings."""
    return sorted({f.kind for f in _REGISTRY.values()})


def get_pde_family(kind_or_alias: str) -> PDEFamily | None:
    """Look up a PDEFamily by kind string or alias (case-insensitive)."""
    key = kind_or_alias.strip().lower()
    return _REGISTRY.get(key) or _REGISTRY.get(kind_or_alias)


def identify_pde(description: str, llm: LLMAssist | None = None) -> list[tuple[str, float]]:
    """Score known PDE families against a free-text description.

    Returns a ranked list of (kind, score) tuples, highest score first.
    Score is a simple keyword overlap count — good enough for guided elicitation.

    ``llm`` is consulted only when the scorer matched nothing (it then answers
    from this registry, see :func:`_propose_family`) and the single entry it
    contributes carries the model's own confidence in [0, 1] as its score --
    a different scale from the keyword count, which is why
    :func:`suggest_problem_spec` marks where its answer came from.
    """
    ranked = _score_families(description)
    if ranked or llm is None:
        return ranked

    proposal = _propose_family(description, llm)
    if proposal is None:
        return []
    return [(proposal["kind"], proposal["confidence"])]


def _score_families(description: str) -> list[tuple[str, float]]:
    """The keyword scorer, unchanged: what :func:`identify_pde` used to be."""
    desc_lower = description.lower()
    scores: dict[str, float] = {}
    for _kind, family in _REGISTRY.items():
        score = 0.0
        for alias in [family.kind] + family.aliases:
            if alias.lower() in desc_lower:
                score += 2.0
        for tag in family.tags:
            if tag in desc_lower:
                score += 1.0
        for word in family.description.lower().split():
            if len(word) > 4 and word in desc_lower:
                score += 0.5
        if score > 0:
            scores[family.kind] = max(scores.get(family.kind, 0.0), score)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def _propose_family(description: str, llm: LLMAssist) -> dict[str, Any] | None:
    """Ask the model which family a description is, and keep the answer only if
    this registry agrees.

    The model may only choose among kinds :func:`list_pde_families` returns and
    may only name fields and coordinates that family already declares; a family
    the registry does not know, or hints it does not own, refuse the whole
    proposal. Its parameters are NOT taken: a coefficient invented by the model
    has nothing here to check it against, while the family's ``default_params``
    are the values :func:`suggest_problem_spec` promises today. ``None`` means
    "nothing usable", and the caller keeps its own fallback.
    """
    from pinneapple_llm.assist import ProposalSchema, SchemaField, propose_and_check

    schema = ProposalSchema([
        SchemaField("kind", "str", required=True),
        SchemaField("fields", "list"),
        SchemaField("coords", "list"),
        SchemaField("confidence", "float", lo=0.0, hi=1.0, required=True),
    ])

    def known_family(values: dict[str, Any]) -> str | None:
        if get_pde_family(str(values.get("kind", ""))) is None:
            return (f"'{values.get('kind')}' is not a family this registry knows; one of "
                    + ", ".join(list_pde_families()))
        return None

    def own_hints(values: dict[str, Any]) -> list[str] | str | None:
        family = get_pde_family(str(values.get("kind", "")))
        if family is None:
            return None                                   # already reported by known_family
        problems = []
        for key, allowed in (("fields", family.fields_hint), ("coords", family.coords_hint)):
            unknown = [v for v in values.get(key, []) if v not in allowed]
            if unknown:
                problems.append(f"{key} {unknown} are not {family.kind}'s own ({allowed})")
        return problems

    menu = "\n".join(f"- {kind}: {fam.description}" for kind in list_pde_families()
                     if (fam := get_pde_family(kind)) is not None)
    prompt = (f"A user described a physics problem:\n\n{description}\n\n"
              "Pick the one family from this registry that governs it:\n"
              f"{menu}\n\n"
              'Answer as JSON: {"kind": <family>, "confidence": <0..1>, '
              '"fields": [...], "coords": [...]}')

    proposal = propose_and_check(
        llm, prompt, schema, [known_family, own_hints],
        system="You map a physics problem description onto one PDE family from a fixed registry. "
               "Answer with JSON only.",
        module="pinneapple_physics.pde_environment.capabilities",
    )
    if not proposal.accepted:
        return None

    family = get_pde_family(str(proposal.values["kind"]))
    if family is None:                                    # refused above; kept for the type checker
        return None
    return {
        "kind": family.kind,
        "fields": list(proposal.values.get("fields") or family.fields_hint) or ["u"],
        "coords": list(proposal.values.get("coords") or family.coords_hint) or ["x"],
        "default_params": dict(family.default_params),
        "tags": list(family.tags),
        "confidence": float(proposal.values["confidence"]),
    }


def suggest_problem_spec(description: str, llm: LLMAssist | None = None) -> dict[str, Any]:
    """Given a free-text description, suggest ProblemSpec constructor arguments.

    Returns a dict with:
      - 'kind': canonical PDE kind string
      - 'fields': suggested field names
      - 'coords': suggested coordinate names
      - 'default_params': default parameter dict
      - 'tags': domain tags
      - 'confidence': match score
      - 'source': only when ``llm`` was given -- "keywords" when a family scored,
        "llm" when the model's proposal survived :func:`_propose_family`, and
        "default" when neither answered and these are the fallback values.

    The keyword answer is never re-asked of the model: ``llm`` only replaces the
    "custom" fallback, so a description that already matched returns exactly
    what it returned before.
    """
    ranked = identify_pde(description)
    if not ranked:
        proposal = _propose_family(description, llm) if llm is not None else None
        if proposal is not None:
            return {**proposal, "source": "llm"}
        custom = {
            "kind": "custom",
            "fields": ["u"],
            "coords": ["x", "t"],
            "default_params": {},
            "tags": [],
            "confidence": 0.0,
        }
        return {**custom, "source": "default"} if llm is not None else custom

    best_kind, best_score = ranked[0]
    family = get_pde_family(best_kind)
    assert family is not None

    suggestion = {
        "kind": family.kind,
        "fields": list(family.fields_hint) or ["u"],
        "coords": list(family.coords_hint) or ["x"],
        "default_params": dict(family.default_params),
        "tags": list(family.tags),
        "confidence": best_score,
    }
    return {**suggestion, "source": "keywords"} if llm is not None else suggestion


__all__ = [
    "PDEFamily",
    "list_pde_families",
    "get_pde_family",
    "identify_pde",
    "suggest_problem_spec",
]
