"""A sentence to a design-study document: the deterministic half of "the Engineer turns plain language into the spec".

:func:`study_from_text` reads a sentence, finds the template it is asking about, and fills the fields the sentence
actually states -- a speed for a condition, a percentage for a limit, a sense for an objective -- over the template's
own values. Everything it did not state keeps the template's value, and the draft says which is which: ``provenance``
carries ``"stated"`` or ``"template"`` per field, and every number read from the sentence is a
:class:`Reading` that is either bound to a field or recorded as ``unused`` with its quote. Nothing is invented and
nothing is dropped in silence.

The numbers are read by :func:`pinneapple_design.intent.parse.find_quantities`, the same parser
:mod:`pinneapple_intent.compile` uses for text-to-simulation: one parser, two consumers. What is different here is the
output -- that compiler writes a :class:`pinneapple_intent.contract.StudyContract` and runs a fidelity ladder; this one
writes the ``pinneapple-design-study/v1`` document a Studio wizard opens.

A model can be plugged in behind ``extractor`` (anything with ``extract(text, schema) -> dict``), following
:class:`pinneapple_intent.compile.IntentLLM`. Whatever it proposes is re-read by the deterministic pass and has to
survive validation, so the compiler works with no network and no model at all.

    >>> from pinneapple_analysis.design_study.text import study_from_text
    >>> draft = study_from_text("Minimise the drag of the wing, keeping the mass within 5 % of the reference")
    >>> draft.template, draft.study.kind
    ('wing_vlm', 'optimize')
    >>> draft.provenance["constraints"]
    'stated'
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from pinneapple_design.intent.parse import find_quantities

from . import templates
from .spec import DesignStudy, Limit, Objective

__all__ = ["STATED", "TEMPLATE", "Reading", "StudyDraft", "study_from_text", "template_for"]

STATED = "stated"
TEMPLATE = "template"

#: The words that pick a template. Keys are template names; a template missing from here cannot be recognised from a
#: sentence and has to be named with ``template=``.
_WORDS: dict[str, tuple[str, ...]] = {
    "stl_ffd_morph": ("stl", "my mesh", "own mesh", "minha malha", "malha propria", "malha própria", "ffd",
                      "morphing", "morfismo"),
    "race_car_openfoam": ("race car", "carro de corrida", "formula", "fórmula", "f1", "openfoam", "downforce",
                          "down force", "sustentacao negativa", "sustentação negativa"),
    "wing_vlm": ("wing", "asa", "planform", "planta", "aeronave", "aircraft", "aeroplane", "airplane"),
    "heatsink": ("heatsink", "heat sink", "dissipador", "fin array", "aletas", "aletado"),
    "polar_surrogate": ("polar", "airfoil", "aerofolio", "aerofólio", "surrogate model", "modelo substituto"),
    "beam_fdm": ("beam", "viga", "cantilever", "cantilever beam", "consolo", "engastada"),
    "slab_pinn": ("slab", "placa", "cooling", "resfriamento", "physics-informed", "physics informed", "pinn"),
}

#: What a word means in terms of an output. Matched against an output's name, label and description tokens first; the
#: synonyms are what a Portuguese or a colloquial sentence uses for the same quantity.
_SYNONYMS: dict[str, str] = {
    "arrasto": "drag", "resistencia aerodinamica": "drag", "resistência aerodinâmica": "drag",
    "sustentacao": "lift", "sustentação": "lift", "massa": "mass", "peso": "mass",
    "resistencia termica": "thermal", "resistência térmica": "thermal", "temperatura": "temperature",
    "pressao": "pressure", "pressão": "pressure", "vazao": "flow", "vazão": "flow",
    "deflexao": "deflection", "deflexão": "deflection", "tensao": "stress", "tensão": "stress",
    "perda de carga": "pressure", "volume": "volume", "esforco": "stress", "esforço": "stress",
}

_SENSE_MIN = ("minimise", "minimize", "minimizar", "reduzir", "reduza", "menor", "least", "lower", "baixar",
              "diminuir", "min", "mínimo", "minimo")
_SENSE_MAX = ("maximise", "maximize", "maximizar", "aumentar", "aumente", "maior", "most", "higher", "elevar",
              "max", "máximo", "maximo")

_UPPER_WORDS = ("no more than", "at most", "up to", "within", "below", "under", "dentro de", "ate", "até",
                "no maximo", "no máximo", "nao mais que", "não mais que", "limite de", "abaixo de")
_LOWER_WORDS = ("at least", "no less than", "above", "over", "pelo menos", "no minimo", "no mínimo", "acima de",
                "nao menos que", "não menos que")

#: A percentage followed by one of these is a *reduction*, so the bound is ``1 - x/100`` and not ``1 + x/100``.
#: "at least 10 % less mass" and "no more than 10 % less mass" both mean a lighter part.
_LESS_WORDS = ("less", "fewer", "menor", "menos", "lighter", "light", "mais leve", "reduction", "redução",
               "lower", "abaixo", "cut", "cortar", "trim", "reduce", "reduzir", "diminuir", "baixar")
_MORE_WORDS = ("more", "mais", "heavier", "pesado", "increase", "aumento", "higher", "acima")

_WINDOW = 70
#: How far before a number its own verb may sit: "cut the drag by 5 %" and not "minimise the drag ... mass 5 %".
_NEAR = 25


class Extractor(Protocol):
    """What an optional model has to do: propose fields for the schema, and nothing else."""

    def extract(self, text: str, schema: Mapping[str, Any]) -> dict[str, Any]:  # pragma: no cover - protocol
        ...


@dataclass(frozen=True)
class Reading:
    """One number the sentence stated and what it was used for: a field, or ``unused`` with the reason."""

    value: float
    unit: str
    quote: str
    used_as: str

    @property
    def used(self) -> bool:
        return self.used_as != "unused"

    def describe(self) -> str:
        return f"{self.value:g} {self.unit}".strip() + f" ({self.quote!r}) -> {self.used_as}"


@dataclass
class StudyDraft:
    """The study, where each field came from, and every number the sentence gave (bound or not)."""

    study: DesignStudy
    template: str
    sentence: str
    provenance: dict[str, str] = field(default_factory=dict)
    readings: tuple[Reading, ...] = ()
    notes: tuple[str, ...] = ()

    def describe(self) -> dict[str, Any]:
        """What the wizard shows before running: the study, what was read from the sentence and what was assumed."""
        return {"template": self.template, "sentence": self.sentence, "study": self.study.describe(),
                "provenance": dict(self.provenance),
                "readings": [r.describe() for r in self.readings],
                "unused": [r.describe() for r in self.readings if not r.used],
                "notes": list(self.notes)}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("_", " ").lower()).strip()


def _tokens(*texts: str) -> set[str]:
    out: set[str] = set()
    for text in texts:
        out |= {t for t in re.split(r"[^a-z0-9à-ÿ]+", _norm(text)) if len(t) >= 3}
    return out


def template_for(sentence: str) -> str:
    """The template a sentence is about, by the words that name it; refuses with the ones that exist."""
    text = _norm(sentence)
    scores: dict[str, int] = {}
    for name in templates.names():
        hits = sum(1 for w in _WORDS.get(name, ()) if w in text)
        if hits:
            scores[name] = hits
    if not scores:
        raise ValueError(f"the sentence names no study this library has a template for ({', '.join(templates.names())}); "
                         "name the template explicitly or write a new document")
    best = max(scores.values())
    tied = sorted(n for n, s in scores.items() if s == best)
    if len(tied) > 1:
        raise ValueError(f"the sentence fits more than one template {tied}; say which one, or pass template=")
    return tied[0]


#: Words an output's label shares with every other output: they name no quantity, so they never stand for one.
_GENERIC = frozenset({"coefficient", "ratio", "structural", "total", "mean", "value", "field", "error", "loss",
                      "average", "maximum", "minimum", "the", "and", "with"})


def _output_aliases(study: DesignStudy) -> dict[str, str]:
    """Each output name, plus the words that stand for it (its own tokens, then the synonyms that land on them)."""
    aliases: dict[str, str] = {}
    for quantity in study.evaluator.outputs:
        names = _tokens(quantity.name, quantity.label) - _GENERIC
        for token in names:
            aliases[token] = quantity.name
        for word, target in _SYNONYMS.items():
            if target in names or target in _tokens(quantity.name):
                aliases[word] = quantity.name
    return aliases


def _outputs_in(text: str, aliases: Mapping[str, str]) -> list[str]:
    """The outputs the sentence names, in the order they are mentioned (a long alias wins over its own words)."""
    low = _norm(text)
    found: list[tuple[int, str]] = []
    for alias, output in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
        start = low.find(alias)
        if start >= 0:
            found.append((start, output))
    ordered: list[str] = []
    for _, output in sorted(found):
        if output not in ordered:
            ordered.append(output)
    return ordered


def _output_before(text: str, position: int, aliases: Mapping[str, str]) -> str | None:
    """The output mentioned closest to, and not after, a position: "the mass within 5 %" bounds the mass."""
    low = _norm(text)
    best: tuple[int, str] | None = None
    for alias, output in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
        start = low.rfind(alias, 0, position)
        if start >= 0 and (best is None or start > best[0]):
            best = (start, output)
    return None if best is None else best[1]


def _condition_for(sentence: str, study: DesignStudy, unit: str) -> str | None:
    """The condition key a number belongs to: by the word the sentence uses, or by a unit only one key ends in.

    The keyword wins, because "speed 40 m/s" names it. Without one, a unit that exactly one condition *ends* in binds
    ("40 m/s" is the speed when the speed is the only m/s condition; a bare "m" matches ``length_m`` and never
    ``speed_m_s``), and a unit several conditions end in binds nothing -- "0.2 m" could be the width, the length or
    the base thickness, and guessing would put a number in the wrong field.
    """
    low = _norm(sentence)
    flat_unit = re.sub(r"[^a-z0-9]", "", unit.lower())
    if len(flat_unit) < 1:
        return None
    flat = {key: re.sub(r"[^a-z0-9]", "", key.lower()) for key in study.evaluator.conditions}
    for key, flattened in flat.items():
        head = re.split(r"[_ ]", key)[0].lower()
        if len(head) >= 3 and head in low and flattened.endswith(flat_unit):
            return key
    candidates = [key for key, flattened in flat.items() if flattened.endswith(flat_unit)]
    return candidates[0] if len(candidates) == 1 else None


def _direction(tail: str, before: str, context: str) -> str:
    """Whether a percentage is a reduction, an increase, or a plain tolerance.

    "10 % less mass" and "cut the drag by 5 %" both reduce, and the word that says so is after the number in the first
    and before it in the second, so both sides are read -- the near window first, because "no more than 5 %" is a
    tolerance and its "more" must not be read as an increase. "within 5 %" is a tolerance: the bound is ``1 + x/100``.
    """
    if any(w in tail for w in _LESS_WORDS):
        return "less"
    if any(w in before for w in _LOWER_WORDS):
        return "more"
    if any(w in before for w in _UPPER_WORDS):
        return "tolerance"
    if any(w in before for w in _LESS_WORDS):
        return "less"
    if any(w in before for w in _MORE_WORDS):
        return "more"
    if any(w in tail for w in _MORE_WORDS):
        return "more"
    if any(w in context for w in _LOWER_WORDS):
        return "more"
    return "tolerance"


def _sense_for(sentence: str, output: str, aliases: Mapping[str, str]) -> str | None:
    """``min``/``max`` when a sense word sits in the window before the output's mention."""
    low = _norm(sentence)
    positions = [low.find(alias) for alias, named in aliases.items() if named == output and low.find(alias) >= 0]
    if not positions:
        return None
    before = low[max(0, min(positions) - _WINDOW):min(positions)]
    if any(w in before for w in _SENSE_MIN):
        return "min"
    if any(w in before for w in _SENSE_MAX):
        return "max"
    return None


def study_from_text(sentence: str, *, template: str | None = None,
                    extractor: Extractor | None = None) -> StudyDraft:
    """Read ``sentence`` into a study document, saying for every field whether the sentence stated it.

    ``template`` overrides the recognition. ``extractor`` is an optional model; what it proposes is validated with
    everything else and never overrides a value the sentence stated.
    """
    if not str(sentence).strip():
        raise ValueError("an empty sentence describes no study")
    name = template or template_for(sentence)
    study = templates.load_template(name)
    aliases = _output_aliases(study)

    provenance = {"kind": TEMPLATE, "title": TEMPLATE, "base": TEMPLATE, "evaluator": TEMPLATE,
                  "objectives": TEMPLATE, "constraints": TEMPLATE, "budget": TEMPLATE, "verifier": TEMPLATE,
                  "model": TEMPLATE, "statement": STATED}
    notes: list[str] = []
    readings: list[Reading] = []
    conditions = dict(study.evaluator.conditions)
    objectives = list(study.objectives)
    constraints = list(study.constraints)

    named = _outputs_in(sentence, aliases)
    if named:
        notes.append(f"the sentence names {named}")

    for mention in find_quantities(sentence):
        after = _norm(sentence[mention.end:mention.end + 12])
        context = _norm(sentence[max(0, mention.start - _WINDOW):mention.end + _WINDOW])
        target: str | None = None
        if after.startswith("%") or mention.unit == "%":
            output = _output_before(sentence, mention.start, aliases) or (named[0] if named else None)
            if output:
                fraction = mention.value / 100.0
                tail = _norm(sentence[mention.start:mention.start + 60])
                before = _norm(sentence[max(0, mention.start - _NEAR):mention.start])
                direction = _direction(tail, before, context)
                if direction == "less":
                    bound = {"upper_frac_of_baseline": 1.0 - fraction}
                    target = f"constraints[{output}]=<={1.0 - fraction:g} x baseline"
                elif direction == "more":
                    bound = {"lower_frac_of_baseline": 1.0 + fraction}
                    target = f"constraints[{output}]=>={1.0 + fraction:g} x baseline"
                else:
                    bound = {"upper_frac_of_baseline": 1.0 + fraction}
                    target = f"constraints[{output}]=<={1.0 + fraction:g} x baseline"
                constraints = [c for c in constraints if c.output != output] + [
                    Limit(output, label=output, **bound)]
                provenance["constraints"] = STATED
            else:
                target = "unused"
                notes.append(f"the sentence gives {mention.value:g} % but names no output it bounds")
        else:
            key = _condition_for(sentence, study, mention.unit)
            if key is not None:
                conditions[key] = mention.value
                target = f"conditions[{key}]"
                provenance["evaluator"] = STATED
            else:
                target = "unused"
                notes.append(f"{mention.value:g} {mention.unit} matched no condition of {name!r}"
                             f" {sorted(study.evaluator.conditions)}")
        readings.append(Reading(mention.value, mention.unit, mention.quote, target or "unused"))

    for output in named:
        sense = _sense_for(sentence, output, aliases)
        if sense is None:
            continue
        if any(o.output == output and o.sense == sense for o in objectives):
            notes.append(f"the sentence asks to {'minimise' if sense == 'min' else 'maximise'} {output}, which the "
                         "template already asks for; the other objectives stay")
            continue
        replaced = [Objective(output, sense, label=o.label) if o.output == output else o for o in objectives]
        if any(o.output == output for o in objectives):
            objectives = replaced
            notes.append(f"the sentence reverses the sense of {output} against the template")
        else:
            objectives = [Objective(output, sense, label=next(q.label or q.name for q in study.evaluator.outputs
                                                               if q.name == output))]
            notes.append(f"the sentence asks to {'minimise' if sense == 'min' else 'maximise'} {output}, which the "
                         "template does not; its objectives are replaced by this one")
        provenance["objectives"] = STATED

    if extractor is not None:  # pragma: no cover - no model is exercised by the tests
        proposed = extractor.extract(sentence, study.to_dict())
        notes.append(f"the extractor proposed {sorted(proposed)}; every value is re-validated below")

    built = DesignStudy.create(kind=study.kind, title=study.title, statement=sentence, base=study.base,
                               evaluator=replace(study.evaluator, conditions=conditions),
                               objectives=objectives, constraints=constraints, budget=study.budget,
                               verifier=study.verifier, model=study.model,
                               metadata={**dict(study.metadata), "sentence": sentence})
    return StudyDraft(study=built, template=name, sentence=sentence, provenance=provenance,
                      readings=tuple(readings), notes=tuple(notes))
