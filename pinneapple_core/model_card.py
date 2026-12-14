"""What a stored model has to be able to say about itself, and what loading one is allowed to do.

A ``.ppx`` file carries a state dict and the recipe to rebuild the model around it. That is enough to *load* a model
and not enough to *trust* one: a file that cannot say what it was trained on, how its inputs were scaled, or what it
was measured against is a number generator with a version string. :class:`ModelCard` is the seven things a card has to
carry, and :func:`missing` is the list of the ones a given file does not.

The second half of the module is the loading policy, and it is the part that matters for safety. Unpickling weights
is already confined (``torch.load(..., weights_only=True)``, so a state dict cannot execute code), but a file also
names the **class to instantiate** and the arguments to instantiate it with, and building whatever a file names is
code execution by another route. :data:`REBUILD_PACKAGES` confines the rebuild to this library's own modules and to
``torch.nn``; anything else is refused by name, with the file untouched and the reason stated.

    from pinneapple_core.model_card import card_from_artifact, missing

    card = card_from_artifact(load("surrogate.ppx"))
    missing(card)          # ('validation',) -- this file says nothing about how good it is
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: The seven things a model card carries. Every one of them answers a question someone asks before using the model:
#: what is it (:attr:`architecture`), what are its numbers (:attr:`weights`), what must be done to the inputs
#: (:attr:`preprocessing`), what shape are they (:attr:`schema`), how was it fitted (:attr:`training`), on what
#: (:attr:`dataset`), and how good is it (:attr:`validation`).
SECTIONS: tuple[str, ...] = ("architecture", "weights", "preprocessing", "schema", "training", "dataset", "validation")

#: The packages a model may be rebuilt from. A file records the class to instantiate, and instantiating whatever a file
#: names is how a downloaded artifact becomes code execution. ``torch.nn`` is here because a plain sequential model is
#: the one thing a card should be able to rebuild without this library's classes being involved at all.
REBUILD_PACKAGES: tuple[str, ...] = ("torch.nn", "pinneapple_core", "pinneapple_neural", "pinneapple_physics",
                                     "pinneapple_simulation", "pinneapple_analysis", "pinneapple_design")

#: What :func:`check` concludes. ``complete`` is the only verdict that says a file can be read without asking anyone.
VERDICTS: tuple[str, ...] = ("complete", "incomplete")


class UnsafeRebuild(RuntimeError):
    """A file names a class outside :data:`REBUILD_PACKAGES`, so rebuilding it would run code the caller never chose."""


@dataclass
class ModelCard:
    """The seven sections, each one optional because a file written by hand may carry only some of them."""

    architecture: dict[str, Any] = field(default_factory=dict)
    weights: dict[str, Any] = field(default_factory=dict)
    preprocessing: dict[str, Any] = field(default_factory=dict)
    schema: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    dataset: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {name: dict(getattr(self, name)) for name in SECTIONS}

    @classmethod
    def from_dict(cls, data: Any) -> ModelCard:
        data = dict(data or {})
        unknown = sorted(set(data) - set(SECTIONS))
        if unknown:
            raise ValueError(f"unknown card section(s) {unknown}; a card carries exactly {list(SECTIONS)}")
        return cls(**{name: dict(data.get(name) or {}) for name in SECTIONS})

    def missing(self) -> tuple[str, ...]:
        """The sections the file does not answer, in the order a reader looks for them."""
        return tuple(name for name in SECTIONS if not getattr(self, name))

    def verdict(self) -> str:
        return "complete" if not self.missing() else "incomplete"

    def check(self) -> dict[str, Any]:
        """The verdict, what is missing, and why each missing section matters — never a bare boolean."""
        lacking = self.missing()
        return {"verdict": self.verdict(), "missing": list(lacking),
                "why": {name: WHY[name] for name in lacking}, "sections": list(SECTIONS)}


#: What a reader cannot do without each section. A card that is missing one is not "less detailed": it cannot be used
#: for the thing that section exists for.
WHY: dict[str, str] = {
    "architecture": "nothing can rebuild the class around the weights, so the file is a blob of tensors",
    "weights": "there is nothing to load",
    "preprocessing": "the inputs cannot be put in the units the model was trained in, so its predictions are for "
                     "different numbers than the caller has",
    "schema": "a caller cannot tell what the inputs and outputs are, in what order, or in what units",
    "training": "the fit cannot be reproduced, so a change in the answer cannot be attributed",
    "dataset": "the model cannot be traced to the data it learned from, so its domain is unknown",
    "validation": "nothing here says how good it is, which means the caller is trusting the architecture's reputation",
}


def _count_parameters(state: Any) -> int:
    try:
        return int(sum(v.numel() for v in state.values() if hasattr(v, "numel")))
    except Exception:
        return 0


def card_from_artifact(artifact: Any) -> ModelCard:
    """The card a stored artifact supports, filled from what the file actually carries.

    Nothing is inferred from the architecture's name and nothing is filled in with a plausible value: a section the
    file does not answer stays empty, and :func:`missing` says so. A card that guessed at its own validation would be
    worse than one that admits it has none.
    """
    build = dict(getattr(artifact, "model_build", None) or {})
    state = getattr(artifact, "model_state", None)
    meta = dict(getattr(artifact, "meta", None) or {})
    config = dict(getattr(artifact, "config", None) or {})
    environment = dict(getattr(artifact, "environment", None) or {})
    provenance = dict(getattr(artifact, "provenance", None) or {})

    card = ModelCard(
        architecture=({"class": build.get("class"), "init_kwargs": build.get("init_kwargs") or {}}
                      if build.get("class") else {}),
        weights=({"tensors": len(state), "parameters": _count_parameters(state),
                  "sha256": meta.get("model_sha256") or ""}
                 if state else {}),
        schema=({"inputs": config.get("inputs"), "outputs": config.get("outputs"),
                 "units": dict(getattr(artifact, "units", None) or {})}
                if config.get("inputs") or getattr(artifact, "units", None) else {}),
        training=({"config": config, "seed": config.get("seed"), "environment": environment}
                  if config else {}),
        dataset=dict(provenance.get("dataset") or {}) or {},
        validation=dict(provenance.get("validation") or {}) or {},
        preprocessing=dict(config.get("preprocessing") or {}) or {},
    )
    del meta
    return card


def missing(card: ModelCard) -> tuple[str, ...]:
    """The sections this card does not answer."""
    return card.missing()


def check(card: ModelCard) -> dict[str, Any]:
    return card.check()


def rebuildable(module_name: str, *, allow: tuple[str, ...] = REBUILD_PACKAGES) -> bool:
    """Whether a class from ``module_name`` may be instantiated on behalf of a file."""
    return any(module_name == package or module_name.startswith(package + ".") for package in allow)


def require_rebuildable(module_name: str, class_name: str, *,
                        allow: tuple[str, ...] = REBUILD_PACKAGES) -> None:
    """Refuse to instantiate a class the policy does not cover, naming it and the packages that would be covered."""
    if not rebuildable(module_name, allow=allow):
        raise UnsafeRebuild(
            f"refusing to rebuild {module_name}:{class_name}: the artifact names a class outside the packages a stored "
            f"model may be rebuilt from ({', '.join(allow)}). Building whatever a file names is code execution by "
            f"another route. Store a class from one of those packages, or pass allow=... deliberately.")
