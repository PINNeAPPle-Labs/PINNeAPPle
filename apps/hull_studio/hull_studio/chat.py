"""The conversation that builds a hull case: the Studio asks for what it is missing, in the order it is needed, and
answers with the plan it would run -- not with a form.

The point of doing this in a conversation rather than in a form is that the person arrives with a sentence ("quero
saber a resistência de um casco de 3 m a Fr 0,27, e quero ver a onda") and not with four numbers and a mesh level.
So the reader below takes whatever the sentence contains, fills what it can, and asks for the smallest thing that is
still missing. Every answer repeats back what was understood, so a wrong parse is visible in the next turn instead of
in a result.

It is a deterministic reader (labels, units and keywords, in Portuguese and English) plus, when it is available, a
local LLM used only to pull numbers out of prose -- never to decide the case. The slots it produces are the same ones
:func:`pinneapple_autolab.domains.ship.design` takes, so what the conversation collects is exactly what a run needs.

    s = Session()
    turn = reply(s, "resistência de um casco Wigley a Fr 0.3, quero ver a onda")
    turn["reply"], turn["missing"], turn["ready"]
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pinneapple_autolab.domains.ship import BASELINE, MODEL_LENGTH, VARIABLES, WIGLEY
from pinneapple_simulation.naval.hull_form import HullForm

__all__ = ["Session", "reply", "read_message", "plan_text", "PRESETS", "ROUTES", "LEVELS"]

PRESETS = {"wigley": WIGLEY, "baseline": BASELINE}
ROUTES = ("both", "reference", "screening")
LEVELS = ("quick", "standard")
MESHES_FOR = {"reference": {"quick": "L0", "standard": "campaign"}, "screening": {"quick": "L0", "standard": "L1"}}

_LABELS = {"lb": "L_B", "l/b": "L_B", "b/t": "B_T", "bt": "B_T", "cb": "cb", "fr": "Fr", "froude": "Fr"}

_PT_HINTS = ("não", "nao", "casco", "onda", "rápido", "rapido", "quero", "velocidade", "corpo duplo", "ambos",
             "obrigado", "sim", "resistência", "resistencia", "malha", "que tal")


@dataclass
class Session:
    """The slots the conversation has filled. ``messages`` is the transcript, kept for the client and for the LLM."""
    slots: dict[str, Any] = field(default_factory=dict)
    messages: list[dict[str, str]] = field(default_factory=list)
    preset: str | None = None                      # a named reference case, exempt from the family's bounds

    @property
    def missing(self) -> list[str]:
        need = [v.name for v in VARIABLES if v.name not in self.slots]
        need += [k for k in ("route", "level") if k not in self.slots]
        return need

    @property
    def ready(self) -> bool:
        return not self.missing

    def design(self) -> tuple[HullForm, float]:
        """``(hull, speed)`` of the slots -- what the run will use. Raises when a slot is missing."""
        if self.missing:
            raise ValueError(f"missing {self.missing}")
        s = self.slots
        hull = HullForm(L=MODEL_LENGTH, L_B=s["L_B"], B_T=s["B_T"], cb=s["cb"])
        return hull, hull.speed_for_froude(s["Fr"])


def _num(text: str) -> float | None:
    m = re.search(r"[-+]?\d+(?:[.,]\d+)?", text)
    return None if m is None else float(m.group(0).replace(",", "."))


def read_message(text: str) -> dict[str, Any]:
    """What one message says, as slots: the labelled numbers, a Froude number said plainly, the preset, the route and
    how much of the mesh the person wants."""
    t = " " + text.lower().replace("_", " ") + " "
    out: dict[str, Any] = {}
    typed: list[str] = []
    for lab, key in _LABELS.items():
        m = re.search(rf"(?<![\w/]){re.escape(lab)}\s*(?:=|:|de|of)?\s*([-+]?\d+(?:[.,]\d+)?)", t)
        if m is not None:
            out[key] = float(m.group(1).replace(",", "."))
            typed.append(key)
    if "Fr" not in out:
        m = re.search(r"(?:froude|fr)\D{0,12}(\d+(?:[.,]\d+)?)", t)
        if m is not None:
            out["Fr"] = float(m.group(1).replace(",", "."))
            typed.append("Fr")
    for name, preset in PRESETS.items():
        if name in t:
            out.setdefault("preset", name)
            for k, v in preset.items():
                out.setdefault(k, float(v))
    if re.search(r"\b(ambos|both|os dois|tudo|as duas)\b", t):
        out["route"] = "both"
    elif re.search(r"\b(vof|interfoam|livre|free surface|onda|wave|refer[eê]ncia|reference)\b", t):
        out["route"] = "reference"
    elif re.search(r"\b(corpo duplo|double body|double-body|triagem|screening|r[aá]pido|steady)\b", t):
        out["route"] = "screening"
    if re.search(r"\b(r[aá]pid[ao]s?|quick|coarse|grosseir[ao])", t):
        out["level"] = "quick"
    elif re.search(r"\b(padr[aã]o|standard|fin[ao]|fine|detalhad[ao])", t):
        out["level"] = "standard"
    out["_typed"] = sorted(set(typed))
    return out


def _validate(slots: dict[str, Any], preset: str | None = None, typed: Sequence[str] = ()) -> list[str]:
    """The numbers against the family's bounds; the conversation says what is wrong instead of failing at the run.

    A named preset is exempt *for the values the preset brought*: the Wigley corner is deliberately outside the design
    space (it is the case with published numbers, not a design point), so holding it to the bounds would make the
    validation case unusable. A number the person typed is never exempt -- "Wigley L/B 40" is a contradiction, and it
    is said so rather than quietly resolved."""
    bad = []
    free = (set(PRESETS[preset]) - set(typed)) if preset in PRESETS else set()
    for v in VARIABLES:
        if v.name in slots and v.name not in free and not v.lower <= float(slots[v.name]) <= v.upper:
            bad.append(f"{v.name} = {slots[v.name]:g} is outside [{v.lower:g}, {v.upper:g}]")
    if "Fr" in slots and not 0.05 <= float(slots["Fr"]) <= 0.45:
        bad.append(f"Fr = {slots['Fr']:g} is outside 0.05-0.45, where this hull family is meant to be used")
    return bad


def plan_text(slots: dict[str, Any], pt: bool = False) -> str:
    """The card the conversation shows when it has everything: what will be built, on which mesh, and how long."""
    d = Session(slots=dict(slots))
    hull, speed = d.design()
    ref_mesh, scr_mesh = MESHES_FOR["reference"][slots["level"]], MESHES_FOR["screening"][slots["level"]]
    runs = []
    if slots["route"] in ("both", "reference"):
        runs.append(f"reference VOF case on mesh {ref_mesh}: hours, and it is the one the parecer is written on")
    if slots["route"] in ("both", "screening"):
        runs.append(f"double-body screening case on mesh {scr_mesh}: minutes")
    head = (f"Casco L/B {hull.L_B:g}, B/T {hull.B_T:g}, Cb {hull.cb:.3f}; U = {speed:.3f} m/s "
            f"(Fr {slots['Fr']:g}) em L = {hull.L:g} m; Re = {hull.reynolds(speed):.2e}.")
    if pt:
        head = (f"Casco L/B {hull.L_B:g}, B/T {hull.B_T:g}, Cb {hull.cb:.3f}; U = {speed:.3f} m/s "
                f"(Fr {slots['Fr']:g}) em L = {hull.L:g} m; Re = {hull.reynolds(speed):.2e}.")
        runs = [r.replace("reference VOF case", "caso VOF de referência").replace("double-body screening case",
                                                                                "caso de corpo duplo") for r in runs]
        return head + "\n\n" + "\n".join(f"• {r}" for r in runs) + "\n\nRodo, e devolvo a pressão, o atrito, o padrão de " \
               "ondas e o parecer do VeriPhysics. Quer que eu execute?"
    return head + "\n\n" + "\n".join(f"* {r}" for r in runs) + "\n\nI run it, then return the pressure, the friction, " \
           "the wave pattern and the VeriPhysics parecer. Shall I run it?"


_ASK = {
    "hull": ("Com qual casco começamos? Posso usar a família paramétrica (L/B, B/T e Cb) ou os dois casos de "
             "referência: o Wigley (L/B 10, B/T 1.6, Cb 4/9) e o baseline (6.5 / 3.0 / 0.55).",
             "Which hull do we start from? The parametric family (L/B, B/T, Cb) or a reference case: the Wigley "
             "(L/B 10, B/T 1.6, Cb 4/9) or the baseline (6.5 / 3.0 / 0.55)."),
    "Fr": ("Em que velocidade? Me dê o número de Froude (tipo Fr 0,27) ou a velocidade em m/s para o modelo de 3 m.",
           "At what speed? Give me the Froude number (say Fr 0.27) or the speed in m/s on the 3 m model."),
    "route": ("Que caminho: a referência VOF (resolve a onda, leva horas) ou o corpo duplo (minutos, sem onda)? "
              "Posso rodar os dois.",
              "Which route: the VOF reference (resolves the wave, takes hours) or the double body (minutes, no wave)? "
              "I can run both."),
    "level": ("Quanto de malha: rápida (alguns minutos) ou padrão?",
              "How much mesh: quick (a few minutes) or standard?"),
}


def reply(session: Session, message: str) -> dict[str, Any]:
    """Read ``message`` into the session and answer with the next thing needed -- or with the plan, when complete."""
    session.messages.append({"role": "user", "content": message})
    pt = any(h in " " + message.lower() + " " for h in _PT_HINTS)
    said = read_message(message)
    typed = said.pop("_typed", [])
    if said.get("preset"):
        session.preset = said["preset"]
    session.slots.update({k: v for k, v in said.items() if k != "preset"})

    bad = _validate(session.slots, session.preset, typed)
    if bad:
        for v in VARIABLES:                        # a number out of bounds is dropped and asked again
            if any(v.name in b for b in bad):
                session.slots.pop(v.name, None)
        text = ("; ".join(bad) if pt else "; ".join(bad)) + ("\n\n" + _ASK["Fr"][0] if pt else "\n\n" + _ASK["Fr"][1])
        session.messages.append({"role": "assistant", "content": text})
        return {"reply": text, "slots": session.slots, "missing": session.missing, "ready": False, "plan": ""}

    missing = session.missing
    if not missing:
        text = plan_text(session.slots, pt=pt)
        session.messages.append({"role": "assistant", "content": text})
        return {"reply": text, "slots": session.slots, "missing": [], "ready": True, "plan": text}

    known = [v.name for v in VARIABLES if v.name in session.slots]
    key = (missing[0] if any(v.name in missing for v in VARIABLES) else missing[0])
    if key == "hull" or (key in {v.name for v in VARIABLES} and not known):
        have = [v.name for v in VARIABLES if v.name in session.slots]
        head_pt = (f"Entendi: {', '.join(f'{k} {session.slots[k]:g}' for k in have)}." if have else
                   "Vamos montar o caso.")
        head_en = (f"Got it: {', '.join(f'{k} {session.slots[k]:g}' for k in have)}." if have else
                   "Let us build the case.")
        ask_pt, ask_en = _ASK["hull"]
        text = (f"{head_pt}\n\n{ask_pt}" if pt else f"{head_en}\n\n{ask_en}")
    else:
        ask_pt, ask_en = _ASK.get(key, _ASK["hull"])
        text = ask_pt if pt else ask_en
    session.messages.append({"role": "assistant", "content": text})
    return {"reply": text, "slots": session.slots, "missing": session.missing, "ready": False, "plan": ""}


def estimate_minutes(slots: dict[str, Any]) -> dict[str, float]:
    """A rough budget for the plan, in minutes, from the mesh level and the route."""
    hull, speed = Session(slots=dict(slots)).design()
    out = {}
    if slots["route"] in ("both", "reference"):
        cells = {"quick": 40_000, "standard": 105_000}[slots["level"]]
        out["reference"] = round(1.2 * cells / 1000 + 15 * math.sqrt(hull.froude(speed) / 0.27), 1)
    if slots["route"] in ("both", "screening"):
        out["screening"] = {"quick": 4.0, "standard": 9.0}[slots["level"]]
    return out
