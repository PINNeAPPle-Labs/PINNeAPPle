"""Requirements in, a built and gated part out -- the model proposes, PINNeAPPle checks.

    >>> from pinneapple_llm import LLMAssist
    >>> import json
    >>> answer = {"parameters": {"od": 60, "id": 50, "l": 200},
    ...           "part": {"op": "tube", "outer_diameter": "od", "inner_diameter": "id", "height": "l"},
    ...           "constraints": ["bbox_z <= 250"]}
    >>> llm = LLMAssist(call=lambda prompt, system: json.dumps(answer))
    >>> result = generate_part("a pipe 200 mm long, 60 mm outside and 50 mm inside", llm=llm)
    >>> result.status
    'approved'

The loop is the point of the module. A first answer is *proposed*; it is validated against the IR
(:mod:`~pinneapple_design.generative.ir`), built by the kernel (:mod:`~pinneapple_design.generative.compile`) and
gated (:mod:`~pinneapple_design.generative.gate`). If any of those three refuses it, the refusal -- the exact
problems, or the kernel's message, or the failed checks with their measured numbers -- goes back to the model as a
repair request, up to ``max_repair_attempts`` times. Nothing is ever returned as generated without an approved
verdict from the gate, and every attempt is kept in the result so a reader can see what was refused and why.

The model is any :class:`pinneapple_llm.LLMAssist`: a hosted provider, a local Ollama model, or -- for the tests,
and for replaying a known exchange -- a function. The default provider is Anthropic's API, whose ``base_url`` may
point anywhere that speaks it, including an Anthropic-compatible gateway::

    generate_part(requirements, base_url="https://api.infinitemodel.app", model="claude-opus-5-5")

Variants come after approval and cost no model call: :func:`~pinneapple_design.generative.variants.sample_variants`
moves the declared ranges, and each variant goes through the same build-and-gate.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .compile import Build, BuildError, compile_spec, export_build
from .gate import GeometryVerdict, geometry_gate
from .ir import GeometrySpec, SpecError, vocabulary_prompt
from .variants import sample_variants

__all__ = ["DEFAULT_MODEL", "Attempt", "VariantRun", "GenerationResult", "generate_part",
           "system_prompt", "requirements_prompt", "repair_prompt"]

#: the model asked by default; any model id the endpoint serves may be passed instead
DEFAULT_MODEL = "claude-sonnet-5-5"

_MEASUREMENTS = (
    "volume (mm3, every component)", "area (mm2)", "bbox_x / bbox_y / bbox_z (mm, the whole build)",
    "n_parts", "n_solids", "n_interferences",
    "<component>_volume, <component>_bbox_x/_bbox_y/_bbox_z (the component's own size), <component>_n_solids",
    "<component>_x_min/_x_max/_y_min/_y_max/_z_min/_z_max (mm, where the component sits in the build)",
)


def system_prompt() -> str:
    """The instructions the model works under, generated from the IR so they cannot describe an operation that
    does not exist (or omit one that does)."""
    return f"""You design a mechanical part for the PINNeAPPle CAD kernel. You never write code, and you never write \
CAD; you fill in one JSON object, and the checked operations below build it. Keep that object small: it is an \
answer, not an essay, and a long answer is cut off by the endpoint before it ends (measured: about 2.8k output \
tokens on a gateway in front of Claude, thinking included).

OPERATIONS (the only names the kernel accepts, with the only arguments each takes):
{vocabulary_prompt()}

Measurements a constraint may read: {"; ".join(_MEASUREMENTS)}.

Rules, all enforced -- an answer that breaks one is refused with the reason and you will be asked again:
1. Every dimension is either a number in millimetres or the exact name of a parameter you declare. Never an \
expression, never a variable you did not declare.
2. Dimensions that the request leaves open: choose a defensible value, and write the requirement that is missing \
and the assumption you made in "missing" -- one short clause each, at most five lines for the whole answer, no \
restating of the request. Do not invent an engineering requirement without saying so there.
3. Constraints are strings over the measurements above that the finished part must satisfy, written from the \
request (a length, a diameter, an envelope). Only add one you can justify from the requirements. Do not write a \
constraint that only restates a parameter, and do not write "volume > 0" (the gate always checks the solid).
4. Placement: box and sphere are centred on the origin; cylinder, tube, cone, prism, cone and loft stand on z = 0 \
and rise along +z; a sweep follows its path. When one component has to sit on another, use "mate" and name the \
component -- never guess its coordinates. A mate only seats a component on the axis of the one it names, so when \
the request says where a feature sits (a branch at 650 mm, a port on the side, a lip at the top) place it with \
"translate" and add a constraint on where it landed: "<component>_z_min >= 610", "<component>_x_max <= -140". \
The gate then checks the placement instead of trusting it; without such a constraint a misplaced component is \
still approved. Repetition is a pattern operation, never a list of copies.
5. Give ranges (low/high) only to parameters the request implies a family for -- a series of lengths, a set of \
diameters. A range must contain the value. Without a range a parameter never moves in a variant.

Answer with a single JSON object and nothing else, of exactly this shape ("quote" is optional and must be a few \
words, never a sentence copied from the request; leave it out when in doubt):
{{"parameters": {{"name": {{"value": 600, "unit": "mm", "low": 550, "high": 650, "quote": "600 mm shell"}}}},
  "components": {{"shell": {{"op": "tube", "outer_diameter": "shell_od", "inner_diameter": "shell_id", \
"height": "shell_length"}}}},
  "constraints": ["bbox_x <= 3200"],
  "missing": ["tube pitch not stated; assumed 1.25 x tube OD, triangular layout"]}}

One component may be given as "part": <operation> instead of "components". Several components means several \
solids that must not intersect each other. If the request needs something this vocabulary cannot express -- a \
sweep along a path, a mate in an assembly, a shape read from a drawing -- say so in "missing" and build the \
nearest part the operations do cover, rather than approximating silently."""


def requirements_prompt(requirements: str | Mapping[str, Any]) -> str:
    """The request as the model reads it: the words, or the values it was given."""
    if isinstance(requirements, Mapping):
        return ("REQUIREMENTS (given as values; use them exactly, do not round or re-derive them):\n"
                + json.dumps(requirements, indent=2, default=str))
    text = str(requirements).strip()
    if not text:
        raise ValueError("the requirements are empty: give the part in words, or the values as a mapping")
    return "REQUIREMENTS:\n" + text


def repair_prompt(previous: Any, feedback: str) -> str:
    """The refused answer, what was wrong with it, and the instruction to answer again in the same shape."""
    return (f"YOUR PREVIOUS ANSWER:\n{json.dumps(previous, indent=2, default=str) if not isinstance(previous, str) else previous}\n\n"
            f"{feedback}\n\n"
            "Fix what the refusal names and answer again with the corrected JSON object and nothing else. Keep every "
            "part of the previous answer that was not refused.")


# --------------------------------------------------------------------------- results
@dataclass
class Attempt:
    """One exchange with the model and what became of the specification it produced."""

    index: int
    role: str                                       # "draft" | "repair"
    spec: dict[str, Any] | None = None
    status: str = ""                                # approved | rejected | invalid | build_error | not_json
    feedback: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "role": self.role, "status": self.status, "feedback": self.feedback,
                "spec": self.spec}


@dataclass
class VariantRun:
    """One point of the family: its parameters, whether it built and passed the same gate."""

    index: int
    parameters: dict[str, float]
    status: str
    volume: float = 0.0
    verdict: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "parameters": self.parameters, "status": self.status, "volume": self.volume,
                "verdict": self.verdict, "artifacts": self.artifacts}


@dataclass
class GenerationResult:
    """What was generated: the approved specification, its measurements and verdict, every attempt, the variants."""

    status: str                                     # approved | rejected
    spec: GeometrySpec | None = None
    build: Build | None = None
    verdict: GeometryVerdict | None = None
    attempts: list[Attempt] = field(default_factory=list)
    variants: list[VariantRun] = field(default_factory=list)
    variants_skipped: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)
    requirements: str = ""

    @property
    def approved(self) -> bool:
        return self.status == "approved"

    @property
    def missing(self) -> tuple[str, ...]:
        return self.spec.missing if self.spec is not None else ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "requirements": self.requirements,
            "spec": self.spec.to_dict() if self.spec is not None else None,
            "measurements": dict(self.build.measurements) if self.build is not None else {},
            "components": {n: c.to_dict() for n, c in self.build.components.items()} if self.build else {},
            "validation": self.verdict.to_dict() if self.verdict is not None else None,
            "missing": list(self.missing),
            "attempts": [a.to_dict() for a in self.attempts],
            "variants": [v.to_dict() for v in self.variants],
            "variants_skipped": self.variants_skipped,
            "artifacts": dict(self.artifacts),
        }

    def summary(self) -> str:
        """The paragraph a person reads: what was built, what it measures, what was refused and what is missing."""
        if self.spec is None:
            return f"no part: {self.attempts[-1].feedback if self.attempts else 'no attempt was made'}"
        lines = [f"{self.status.upper()}: {len(self.spec.components)} component(s), "
                 f"{len(self.attempts)} attempt(s)"]
        if self.build is not None:
            m = self.build.measurements
            lines.append(f"  {m.get('volume', 0.0):.1f} mm3, envelope "
                         f"{m.get('bbox_x', 0.0):.1f} x {m.get('bbox_y', 0.0):.1f} x {m.get('bbox_z', 0.0):.1f} mm, "
                         f"{int(m.get('n_solids', 0))} solid(s)")
        if self.verdict is not None:
            lines.append("\n".join("  " + line for line in self.verdict.table().splitlines()))
        for attempt in self.attempts:
            if attempt.status != "approved":
                lines.append(f"  attempt {attempt.index} ({attempt.role}): {attempt.status} -- "
                             f"{attempt.feedback.splitlines()[0] if attempt.feedback else ''}")
        for item in self.missing:
            lines.append(f"  missing: {item}")
        if self.variants:
            approved = sum(v.status == "approved" for v in self.variants)
            lines.append(f"  variants: {approved}/{len(self.variants)} approved")
        elif self.variants_skipped:
            lines.append(f"  variants: {self.variants_skipped}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- the engine
def _assist(llm, *, provider: str, model: str | None, api_key: str | None, base_url: str | None):
    if llm is not None:
        return llm
    from pinneapple_llm import LLMAssist

    resolved = base_url or os.environ.get("PINNEAPPLE_LLM_BASE_URL") or os.environ.get("ANTHROPIC_BASE_URL")
    return LLMAssist(provider=provider,
                     model=model or (DEFAULT_MODEL if provider == "anthropic" else None),
                     api_key=api_key,
                     provider_kwargs={"base_url": resolved} if resolved else None)


def _ask(assist, prompt: str, system: str, *, temperature: float | None, max_tokens: int | None = None):
    """One call, returning ``(answer_or_None, error)``: an unreadable answer is a refused attempt, not a crash.

    ``max_tokens`` matters more than it looks: the provider layer's own default is 1024, and a specification with a
    dozen parameters and three components does not fit in it. Measured on a gateway in front of Claude, a 1024-token
    cap returned the ``parameters`` object and stopped, which the validator then refused as "neither part nor
    components" -- a refusal that costs an attempt and hides the real cause.

    The answer is asked for as **text**, not through the provider layer's JSON tool, and parsed here. Measured on the
    same gateway: with the tool offered, the model answered with the ``parameters`` object alone (1633 characters, no
    tool call at all); asked for the same object in text with the same prompt, it returned the whole specification
    (1565 characters, three components, five assumptions) and it validated on the first attempt. The tool was adding
    a loss without adding a check -- the IR is the check, and it runs on whatever comes back.
    """
    try:
        raw = assist.ask_text(prompt, system, "pinneapple_design.generative", temperature=temperature,
                              max_tokens=max_tokens)
    except Exception as exc:  # noqa: BLE001 -- a transport failure is a refused attempt, not a crash
        return None, f"the endpoint did not answer: {type(exc).__name__}: {exc}"
    from pinneapple_llm.assist import parse_json_object

    try:
        answer = parse_json_object(raw)
    except Exception as exc:  # noqa: BLE001 -- an answer that is not JSON is a refusal with a reason
        return None, f"the answer could not be read as JSON: {type(exc).__name__}: {exc}"
    if not isinstance(answer, Mapping):
        return None, f"the answer was not a JSON object (got {type(answer).__name__})"
    return dict(answer), ""


def generate_part(requirements: str | Mapping[str, Any], *,
                  llm: Any = None,
                  provider: str = "anthropic",
                  model: str | None = None,
                  api_key: str | None = None,
                  base_url: str | None = None,
                  max_repair_attempts: int = 2,
                  variants: int = 0,
                  seed: int = 0,
                  out_dir: str | Path | None = None,
                  formats: tuple[str, ...] = ("step", "stl"),
                  temperature: float | None = None,
                  max_tokens: int = 20000,
                  stl_tolerance: float = 0.05,
                  stl_angular_tolerance: float = 0.1,
                  interference_tolerance: float = 1e-3) -> GenerationResult:
    """Generate a part from requirements: draft, validate, build, gate, repair, then variants.

    ``llm`` is an :class:`pinneapple_llm.LLMAssist` (or anything with the same ``ask``); when omitted one is built
    from ``provider``/``model``/``api_key``/``base_url``. ``base_url`` also reads ``PINNEAPPLE_LLM_BASE_URL`` or
    ``ANTHROPIC_BASE_URL`` -- that is how an Anthropic-compatible gateway is pointed at.

    ``variants`` > 0 samples the parameters that carry a range (no further model call) and builds and gates each;
    ``out_dir`` writes ``part_<component>.step``/``.stl``, ``spec.json``, ``measurements.json`` and ``report.json``.
    ``max_tokens`` is the room the answer gets, and it defaults well above the provider layer's 1024: a specification
    that does not fit comes back cut in half and is refused for the wrong reason. On a model that thinks, this is the
    budget for the thinking *and* the answer, which is why this is not the provider layer's 1024 -- measured on the
    gateway: at 8192 the first two attempts of a three-component assembly ran out of room and only the third, shorter
    repair, came back. It is 20000 and not more because the Anthropic SDK refuses a non-streaming request whose
    ``max_tokens`` it expects to take over ten minutes (24000 is refused, 20000 passes); streaming would lift that
    ceiling and is not what this layer does. ``stl_tolerance`` is the density of the STL the run writes: 0.05 mm by
    default, and ``stl_angular_tolerance`` the angular one. Both are worth raising for a part that has to travel to a
    browser, and on a swept circular section it is the **angular** one that decides: the eight-turn coil below is
    15 MB at 0.1 rad and 2 MB at 0.3 rad, with the linear tolerance making no difference at all (measured).
    """
    if max_repair_attempts < 0:
        raise ValueError("max_repair_attempts cannot be negative")
    assist = _assist(llm, provider=provider, model=model, api_key=api_key, base_url=base_url)
    system = system_prompt()
    request = requirements_prompt(requirements)
    result = GenerationResult(status="rejected", requirements=request)
    prompt = request
    answer, error = _ask(assist, prompt, system, temperature=temperature, max_tokens=max_tokens)

    spec: GeometrySpec | None = None
    build: Build | None = None
    verdict: GeometryVerdict | None = None
    for index in range(1, max_repair_attempts + 2):
        role = "draft" if index == 1 else "repair"
        attempt = Attempt(index=index, role=role, spec=answer)
        if answer is None:
            attempt.status, attempt.feedback = "not_json", error
        else:
            try:
                candidate = GeometrySpec.from_dict(answer)
            except SpecError as exc:
                attempt.status, attempt.feedback = "invalid", f"The specification was refused:\n{exc}"
            else:
                try:
                    candidate_build = compile_spec(candidate, interference_tolerance=interference_tolerance)
                except BuildError as exc:
                    attempt.status, attempt.feedback = "build_error", f"The CAD kernel refused the part: {exc}"
                except Exception as exc:  # noqa: BLE001 -- an unexpected kernel failure is still a refusal
                    attempt.status = "build_error"
                    attempt.feedback = f"The CAD kernel failed: {type(exc).__name__}: {exc}"
                else:
                    candidate_verdict = geometry_gate(candidate_build, candidate)
                    if candidate_verdict.approved:
                        attempt.status, attempt.feedback = "approved", ""
                        spec, build, verdict = candidate, candidate_build, candidate_verdict
                    else:
                        attempt.status = "rejected"
                        attempt.feedback = candidate_verdict.feedback()
        result.attempts.append(attempt)
        if spec is not None or index > max_repair_attempts:
            break
        prompt = repair_prompt(answer if answer is not None else "(no answer)", attempt.feedback)
        answer, error = _ask(assist, prompt, system, temperature=temperature, max_tokens=max_tokens)

    result.spec, result.build, result.verdict = spec, build, verdict
    if spec is None:
        return result

    result.status = "approved"
    # the variants run before the report is written: the report is the record of the run, and a record that does not
    # list the family it produced is the wrong half of an audit trail
    if variants > 0:
        _run_variants(result, variants, seed=seed, out_dir=Path(out_dir) if out_dir is not None else None,
                      formats=formats, interference_tolerance=interference_tolerance,
                      stl_tolerance=stl_tolerance, stl_angular_tolerance=stl_angular_tolerance)
    if out_dir is not None:
        result.artifacts = _write(result, Path(out_dir), formats=formats, stem="part", tolerance=stl_tolerance,
                                  angular_tolerance=stl_angular_tolerance)
    return result


def generate_variants(spec: GeometrySpec, n: int, *, seed: int = 0, out_dir: str | Path | None = None,
                      formats: tuple[str, ...] = ("step", "stl"), stl_tolerance: float = 0.05,
                      stl_angular_tolerance: float = 0.1,
                      interference_tolerance: float = 1e-3) -> GenerationResult:
    """The family of an **already approved** specification: no model call, the nominal part built and gated again.

    This is what makes a hundred variants cost kernel time and no tokens: the specification is the one the model
    wrote once, and each point of the ranges goes through the same build and the same gate.
    """
    build = compile_spec(spec, interference_tolerance=interference_tolerance)
    verdict = geometry_gate(build, spec)
    result = GenerationResult(status="approved" if verdict.approved else "rejected", spec=spec, build=build,
                              verdict=verdict, requirements="(variants of an existing specification)")
    result.attempts.append(Attempt(index=1, role="rebuild", spec=spec.to_dict(),
                                   status="approved" if verdict.approved else "rejected",
                                   feedback="" if verdict.approved else verdict.feedback()))
    if not verdict.approved:
        return result
    _run_variants(result, n, seed=seed, out_dir=Path(out_dir) if out_dir is not None else None,
                  formats=formats, interference_tolerance=interference_tolerance, stl_tolerance=stl_tolerance,
                  stl_angular_tolerance=stl_angular_tolerance)
    if out_dir is not None:
        result.artifacts = _write(result, Path(out_dir), formats=formats, stem="part", tolerance=stl_tolerance,
                                  angular_tolerance=stl_angular_tolerance)
    return result


def _run_variants(result: GenerationResult, n: int, *, seed: int, out_dir: Path | None,
                  formats: tuple[str, ...], interference_tolerance: float, stl_tolerance: float = 0.05,
                  stl_angular_tolerance: float = 0.1) -> None:
    if result.spec is None:                                   # only reached with an approved specification
        result.variants_skipped = "not generated -- there is no approved specification to vary"
        return
    try:
        samples = sample_variants(result.spec, n, seed=seed)
    except ValueError as exc:
        result.variants_skipped = f"not generated -- {exc}"
        return
    for index, parameters in enumerate(samples):
        try:
            build = compile_spec(result.spec, parameters=parameters,
                                 interference_tolerance=interference_tolerance)
        except Exception as exc:  # noqa: BLE001 -- one refused variant does not stop the family
            result.variants.append(VariantRun(index=index, parameters=parameters, status="build_error",
                                              verdict={"reason": str(exc)}))
            continue
        verdict = geometry_gate(build, result.spec)
        run = VariantRun(index=index, parameters=parameters,
                         status="approved" if verdict.approved else "rejected",
                         volume=build.measurements.get("volume", 0.0), verdict=verdict.to_dict())
        if out_dir is not None and verdict.approved:
            run.artifacts = export_build(build, out_dir / "variants" / f"variant-{index:03d}", formats=formats,
                                         stem=f"variant-{index:03d}", tolerance=stl_tolerance,
                                         angular_tolerance=stl_angular_tolerance)
        result.variants.append(run)


def _write(result: GenerationResult, out: Path, *, formats: tuple[str, ...], stem: str,
           tolerance: float = 0.05, angular_tolerance: float = 0.1) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    assert result.build is not None and result.spec is not None
    geometry = export_build(result.build, out, formats=formats, stem=stem, tolerance=tolerance,
                            angular_tolerance=angular_tolerance)
    written.update(geometry)
    spec_path = out / "spec.json"
    spec_path.write_text(result.spec.json(), encoding="utf-8")
    written["spec.json"] = str(spec_path)
    measurements_path = out / "measurements.json"
    measurements_path.write_text(json.dumps(result.build.measurements, indent=2), encoding="utf-8")
    written["measurements.json"] = str(measurements_path)
    report_path = out / "report.json"
    report_path.write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")
    written["report.json"] = str(report_path)
    return written
