"""The kit an analysis has to pass: junk in, a result out, and never an exception.

The rule of this library is that bad data never crashes — a dead sensor, a NaN, a blank field, a value outside the
model. It is easy to state and easy to lose, so it is checked the same way for every analysis instead of being
trusted: :func:`junk_calls` builds the hostile calls from the declaration alone, and :func:`check_analysis` runs
them and reports what went wrong.

    from pinneapple_core.analysis import check_analysis, get_analysis

    assert check_analysis(get_analysis("pipe.friction_factor")) == []

It is a test helper and a gate: a new analysis is not finished until its own module asserts that line, and a
registry-wide run (``python -m pinneapple_core.analysis.check``) says which ones would fail.
"""
from __future__ import annotations

import math
import numbers
import string
import warnings
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np

from .contracts import Result
from .registry import Analysis, analyses, get_analysis
from .text import SUPPORTED_LANGUAGES, text_of

__all__ = ["junk_calls", "check_analysis", "check_all"]


def junk_calls(spec: Analysis) -> list[tuple[str, dict[str, Any]]]:
    """The hostile calls for ``spec``, as complete calls: the example with one thing broken, one thing at a time.

    The first one passes nothing at all (when the analysis needs anything): the form that was never filled in is
    the most common hostile input there is.
    """
    example = dict(spec.example)
    cases: list[tuple[str, dict[str, Any]]] = []
    if any(input_spec.required for input_spec in spec.inputs.values()):
        cases.append(("nothing at all", {}))

    def case(label: str, **values: Any) -> None:
        cases.append((label, {**example, **values}))

    for name, input_spec in spec.inputs.items():
        case(f"{name} missing", **{name: None})
        if input_spec.kind in {"number", "integer"}:
            case(f"{name} NaN", **{name: float("nan")})
            case(f"{name} +inf", **{name: float("inf")})
            case(f"{name} -inf", **{name: float("-inf")})
            case(f"{name} not a number", **{name: "twelve"})
            if input_spec.min is not None:
                case(f"{name} below its minimum", **{name: float(input_spec.min) - 1.0})
            if input_spec.gt is not None:
                case(f"{name} below its exclusive minimum", **{name: float(input_spec.gt)})
            if input_spec.max is not None:
                case(f"{name} above its maximum", **{name: float(input_spec.max) + 1.0})
            if input_spec.lt is not None:
                case(f"{name} above its exclusive maximum", **{name: float(input_spec.lt)})
        elif input_spec.kind == "array":
            case(f"{name} empty", **{name: np.asarray([], dtype=float)})
            case(f"{name} with a NaN", **{name: np.asarray([1.0, math.nan, 3.0])})
            case(f"{name} of text", **{name: ["a", "b"]})
        elif input_spec.kind == "text":
            case(f"{name} not text", **{name: 3})
    return cases


def check_analysis(spec: Analysis | str, *, cases: Sequence[tuple[str, Mapping[str, Any]]] | None = None,
                   check_example: bool = True) -> list[str]:
    """Every way ``spec`` fails the kit — empty when it passes.

    Each hostile call must come back as a :class:`~pinneapple_core.analysis.contracts.Result` whose status is not
    ``ok`` (it has to say what it could not do) and whose sentence is not empty (a person has to be able to read
    why). The example must come back ``ok``: a declaration whose own example fails is a declaration that lies.

    Bilingual declaration texts must have both translations; static describe placeholders must name declared
    outputs or example metrics, and their field accesses and conversions must be valid. Excess decimal places
    in the example raise a non-failing warning: they are a wording heuristic, not a measurement of physical
    uncertainty.
    """
    analysis = get_analysis(spec) if isinstance(spec, str) else spec
    problems = _check_translations(analysis)
    base = dict(analysis.example)

    missing = [name for name, input_spec in analysis.inputs.items()
               if input_spec.required and name not in base]
    if check_example and missing:
        problems.append(f"{analysis.id}: the example does not give {', '.join(missing)}")

    for label, values in (cases if cases is not None else junk_calls(analysis)):
        try:
            result = analysis.run(**dict(values))
        except Exception as exc:  # noqa: BLE001 - that is exactly what this kit is looking for
            problems.append(f"{analysis.id}: raised {type(exc).__name__} with {label}: {exc}")
            continue
        problems.extend(_judge(analysis.id, label, result))

    if check_example and not missing:
        try:
            example = analysis.run(**base)
        except Exception as exc:  # noqa: BLE001 - the kit reports it like any other failure
            problems.append(f"{analysis.id}: raised {type(exc).__name__} on its own example: {exc}")
        else:
            if not example.ok or not example.sentence:
                problems.append(f"{analysis.id}: its own example came back {example.status.value}: {example.sentence}")
            else:
                problems.extend(_check_describe(analysis, example.metrics))
    return problems


def _check_translations(spec: Analysis) -> list[str]:
    """Check the raw bilingual texts before text_of() can hide a missing translation."""
    texts = [("label", spec.label), ("description", spec.description), ("describe", spec.describe)]
    texts.extend((f"inputs.{name}.label", item.label) for name, item in spec.inputs.items())
    texts.extend((f"outputs.{name}.label", item.label) for name, item in spec.outputs.items())
    texts.extend((f"limitations[{index}]", item) for index, item in enumerate(spec.limitations))
    problems = []
    for path, value in texts:
        if isinstance(value, Mapping):
            for lang in SUPPORTED_LANGUAGES:
                translation = value.get(lang)
                if not isinstance(translation, str) or not translation.strip():
                    problems.append(f"{spec.id}: {path} has no non-empty {lang} translation")
    return problems


def _decimal_places(value: Any) -> int | None:
    """Non-redundant fractional digits of a finite real example value, not its physical precision."""
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return 0
    try:
        decimal = Decimal(str(value))
    except InvalidOperation:
        return None
    if not decimal.is_finite():
        return None
    if decimal.is_zero():
        return 0
    parts = decimal.as_tuple()
    places = max(0, -parts.exponent)
    for digit in reversed(parts.digits):
        if digit or not places:
            break
        places -= 1
    return places


def _check_describe(spec: Analysis, example_metrics: Mapping[str, Any]) -> list[str]:
    """Check static fields against example metrics, independently of runtime fallback."""
    if not spec.describe or callable(spec.describe):
        return []

    known = set(spec.outputs) | set(example_metrics)
    templates = ([(f"describe ({lang})", spec.describe.get(lang)) for lang in SUPPORTED_LANGUAGES]
                 if isinstance(spec.describe, Mapping) else [("describe", text_of(spec.describe))])
    problems: list[str] = []
    precision_requests: set[tuple[str, int]] = set()
    formatter = string.Formatter()
    for label, template in templates:
        if not isinstance(template, str) or not template.strip():
            continue  # the declaration check already reports missing translations
        fields = set()
        invalid_fields: dict[str, str] = {}
        requested: set[tuple[str, int]] = set()
        pending = [template]
        try:
            while pending:
                for _, field, format_spec, conversion in formatter.parse(pending.pop()):
                    if field is not None:
                        name = field.split(".", 1)[0].split("[", 1)[0]
                        fields.add(name)
                        if name in example_metrics:
                            try:
                                value, _ = formatter.get_field(field, (), example_metrics)
                                formatter.convert_field(value, conversion)
                            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                                access = field if conversion is None else f"{field}!{conversion}"
                                invalid_fields[access] = str(exc)
                        if field in example_metrics and format_spec.startswith(".") and format_spec[1:].isdecimal():
                            try:
                                requested.add((field, int(format_spec[1:])))
                            except ValueError:
                                pass  # an unrepresentable format is not a precision request
                        if format_spec:
                            pending.append(format_spec)
        except ValueError:
            problems.append(f"{spec.id}: invalid {label} template")
            continue
        for name in sorted(fields - known):
            problems.append(f"{spec.id}: {label} names unknown metric {name!r}")
        for access, reason in sorted(invalid_fields.items()):
            problems.append(f"{spec.id}: {label} has invalid field {access!r}: {reason}")
        precision_requests.update(requested)
    for name, digits in sorted(precision_requests):
        available = _decimal_places(example_metrics[name])
        if available is not None and digits > available:
            warnings.warn(f"{spec.id}: describe asks for {digits} decimal places for {name!r}, but the example "
                          f"has {available} decimal places without trailing zeros", UserWarning, stacklevel=3)
    return problems


def check_all(*, category: str | None = None) -> dict[str, list[str]]:
    """``{analysis id: problems}`` for every registered analysis (only the ones that fail)."""
    failing: dict[str, list[str]] = {}
    for name in analyses(category):
        found = check_analysis(get_analysis(name))
        if found:
            failing[name] = found
    return failing


def _judge(name: str, label: str, result: Any) -> list[str]:
    if not isinstance(result, Result):
        return [f"{name}: returned {type(result).__name__} instead of a Result with {label}"]
    problems = []
    if result.status.value == "ok":
        problems.append(f"{name}: answered ok with {label}; it should say what it could not do")
    if not str(result.sentence).strip():
        problems.append(f"{name}: no sentence with {label}, so nobody can read why")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m pinneapple_core.analysis.check [id ...]``: exit 1 when an analysis fails the kit."""
    import sys

    names = list(argv if argv is not None else sys.argv[1:])
    failing = {name: check_analysis(get_analysis(name)) for name in names} if names else check_all()
    failing = {name: found for name, found in failing.items() if found}
    for name, found in failing.items():
        print(f"{name}:")
        for problem in found:
            print(f"  - {problem}")
    print(f"{len(failing)} analysis(es) failing the data-hygiene kit" if failing else "every analysis passes the kit")
    return 1 if failing else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
