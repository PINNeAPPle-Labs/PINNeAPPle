"""Optional FormaMech bridge for verified mechanics surrogate predictions.

This integration intentionally does not vendor FormaMech or equate its internal
qualification claims to an independent VeriPhysics approval.
"""
from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class FormaMechUnavailable(ImportError):
    """Raised when the optional FormaMech distribution is not installed."""


class FormaMechPredictionRejected(RuntimeError):
    """Raised when a FormaMech prediction cannot safely be released."""


@dataclass(frozen=True)
class FormaMechAssessment:
    """Conservative interpretation of an external mechanics prediction."""

    accepted: bool
    upstream_verdict: str
    upstream_claim_level: str
    veriphysics_status: str
    reasons: tuple[str, ...]
    prediction: dict[str, Any]


def _api() -> tuple[Any, Any, Any]:
    try:
        bundle_api = importlib.import_module("formamech.bundle")
        cli_api = importlib.import_module("formamech.cli")
    except ImportError as exc:
        raise FormaMechUnavailable(
            "FormaMech is optional. Install a compatible release of "
            "https://github.com/BBahtiri/formamech with its [runtime] extra "
            "in a Python 3.11-3.13 environment."
        ) from exc
    return bundle_api.load_bundle, bundle_api.predict, cli_api.parse_request


def _read_request(request: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(request, Mapping):
        value = dict(request)
    else:
        with Path(request).open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("FormaMech request must be a JSON object.")
    return value


def assess_formamech_prediction(
    prediction: Mapping[str, Any],
    *,
    independent_verification: bool = False,
) -> FormaMechAssessment:
    """Fail closed on missing/unknown upstream verdicts.

    'independent_verification' is a *recorded evidence indicator*, not a
    mechanism for performing verification or granting approval.
    """
    result = dict(prediction)
    verdict = str(result.get("verdict", "MISSING")).strip().upper()
    claim = str(result.get("claim_level", "MISSING")).strip().upper()
    reasons: list[str] = []
    if verdict not in {"PASS", "PASSED", "ACCEPT", "ACCEPTED", "IN_DOMAIN"}:
        reasons.append(f"Upstream envelope verdict does not permit release: {verdict}")
    if claim in {"", "MISSING", "NOT_VERIFIED", "UNVERIFIED", "REJECTED", "NONE"}:
        reasons.append(f"Upstream model claim is not verified: {claim}")
    if not independent_verification:
        reasons.append("Independent PINNeAPPle VeriPhysics verification not performed.")
    return FormaMechAssessment(
        accepted=not reasons,
        upstream_verdict=verdict,
        upstream_claim_level=claim,
        veriphysics_status="NOT_RUN",
        reasons=tuple(reasons),
        prediction=result,
    )


def predict_formamech(
    bundle_path: str | Path,
    request: Mapping[str, Any] | str | Path,
    *,
    confidence: bool = False,
    strict: bool = True,
) -> FormaMechAssessment:
    """Run the official FormaMech runtime and capture its claims separately.

    strict=True rejects predictions which lack an independent VeriPhysics
    check. This function does not run that check and never asserts approval.
    """
    load_bundle, predict, parse_request = _api()
    inputs, queries = parse_request(_read_request(request))
    bundle = load_bundle(str(bundle_path))
    document = predict(bundle, inputs, queries, confidence=confidence).document()
    if not isinstance(document, Mapping):
        raise TypeError("FormaMech returned a non-mapping prediction document.")
    assessment = assess_formamech_prediction(document)
    if strict and not assessment.accepted:
        raise FormaMechPredictionRejected("; ".join(assessment.reasons))
    return assessment


__all__ = [
    "FormaMechUnavailable",
    "FormaMechPredictionRejected",
    "FormaMechAssessment",
    "assess_formamech_prediction",
    "predict_formamech",
]
