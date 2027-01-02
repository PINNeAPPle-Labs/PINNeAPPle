"""Versioned passive report metadata (Evidence plane).

This validates decoded JSON, not the underlying evidence. It never loads an
artifact, evaluates a criterion, or qualifies a result. See the structural JSON
Schema in :meth:`ReportEnvelopeV1.model_json_schema`; use the validator as well
for ID uniqueness and cross-record consistency.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    StringConstraints,
    field_validator,
    model_validator,
)

__all__ = [
    "ReportEnvelopeV1",
    "validate_report_envelope",
    "same_declared_comparison_identity",
]

_Status = Literal["PASS", "FAIL", "NOT_RUN"]
_NonBlank = Annotated[str, StringConstraints(pattern=r"\S")]


class _Record(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, revalidate_instances="always"
    )


class _Metric(_Record):
    metric_id: _NonBlank
    status: _Status
    value: int | float | None
    unit: _NonBlank

    @field_validator("value", mode="before")
    @classmethod
    def _finite_json_number(cls, value: object) -> object:
        # No coercion from strings, booleans or non-JSON objects; retain integer
        # precision (including integers too large to convert to a float).
        if value is None or type(value) is int:
            return value
        if type(value) is float and math.isfinite(value):
            return value
        raise ValueError("value must be a finite JSON number or explicit null")

    @model_validator(mode="after")
    def _value_status(self) -> _Metric:
        if (self.status == "NOT_RUN") != (self.value is None):
            raise ValueError("value must be null exactly when status is NOT_RUN")
        return self


def _unique(ids: list[str], name: str) -> None:
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate {name} within its scope")


def _rollup(statuses: list[_Status], *, complete: bool = True) -> _Status:
    # A recorded failure must never disappear into missing evidence.
    if "FAIL" in statuses:
        return "FAIL"
    if complete and statuses and all(status == "PASS" for status in statuses):
        return "PASS"
    return "NOT_RUN"


class _Case(_Record):
    case_id: _NonBlank
    status: _Status
    metrics: list[_Metric]

    @model_validator(mode="after")
    def _case_metadata(self) -> _Case:
        _unique([metric.metric_id for metric in self.metrics], "metric_id")
        if self.status != _rollup([metric.status for metric in self.metrics]):
            raise ValueError("case status is inconsistent with declared metrics")
        return self


class ReportEnvelopeV1(_Record):
    """Strict v1 metadata; successful validation is not an evidence verdict.

    IDs and units are opaque, nonblank declarations. The actual suite, criteria,
    unit semantics and provenance of comparison context are not checked here.
    """

    envelope_version: Literal[1]
    report_id: _NonBlank
    suite_id: _NonBlank
    artifact_id: _NonBlank
    comparison_id: _NonBlank | None
    status: _Status
    cases: list[_Case]
    metrics: list[_Metric]

    @field_validator("envelope_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> int:
        if type(value) is not int or value != 1:
            raise ValueError("envelope_version must be the integer 1")
        return value

    @model_validator(mode="after")
    def _report_metadata(self) -> ReportEnvelopeV1:
        _unique([case.case_id for case in self.cases], "case_id")
        _unique([metric.metric_id for metric in self.metrics], "metric_id")
        statuses = [case.status for case in self.cases] + [metric.status for metric in self.metrics]
        # Report-level metrics alone cannot establish that case evidence exists.
        if self.status != _rollup(statuses, complete=bool(self.cases)):
            raise ValueError("report status is inconsistent with declared cases and metrics")
        return self


def validate_report_envelope(document: object) -> ReportEnvelopeV1:
    """Validate a decoded JSON document without computing or qualifying evidence.

    Raises :class:`pydantic.ValidationError` for malformed or internally
    inconsistent metadata. A successful validation says nothing about whether
    the declared evidence exists, the suite is complete, or a claim is true.
    """
    return ReportEnvelopeV1.model_validate(document)


def same_declared_comparison_identity(first: object, second: object) -> bool:
    """Check only whether two valid envelopes declare matching identity labels.

    Both suite IDs and non-null comparison IDs must agree exactly. Different
    artifact IDs are permitted. An identifier match does not establish the
    context, verify any evidence, or authorize comparison of values.
    """
    left = validate_report_envelope(first)
    right = validate_report_envelope(second)
    return (
        left.comparison_id is not None
        and left.comparison_id == right.comparison_id
        and left.suite_id == right.suite_id
    )
