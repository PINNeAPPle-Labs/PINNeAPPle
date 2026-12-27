# Proposed physics-efficiency report envelope

Status: **documentation proposal only**, for [#4133](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/4133).
This describes passive evidence metadata, not a benchmark runner, a schema
implementation, an API, or a deployment decision. In the
[seven-plane architecture](../architecture/seven_planes.md), Evidence
records the artifacts and the provenance of results; it does not produce the
numbers. Validation establishes what the evidence supports. This proposal
does not replace the existing reports described in
[Physics AI interoperability](PHYSICS_AI_INTEROP.md).

## Version 1 envelope (proposed)

| Field | Meaning |
| --- | --- |
| `envelope_version` | Version of this proposed representation, distinct from the suite revision. |
| `report_id` | Opaque identifier of one immutable report record. |
| `suite_id` | Opaque identifier of one exact, versioned suite; it changes when the suite's identity changes. |
| `artifact_id` | Opaque identifier of the subject artifact, not a filename, model name or assertion that an artifact was loaded. |
| `comparison_id` | Opaque identifier binding the suite and the comparison context; `null` when that identity has not been established. |
| `status` | Evidence status; not an approval or deployment decision. |
| `cases` | List of case records, including a unique `case_id`, evidence `status`, and metric records for that case. |
| `metrics` | Report-level metric records, separate from case-level records. Each has a `metric_id`, `status`, `value` and `unit`. |

Identifiers are nonempty opaque strings, not instructions, paths or embedded
data. The same case identifier denotes the same case within the versioned
suite. A duplicate case ID in one report is invalid; duplicates must not
increase any case count. Metric identifiers are unique within their own
report or case scope.

Comparison identity must refer to an agreed, identical suite revision and
comparison context (including the same hardware and measurement scope).
Different subject artifacts can share a comparison identity, but a missing,
different or unverified identity does not support a comparison. An equal
identifier alone is not proof that supporting evidence exists. This envelope
does not establish the identity or perform the comparison.

## Evidence and units

Use `PASS` only for a recorded check with affirmative evidence against its
declared criterion, `FAIL` for a recorded check that did not meet that
criterion, and `NOT_RUN` for an applicable check not executed or for which
evidence is unavailable. These names follow the distinction in the
[QA report status vocabulary](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/8fc7e94318fee031b508289949eef21717d96a32/src/pinneapple_llm/qa/report.py);
this proposal uses only these three labels and is not a new validation status API. A missing mandatory case or metric
cannot be treated as a pass. A present but failed check cannot be discarded.

A metric without a measured value carries explicit JSON `null`, never zero,
a string sentinel, NaN or infinity. A recorded zero is distinct from missing
evidence. A numerical value, when present, is finite and carries an explicit
unit; dimensionless values use `1`. Artifact storage bytes, host RSS,
device memory and latency are different metric identities, even where units
coincide. Decimal GB denotes 1,000,000,000 bytes, not GiB; timing units such as
milliseconds must be explicit. A value or unit for one metric never supplies
missing evidence for another.

A report-level status cannot turn absent or unverified case evidence into
`PASS`. No pass count, ratio, density result or qualification can be inferred
from missing values or from this representation alone.

## One inert example

The identifiers below are invented labels, not references to real suites,
artifacts, cases or measurements. Every evidence status is `NOT_RUN`;
even the comparison identity is missing. All metric values are explicitly
missing.

```json
{
  "envelope_version": 1,
  "report_id": "example-report",
  "suite_id": "example-suite",
  "artifact_id": "example-artifact",
  "comparison_id": null,
  "status": "NOT_RUN",
  "cases": [
    {
      "case_id": "example-case",
      "status": "NOT_RUN",
      "metrics": [
        {"metric_id": "example-check", "status": "NOT_RUN", "value": null, "unit": "1"}
      ]
    }
  ],
  "metrics": [
    {"metric_id": "artifact_size", "status": "NOT_RUN", "value": null, "unit": "byte"},
    {"metric_id": "peak_host_rss", "status": "NOT_RUN", "value": null, "unit": "GB"},
    {"metric_id": "peak_device_memory", "status": "NOT_RUN", "value": null, "unit": "GB"},
    {"metric_id": "latency", "status": "NOT_RUN", "value": null, "unit": "ms"}
  ]
}
```

No suite has been frozen and no benchmark, model load, measurement or
deployment has been performed for this example. The execution, independent
validation, machine-readable schema and larger acceptance criteria of #4133
remain open.
