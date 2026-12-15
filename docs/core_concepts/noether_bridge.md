# The the imported operator framework bridge: research comparisons, and nothing that reaches a client

`emmiai-noether` wraps an external vendor's transformer surrogates (UPT, AB-UPT, Transolver, Transformer and their aerodynamics
variants). The bridge in `pinneapple_neural/architectures/neural_operators/noether_bridge.py` exposes them as
`NeuralOperatorBase` subclasses so they can be compared with the library's own operators under the same trainer,
dataset and metrics.

It is a research instrument, not a delivery option, and the reason is the licence rather than the code.

## The licence, as read

| | |
|---|---|
| Framework | an external vendor Non-Production License (ENPL), SPDX `LicenseRef-ENPL` — adapted from Mistral AI's Non-Production License (MNPL) |
| Where | [an external vendor/noether `LICENSE.txt`](https://github.com/an external vendor/noether/blob/main/LICENSE.txt), also shipped inside the wheel under `dist-info/licenses/` |
| What it allows | testing, research, personal and evaluation use, in non-production environments (§3.2) |
| What it forbids | supplying the software, its derivatives **or its model outputs** in the course of a commercial activity — "whether in return for payment or free of charge, in any medium or form, including but not limited to through a hosted or managed service (e.g. SaaS, cloud instances, etc.)" (§3.2) |
| Weights | AB-UPT weights are CC BY-NC 4.0 ([model card](https://huggingface.co/an external vendor/AB-UPT)) |
| Governing law | Austria (§8.1) |
| Read on | 2026-12-10 — recorded in `pinneapple_neural._licencas.NOETHER_LICENCE` |

The announced acquisition by Mistral does not show up in the licence: the file still names an external vendor as the licensor, and
the MNPL is credited as the source the ENPL was adapted from. So the terms, the name and the guard are unchanged.

## What the guard does

- Instantiating any wrapped model emits `ResearchOnlyWarning`, quoting the notice — every time, not once per process.
- With `PINNEAPPLE_COMMERCIAL_MODE=1` (set by the client-facing products), instantiation raises `ResearchOnlyError`
  **before** `noether` is imported, so the refusal does not depend on the package being installed.
- The same guard runs in the dataset bridge, the trainer and the catalogue resource, so a model cannot enter through a
  side door.

## The pin

`PINNED_NOETHER_VERSION` in the bridge and the `noether` extra in `pyproject.toml` are held to each other by
`tests/test_noether_pin.py`, which also holds them to the floor recorded in `docs/dev/dependency_floors.json`. Bumping
the extra without re-reading the package fails the suite, because the version is not a formality here: against the
pinned wheel, four of the eight config lookups the bridge used to attempt resolved to nothing — `ABUPTConfig` is
`AnchorBranchedUPTConfig`, `AeroTransformConfig` is `AeroTransformerConfig`, and the aerodynamics configs live beside
their models rather than in `noether.core.schemas.models`. `AeroUPT` and `AeroABUPT` take the core configs.

The licence record carries `checked_at`; a test fails once it is a year old. That is the re-check: open the two links,
read them, update `NOETHER_LICENCE` and the notice, move the date.

## When not to use it

Anything that may reach a client. The native architectures in `pinneapple_neural.architectures` are the answer there —
same trainer, same datasets, no licence in the way. The bridge is for the comparison figure in a research note, and
even there the number it produces is the third-party model's, which the ENPL also covers.
