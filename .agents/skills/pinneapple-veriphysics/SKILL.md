---
name: pinneapple-veriphysics
description: Verify and validate physics simulations, PINNs, surrogate models, external predictions and digital twins with VeriPhysics, trust cards, uncertainty quantification, applicability/OOD and evidence dossiers. Use before interpreting predictions, deployment, optimization, engineering decisions or client deliverables.
license: Apache-2.0
---

# pinneapple-veriphysics

**Route** — the other foundational skills are `pinneapple-data`, `pinneapple-cfd`, `pinneapple-surrogate`, `pinneapple-pinn`, `pinneapple-veriphysics` and `pinneapple-digital-twin`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Declare intended use, quantity and units, tolerance, consequences of an incorrect prediction, allowed geometry/parameter/time domain, reference fidelity and required independent checks before running. Identify model/data/config version and provenance.
2. For a field, inspect `pp.trust_card(grid, values, pde=..., dirichlet=..., reference=..., train_bounds=...)`; supply genuine applicable inputs rather than placeholders. For model-level validation inspect `pp.validate(model, problem, data=..., query=..., level=...)` and its supported contracts and output. For a pretrained zoo model inspect its actual model card and use zoo validation on the query. For a pipeline inspect all gate reports and the per-query decision; completion and deployment artifact creation are not approvals.
3. Establish independent evidence: finite values, PDE residual, boundary and initial conditions, conservation, physical bounds, reference error, mesh/time-step adequacy, geometry identity and applicability, where scientifically appropriate. List checks not run or not applicable, why, and whether they are required. Never fabricate a reference from the prediction itself or adjust a threshold after observing failure.
4. Quantify uncertainty with the implementation matching the model and available data. Distinguish epistemic and aleatoric components where supported, validate interval coverage and width on independent cases and record calibration split, coverage and target. A standard deviation alone is not a calibrated prediction interval. For transient models check rollout stability and trust horizon.
5. Preserve the native verdict vocabulary: trust card APPROVED/REVIEW/REJECT; model validation pass/warn/fail; factory APPROVED/FAILED/NOT ASSESSED; validation case statuses and pipeline decisions as returned. Do not flatten missing, warning, not applicable or not run into a pass. Unknown or out-of-domain queries, failed required gates or unmet tolerances are blocked from decision/deployment use until resolved and re-evaluated. Do not overrule a refusal.
6. For a formal use case inspect `ValidationProfile`, `ValidationCase`, `ValidationDossier` and maturity assessment in the validation-loop guide. Preserve expert review scope; a code-generated decision is not professional certification. Use `pinneapple check <paths>` (replace with actual paths) for CI checks and capture the exit status and reports.

## Deliver

Evidence table containing check, measured metric/unit, threshold, result and artifact/source; native decision and its scope; uncertainties and calibration; OOD limitations; mandatory missing evidence and recommended action. Distinguish code run, physically verified result, independently validated model and authorized use. Never claim APPROVED without the actual relevant gate output.

## Repository references

- `docs/guides/pp_validate.md` — model validation interface and reports.
- `docs/guides/validation_loop.md` — use case, evidence, maturity and review.
- `src/pinneapple_veriphysics/README.md` — verification implementation map.
- `docs/guides/physics_checks_in_ci.md` — physics linter.
- `docs/guides/rollout_validation.md` — trust horizon.
- `examples/quickstart/03_trust_card.py` — good vs bad field checks.
- `examples/quickstart/08_uncertainty_and_validation.py` — UQ and failed validation.
- `docs/program/walkthrough/code/06_uncertainty.py` — UQ API smoke example (not independent coverage evidence).
- `docs/program/walkthrough/code/07_veriphysics.py` — stage gate inventory, not a verified model.
