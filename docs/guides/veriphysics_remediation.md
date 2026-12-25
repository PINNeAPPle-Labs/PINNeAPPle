# VeriPhysics: why a check did not pass and what to do next

The existing verification and trust decisions remain authoritative. The
deterministic, local remediation advisor reads the recorded check, criterion,
affected field/group, evidence references, and actual development history.
It proposes prioritized experiments but never executes a solver, retrains,
changes a tolerance, or authorizes use.

```python
import pinneapple as pp

# Use your existing CheckReport, SurrogateGateReport, stage Report, hub
# TrustReport, or industrial locked_veriphysics.json.
plan = pp.veriphysics.advise(
    report,
    context=pp.veriphysics.RemediationContext(
        train_geometry_groups=7,
        validation_geometry_groups=1,
        locked_geometry_groups=2,
        conditions_per_geometry=2,
        epochs=80,
    ),
    budget=pp.veriphysics.RemediationBudget(
        max_new_geometry_groups=24,
        max_conditions_per_group=3,
        max_additional_epochs=40,
    ),
)
print(plan.render())
json_ready = plan.to_dict()
```

The counts above are illustrative *measured context from a prior campaign*,
not recommended requirements. The plan records proposed budgets, dependencies,
evidence provenance, and why a gate was not run. The signed margin is remaining
room to a known threshold (negative means beyond it); if the comparison direction
is not declared or a known relative-error criterion, margin is null. An unknown
gate is an explicit investigation task, never an inferred cause.

## Evidence comes first

- Repair leakage/split integrity, invalid labels, native solver resolution and
  missing independent reference evidence before tuning.
- Separate native balance, physical constraints, BC/residual, domain/OOD,
  error and uncertainty checks. An intact native reference is not proof that
  a surrogate satisfies its PDE.
- Declare actual equations and boundaries in `RemediationContext`; compare
  their operators on the native result first, then consider a controlled
  residual/BC loss ablation. No PDE is inferred from prose.
- Review affected field/region separately and compare a training-only baseline.
  A good global score may hide a poor individual field.
- A sample pilot counts distinct independent geometry groups and conditions,
  not raw nodes. Reserve fresh validation and locked groups; never use the
  original locked test for model selection.
- A zero budget disables the corresponding pilot. A proposed sample or epoch
  count is **not** the number required for acceptance and does not guarantee it.

## Learning and sample curves

Only comparable **development** measurements justify a training trend. Provide
at least three increasing checkpoint records with `epoch`, `train_error`,
`validation_error`, `metric`, `protocol_id`, `split="development"`, and
`comparable=True`. The metric and validation protocol must match across all
records. For a data-volume curve provide `geometry_groups`, `validation_error`
and the same protocol fields. Do not mix scaled optimizer loss with dimensional
validation relative L2 or use locked test results.

If training and validation both improve, a bounded continuation is a testable
hypothesis. If training improves but validation worsens, examine overfit,
regularization and early stopping instead of increasing epochs. If both
plateau, investigate optimization/scaling/capacity with controlled ablations.
Without curves the advisor explicitly says evidence is insufficient and
requests checkpoints; it does not invent an epoch count. Sample curves report
observed improvement ranges, not confidence intervals or extrapolated success.

## Existing APIs and saved artifacts

- `report.remediation(context=..., budget=...)` works on regular check, surrogate,
  stage and hub trust reports. Text rendering includes the plan; use
  `include_remediation=False` for legacy textual output.
- `report.to_dict(include_remediation=True)` adds the plan to a presentation
  serialization. The default legacy serialization remains unchanged for
  evidence hashes and sealed records. The validation case assessment exposes
  `remediation()` separately to preserve its sealed schema.
- `pp.veriphysics.context_from_lpm_card(card, split=split_audit)` reads observed
  group/condition/epoch counts, not row counts. Ordinary LPM training now saves
  `model/remediation.json` beside the immutable card. The industrial runner
  saves `remediation.json` and embeds its additive advisory in
  `locked_veriphysics.json`; its adjacent evidence file records the digest.
- Technical remediation is not provided for a declared restricted weapons
  scope. The advisor never changes the original decision or automatically
  retrains or spends compute.


For a standalone external field model, the raw grade report is also supported:

```python
from pinneapple_veriphysics.model_grade import grade_model

grade = grade_model(predict, system, bounds, reference=reference,
                    validity=bounds, include_check_criteria=True)
advice = pp.veriphysics.advise(grade)
```

The optional flag records the actual per-call thresholds, including overrides,
without changing the grade's decision. The default historical grade schema is
unchanged. Legacy grade reports retain their recorded check codes and measured
per-equation/condition residuals; absent exact thresholds remain unknown even if
a rounded value appears in prose or a policy default is present.
