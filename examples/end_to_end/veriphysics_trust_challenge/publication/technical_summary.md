# VeriPhysics trust challenge - technical summary

**Question.** Two surrogates of the same Ahmed-body flow answer the same design. Both produce a smooth,
plausible field. Which one may a decision rest on, and on what evidence?

## What was run

- 25 OpenFOAM runs solved here (steady RANS k-omega SST, half model, moving road), volume sampled on a fixed lattice.
- 24 designs in the surrogate dataset; split train/val/test = 14/4/6; two POD-GP models, one trained on fewer designs.

## The three decisions

- **Model A: APPROVED** - every required check produced a verdict and none failed. CD 0.2486 (reference 0.2551); domain EMPIRICALLY_SUPPORTED (local_checks_passed).
- **Model B: REJECTED** - required check(s) failed: field_scalar_consistency, reference_drag. CD 0.3112 (reference 0.2551); domain EMPIRICALLY_SUPPORTED (local_checks_passed).
- **Model C: UNVERIFIED** - missing evidence for: reference_field, reference_drag, validated_domain. CD 0.2687 (reference no reference); domain UNSUPPORTED (insufficient_local_reference).

## What the checks can see

| perturbation | flagged by any check | by a physics check alone |
|---|---|---|
| blur | 0% | 0% |
| noise | 100% | 100% |
| pressure_offset | 0% | 0% |
| speed_scale | 40% | 40% |
| wake_fill | 0% | 0% |

These are controlled perturbations of a good prediction, labelled as such, not model failures.

## What one answer costs

- One inference, field and scalars of one design on 115200 lattice points: 11.4 ms median (9 repeats).
- One reference solve of the same case: 1104 s median over 25 campaign runs (307 s for the 450-iteration verifying run).
- Ratio: 96,856x against the campaign median. Not the claim of this example - both decisions arrive at the same speed, and one of them is wrong.

## The reference's own uncertainty

- Reproducibility (same designs, another machine): CD difference median 0.45%, p95 9.71%.
- Against the Ahmed et al. (1984) wind tunnel: median 10.91% over 6 slant angles.

## Limitations

Steady RANS with wall functions does not resolve the drag peak below 30 degrees; the volume surrogate rests on the designs solved here; conservation and momentum residuals are necessary conditions that a smooth field can satisfy while being wrong - the fault campaign measures exactly that; an approval is a documented judgement for the declared use, not a proof of validity.
