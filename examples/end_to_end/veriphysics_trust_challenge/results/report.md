# Looking right doesn't mean being right

Ahmed body, steady RANS, two surrogates and one question the evidence does not reach. Every number here was written by the stages in this folder.

## Model A — APPROVED

every required check produced a verdict and none failed

- design: slant 14.97°, clearance 0.0339 m, speed 49.38 m/s
- CD 0.2486 (reference 0.2551)
- domain: EMPIRICALLY_SUPPORTED (local_checks_passed)

| check | value | limit | status |
|---|---|---|---|
| conservation/mass_balance | 0.0002829 | 0.02 | pass |
| conservation/continuity | 0.08583 | 0.2179 | pass |
| physics/momentum_balance | 0.06691 | 0.1887 | pass |
| physics/pressure_bounds | 0 | 0.05 | pass |
| consistency/field_against_scalars | 0.00177 | 0.1 | pass |
| physics/wall_velocity | — | — | not run |
| validation/reference_field | 0.02079 | 0.2 | pass |
| validation/reference_drag | 0.02544 | 0.1 | pass |
| applicability/validated_domain | 0 | 0.15 | pass |

## Model B — REJECTED

required check(s) failed: field_scalar_consistency, reference_drag

- design: slant 14.97°, clearance 0.0339 m, speed 49.38 m/s
- CD 0.3112 (reference 0.2551)
- domain: EMPIRICALLY_SUPPORTED (local_checks_passed)

| check | value | limit | status |
|---|---|---|---|
| conservation/mass_balance | 0.0006829 | 0.02 | pass |
| conservation/continuity | 0.08494 | 0.2179 | pass |
| physics/momentum_balance | 0.06511 | 0.1887 | pass |
| physics/pressure_bounds | 0 | 0.05 | pass |
| consistency/field_against_scalars | 0.322 | 0.1 | fail |
| physics/wall_velocity | — | — | not run |
| validation/reference_field | 0.02611 | 0.2 | pass |
| validation/reference_drag | 0.2199 | 0.1 | fail |
| applicability/validated_domain | 0 | 0.15 | pass |

## Model C — UNVERIFIED

missing evidence for: reference_field, reference_drag, validated_domain

- design: slant 0.00°, clearance 0.0800 m, speed 60.00 m/s
- CD 0.2687 (reference nan)
- domain: UNSUPPORTED (insufficient_local_reference)

| check | value | limit | status |
|---|---|---|---|
| conservation/mass_balance | 0.000688 | 0.02 | pass |
| conservation/continuity | 0.0798 | 0.2179 | pass |
| physics/momentum_balance | 0.0782 | 0.1887 | pass |
| physics/pressure_bounds | 0 | 0.05 | pass |
| consistency/field_against_scalars | 0.03085 | 0.1 | pass |
| physics/wall_velocity | — | — | not run |
| validation/reference_field | — | — | not run |
| validation/reference_drag | — | — | not run |
| applicability/validated_domain | — | 0.15 | not run |

## Fault campaign

| perturbation | any check | physics only | first at |
|---|---|---|---|
| blur | 0% | 0% | None |
| noise | 100% | 100% | 0.01 |
| pressure_offset | 0% | 0% | None |
| speed_scale | 40% | 40% | 0.1 |
| wake_fill | 0% | 0% | None |

## Thresholds

| check | declared | reference p95 | effective |
|---|---|---|---|
| reference_agreement_cd | 0.1 | — | 0.1 |
| reference_agreement_field | 0.2 | — | 0.2 |
| mass_conservation | 0.02 | 0.00115 | 0.02 |
| continuity_residual | 0.05 | 0.109 | 0.218 |
| momentum_residual | 0.1 | 0.0944 | 0.189 |
| wall_condition | 0.02 | — | 0.02 |
| pressure_bounds | 0.05 | — | 0.05 |
| validated_domain | 0.15 | — | 0.15 |

## The fallback, executed

Model C was asked about a design nobody had measured, and the answer came back **UNVERIFIED**. The pipeline asked the solver for the number instead of guessing: the case was solved (307 s of wall clock), sampled on the same lattice, and the contract was asked again with the new evidence in the domain. CD 0.2687 against a measured 0.2716; the verdict became **APPROVED**.

The physics linter ran on the case itself and found 1 errors and 1 warnings:

- `PC203` (warning) U@ground: U on wall patch 'ground': max |U| = 60 (0.641 of the maximum velocity); declare it under [result.bc.ground] if the wall moves
- `PC102` (error) continuity: divergence (div u = 0): relative RMS 0.0139 > 0.01; largest at cell 46565 (x=0.08785, y=0.1824, z=0.3659)

Both are properties of the reference as solved, not of the surrogate: the moving road is a wall that moves (declared for this case, undeclared to the linter), and the continuity residual of a 450-iteration steady RANS field is 1.4 %, above the linter's 1 % default. A reference nobody can check is not a reference, and this one reports against itself.

## The reference's own reproducibility

21 designs re-solved here and paired with the committed campaign: CD difference median 0.45%, p95 9.71%; skin Cp relative L2 median 4.75%.

## What one answer costs

One inference (field and scalars of one design, 115200 lattice points) takes 11.4 ms median over 9 repeats on this machine. One reference solve of the same case takes 1104 s median over 25 campaign runs (800 iterations, 4 ranks); the verifying run made for model C took 307 s at 450 iterations. That is a factor of 96,856 against the campaign median and 26,973 against the cheaper verifying run. The speed is not the point of this example and is not claimed as a result: a wrong answer arrives just as fast.
