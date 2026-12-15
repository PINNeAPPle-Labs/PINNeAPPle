# Post (LinkedIn, English)

Two simulations of the same car. Both look right. One of them is wrong.

Model A and model B are the same surrogate family, trained on different slices of the same solver campaign (OpenFOAM, RANS k-omega SST, Ahmed body). On the same design, A misses the drag coefficient by 2.5% and B by 22.0% - and B passes every check that does not need a reference: mass conservation, continuity, momentum balance, physical bounds.

That is why 'it looks right' is not a criterion. VeriPhysics runs the verification battery, compares against the independent reference and decides:
- A: APPROVED
- B: REJECTED - required check(s) failed: field_scalar_consistency, reference_drag
- C: UNVERIFIED - no measured company for this design; absence of evidence, not a violation.

Basis: 25 CFD runs made for this study, 24 designs in the dataset, and a controlled fault campaign that measures what each check can actually see. Detection, per perturbation: noise 100%, speed_scale 40%, blur 0%, pressure_offset 0%, wake_fill 0%.
Measured cost: one inference takes 11 ms, one reference solve 1104 s. The speed is not the argument - both decisions arrive equally fast, and one of them is wrong.
The reference has uncertainty too: the CFD itself sits 10.9% (median) from the Ahmed et al. (1984) wind tunnel.
The clean control raised no false alarm.

Don't just accelerate physics. Make it trustworthy.

CHORDIQ | PINNeAPPle | VeriPhysics
