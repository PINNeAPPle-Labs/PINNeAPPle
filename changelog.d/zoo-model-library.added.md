The model library gains a second release tier and its first seven design-space models. `pp.zoo` now groups what it
ships by the problem a caller arrives with (`pp.zoo.groups()`) and by what the release passed (`pp.zoo.tiers()`,
`pp.zoo.list(group=..., tier=...)`): **verified** is unchanged -- the card metrics reproduce on an independent reference
and the trust report is APPROVED -- and **experimental** carries a reproducible base whose own gate is not met or not yet
independently reviewed, with the measured number and the verdict printed verbatim on its card.

The seven Large Physics Models of the campaign (`docs/campaign/modelos-verificados.md`) ship as `lpm_airfoil`,
`lpm_car`, `lpm_cavity_ghia`, `lpm_fin`, `lpm_nozzle`, `lpm_reservoir_opm` and `lpm_shift_wing`, built by
`scripts/zoo/build_lpm.py` from the campaign's own weights and cards. A design space is not a table-to-table surrogate:
its input is a body plus an operating point and its output is a field on that body's surface, so
`pinneapple_hub/zoo/_lpm.LPMFamilyModel` binds the zoo's five calls to that shape -- `predict` returns the field,
`predict_design` adds the ensemble spread and the out-of-distribution report, and `evaluate` recomputes the held-out
error on a bundled sample (up to 150 designs) beside the campaign's full-set number. `pp.zoo.finetune` fine-tunes a
design space on new designs with the same held-out guard as the tabular models; `freeze_geometry` decides whether the
geometry encoder moves, and replay is refused with a reason instead of silently contaminating the guard.

Three of the seven meet the tolerance their family declared and are REVIEW; four miss it and are REJECT, published in
the experimental tier with the override that says so. Every model beats its constant-field baseline 4-15×. Guide:
`docs/guides/model_library.md`; decisions: `docs/dev/model_dataset_inventory.md`.
