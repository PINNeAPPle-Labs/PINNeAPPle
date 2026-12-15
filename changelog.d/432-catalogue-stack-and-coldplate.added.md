- **Nineteen more repository results are in the lab catalogue, with the checks they recorded themselves** (#432).
  `repo_results` gains the FNO cold-plate surrogate and one case per the GPU vendor-stack example (18 of them), each imported
  from its committed `results/summary.json`: the study's own check records — value, limit, verdict — become the run's
  checks, its scalars become metrics, and its `decision` is logged. Nothing is recomputed and no threshold is invented,
  so the catalogue mirrors what each study said about itself: the cold plate and ten of the eighteen stack examples end
  their lab run in `failed_validation` (measured: 8 complete), which is what their own records say. Each case carries the reason its study gave for reviewing or rejecting
  it in `LIMITATIONS`, so a red item is readable rather than mysterious.
