- `pinneapple_arena.fieldbench`: a second geometry-token row, `geotokens_tuned` — the same operator at the two settings
  its own ablation selects (one block instead of four, plain positional bands instead of the condition-modulated ones),
  at a fifth of the parameters of the documented row (0.086 M against 0.462 M) and answering in a third of the time.
  Measured on the three closed-form families against the same eight rows, split and budget (#3491): **first of nine**
  on the airfoil (0.138 against the documented row's 0.175), third against fourth on the plate (0.479 against 0.529),
  and eighth against sixth on the line sources (0.900 against 0.673). The documented defaults are **not** replaced:
  the win belongs to the family whose field follows the shape, and the third family is where the depth it removes was
  the thing doing the work.
- `benchmarks/geotokens_study.py`: the ablation table gains the selected combination as a row of its own
  (`geotokens/blocks-1+encoding-plain`, the best row of the sequence at −41 % against the re-measured base), and the
  VeriPhysics accuracy, boundary and residual gates are now asked of **both** configurations, so no configuration is
  recommended on gates that were only run against the other. The comparison table carries nine rows.
- `docs/guides/geotokens.md` and `docs/guides/geotokens_results.md`: the study re-run with the tuned row on the table;
  every number in the guide regenerated from the new record, including a note that the ablation's deltas shift with the
  machine in a way no variation explains, so only the ordering that repeats across runs is claimed.
