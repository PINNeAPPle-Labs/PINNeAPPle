- An AirfRANS entry written for the boundary operator now passes the benchmark's own package validation: the
  methodology record carries the operator's `airfoil-curve-native.p` field, binds `training.stages` and `checkpoints` to
  the `boundary-encoder` and `correction-trunk` components instead of the coordinate network's `coordinate-mlp`, and lists
  the closed-form kernel as a parameterless component. `component_parameter_counts` measures the split from the live
  model and `train_operator` records it, so `write_entry` refuses an operator record whose component split is missing
  rather than putting a guess in a field the schema requires to be an integer. Measured against the December release:
  `package` returns `validated_package` and `verify-package` `valid_package`, with an `overall_score` of 40.27 for the
  slope-supervised operator on 720 training cases.
