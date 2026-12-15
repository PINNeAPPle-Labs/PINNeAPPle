- The AirfRANS campaign's boundary operator can be supervised with the scored wall truth: `OperatorSpec(wall_store=…,
  slope_weight=…)` adds the per-case median-floored slope error from `write_wall_store` to the loss, `write_priors`
  caches each case's inviscid field in a `<case>_prior.npy` sidecar (0.15 s of every 0.46 s of a training step, for
  1 000 cases in 1 782 s), and `write_entry` writes the operator's own methodology record instead of the coordinate
  network's. Also fixed against the `dec2026-v1` release: the empty `submitted_at` the entry carried is now rejected,
  and `OfficialToolchain` puts the benchmark CLI's subcommand on the command line instead of only in the step name.
