A design space study already returned a Pareto front and a DOE; what it did not say is which variable the answer
actually moves with, and whether the designs on the front are ones anybody can build.

**Sensitivity.** `StudyRun.sensitivity` now carries Sobol' first-order and total indices of the fitted surrogate over
the design space, per output, with the bootstrap interval and the ranking. It is computed by one Saltelli design of
`n (d + 2)` surrogate evaluations — nothing next to the reference runs — and the record says `source: "surrogate"`,
because an index read off a fitted model is a statement about that model and must not be read as a property of the
physics. An output with no variance gets `nan` rather than `0.0`: reporting zero would say "this variable does not
matter" when what happened is that nothing could be attributed at all.

**Feasibility.** Every member of the front now carries `feasible`, `violated` (the limits it broke, in the
specification's own words) and `checked`. A member that breaks a limit is also listed in `rejected` with the rule it
broke. The limits arriving there are already resolved — a limit stated as a fraction of the baseline was turned into
an absolute bound against **this run's** baseline — so `upper_frac_of_baseline=1.05` is compared with 315 kg on a
300 kg wing and not with 1.05 kg, which would have passed everything. A study that declares no limits gets
`checked: False`, because "nothing was asked" and "everything passed" must not read alike.

The front itself was already verified against the reference evaluator on a sample of its members, with the
prediction recorded before the run; `tests/test_design_space_exploration.py` now holds that, including a test that
calls the evaluator again and compares its answer with the number the study recorded.
