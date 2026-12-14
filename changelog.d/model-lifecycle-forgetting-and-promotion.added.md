`assess_drift` already answered whether a batch of predictions has lost accuracy, calibration or domain coverage.
What it could not answer is what a model has *forgotten*: a network fine-tuned on a new task can keep its score on the
new one and quietly lose the old one, and an average accuracy that never fell will not show it.

`pinneapple_core.model_lifecycle.continual` computes the three standard numbers from the evaluation matrix
`R[i][j]` — performance on task `j` after the model has trained through task `i` — and `forgot()` names the tasks that
lost, worst first, with a `tolerance` that says where a wobble stops being a loss. A cell nobody evaluated is `nan`
and is skipped rather than read as zero: a task that was never measured has not been forgotten and has not been
retained either. Backward transfer is reported as a signed number, so a model that *gained* on an old task shows a
negative forgetting instead of hiding it behind a floor at zero.

The second half is the promotion policy. An approved model is an approval of a specific artifact against specific
evidence, and swapping the artifact while the approval stays is how a model nobody evaluated ends up in service.
`replacement()` lists every reason a candidate may not take an approved model's place: it has to bring its own
validation, that validation has to be dated and *newer* than the approval it replaces, it has to cover every task the
approved model is trusted for, and every tracked metric has to improve — in the direction that metric declares.
`Version(senses=...)` is required rather than inferred, because "0.08 is better than 0.10" is true for an RMSE and
false for an R², and assuming higher-is-better would reject every improving error. The refusal carries every reason
and not the first, so a caller does not have to run the check five times to find them all.
