`pinneapple_data.adaptive_sampling` could already be told *where* to spend an evaluation — uncertainty, gradient,
curvature, boundary distance, diversity. It could not be told *which question* to ask of the design, it had no way to
stop before the budget ran out, and the held-out set it would eventually be measured on was a convention rather than
a guarantee.

`ACQUISITIONS` names the four the program asks for and `REQUIRES` says what each needs before it can score anything.
`uncertainty` and `diversity` read the model and the design. `error` measures the surrogate's own residual where the
data already is and carries it to the pool by the nearest labelled point — an assumption about how the model is
wrong, written down rather than hidden, and reported as an assumption. `residual` needs the caller's equation, which
is the only one that knows it. Each refuses with what is missing instead of scoring zeros: an acquisition that
returns "nowhere is worth looking" spends the budget on noise, and that failure is silent.

`Stopping` ends the loop when the surrogate's mean predictive uncertainty over the pool stops falling, with
`patience` rounds of `min_gain` making up the rule. It is not progress against the truth — nothing inside the loop
knows the truth, which is what `benchmark_adaptive` is for — it is the model's own statement of what another point
would buy, and the record keeps the rule and the value that decided it.

`adapt(protect=...)` takes the points the caller is holding out and removes them from every pool, so the measurement
at the end is of a model that never saw them. `tests/test_active_learning.py` records every point the target function
was called with and checks that none of them is in the protected set or in the resulting design.
