A training run returned a total and a history, and nothing about the terms behind them. `pp.loss`'s `LossTracker`
already recorded each term's value, its weight and the norm of the gradient it contributes; nothing in the training
loop produced one, so a stalled run still had to be re-run with instruments attached to answer "which term".

`TrainConfig(track_terms=True)` now records one snapshot per epoch inside the loop, before the backward that frees
the graph: every named term of a dict-returning `loss_fn`, its value, the weight the balancer had in force, and the
gradient norm measured from a `torch.autograd.grad` pass on that term alone (`retain_graph=True`, so the training
step is unaffected). The result carries `loss_terms` — the tracker's summary — and the trainer keeps the tracker as
`trainer.loss_tracker`. With tracking off the field is `None`, not an empty summary: "no record" and "two terms that
never moved" are different answers.

Reading the weights back exposed a bug in the same path: `Balancer.weights` called `current_weights` as a method,
and every scheduler in `pinneapple_neural.trainer.loss_balancer` exposes it as a property, so it raised `TypeError`
for every strategy and the weights of a run could not be read at all. Both forms are accepted now, and a test walks
five strategies through it.

The initial condition and the interface already had their own terms (`pp.loss.initial`, `pp.loss.interface`) rather
than going through `boundary`; what was missing was the record that a balancer can weight them apart, which is what
`test_a_balancer_can_weight_the_initial_condition_apart_from_the_boundary` now asserts.
