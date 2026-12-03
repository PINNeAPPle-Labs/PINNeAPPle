- **Gradient accumulation in the canonical trainer.** `TrainConfig.accumulate_grad_batches` (default 1) accumulates in
  `Trainer.fit`, with the per-batch loss divided by the count so the curve stays comparable, and with the tail of an
  epoch flushed -- five batches at accumulation 4 must not drop the fifth. It is the gradient of one batch of `k·b`
  batches to floating point, which is the test: four micro-batches of eight and one batch of thirty-two reach the same
  weights. Until now the only accumulation in the repository lived in `GradAccumTrainer` and `DDPPINNTrainer`, two
  parallel trainers that lose the checkpoint, the early stopping and the RNG, so "train properly" and "have a large
  effective batch" were a choice.
- **Mixed precision by device, not by accident.** `amp_settings`/`autocast_context` replace the deprecated
  `torch.cuda.amp` calls in the training loop: `float16` with a loss scaler on CUDA, `bfloat16` without one on CPU,
  and nothing on MPS -- `torch.autocast("mps")` still refuses the operators a physics model is made of, and a
  half-precision path that falls back per operator is a measurement nobody can reproduce. The old test asserted that
  AMP stayed *off* on CPU; now CPU training with `amp=True` runs and is checked to stay finite.
- **A checkpoint carries its normalizer.** `Checkpoint.normalizers` existed since #76 and nothing filled it. The
  trainer writes `preprocess.state_dict()` into both checkpoints and restores it on resume, so a model reloaded in
  another process normalizes its inputs the way it was trained.
- **`save_best` is resumable.** It wrote the weights, the optimizer and a `meta` block while `save_last` wrote the whole
  resume payload (`rng`, scaler, scheduler, loss balancer, history), so resuming from `*.best.pt` silently restarted
  the schedule and the RNG. Both files now carry the same payload -- two files with the same extension and different
  amounts of state is how a run continues from the wrong place.
- **DDP has a test, with two real ranks.** `tests/pinneapple_train/test_trainer_ddp.py` spawns two `gloo` processes on
  CPU and asserts the run completes with finite weights (behind `PINNEAPPLE_DDP_SMOKE=1`, because spawning processes
  does not belong in the fast tier). The claim this supports is "data-parallel training works over gloo on CPU"; a
  multi-GPU or multi-node claim stays in 2027, where the hardware is.
