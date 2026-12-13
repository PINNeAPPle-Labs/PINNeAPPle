- **`pp.solvers.run`: a long solve can be stopped on purpose, and a stopped run is a result.** `Token` is a
  cancellation flag settable from anywhere; `Control.check()` is the one place a numeric loop polls;
  `Control.save()` leaves a checkpoint. `run()` returns an `Outcome` with a status — `completed`, `cancelled`,
  `timed_out` or `failed` — the elapsed time and the checkpoints it collected, so a cancelled run is resumable
  rather than lost, and a failure is a status the caller can read instead of an exception it cannot.

- The contract is **cooperative**, and the limit is stated rather than hidden: a call that never returns
  cannot be stopped from here, and running the work in a thread to abandon it would leak a thread and a GPU
  allocation. A test asserts that limit so nobody discovers it in production.
