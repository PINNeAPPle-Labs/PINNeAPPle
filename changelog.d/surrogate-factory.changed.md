- **The VeriPhysics gates moved out of the app and into the library.** `pinneapple_arena.fieldbench.verify` now owns
  the gate logic the Field Lab had privately (`GATE_ALIASES`, `gate_ids`, `verify_predictions`,
  `verify_saved_run`): given a saved run it writes the prediction, asks the gates on it, and returns the verdict with
  the per-case numbers. The app calls it, the factory calls it, and a notebook can call it on a run that came from
  somewhere else — so the verdict on a leaderboard reported outside PINNeAPPle is the same code path as the one inside
  it. A gate that was not asked stays `None`; it never counts as passed.
- **Notebook 08 is now the factory**, not a hand-assembled pipeline: the same six calls, executed, with the plan, the
  leaderboard, the report, the model on a new shape, and the simulation stage showing its blockers.
