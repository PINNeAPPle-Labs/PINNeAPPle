- **A run says when a model stalled on the mean.** Every row of `pinneapple_arena.fieldbench` now carries the
  `pred_spread` — the median ratio of the predicted spread to the reference's over cases and channels — and a row below
  `0.05` is flagged `stalled`: it is predicting a constant, whatever its relative L2 says. The flag goes to
  `metrics.json`, is marked `⚠` in `leaderboard.md` and gets a **Warnings** section in `report.md`. A stalled row on an
  easy field reports a *small* error, which is the most misleading number the table could carry; it no longer passes
  silently.
