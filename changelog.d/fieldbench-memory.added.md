- **The leaderboard ranks accuracy beside cost.** `pinneapple_arena.fieldbench.memory` measures three numbers per
  trial — the weights, the training footprint (the four copies a step holds) and the resident-set change across
  the run — and `train_field_model` records them beside `train_seconds` and `latency_ms`. The table gains
  `latency (ms)` and `memory (MB)` columns, so a row that is 3% more accurate and ten times larger is visible as
  that instead of as a win.

- `rss_delta_bytes` is named for what it measures. The allocator does not return memory to the operating system,
  so a trial that runs after a larger one can show a delta near zero: it is a **lower bound on the peak**, not
  the peak, and the field name says so rather than inviting the reader to assume otherwise.

- `peak_rss_bytes` closes the `ru_maxrss` trap: bytes on macOS, kilobytes on Linux.
