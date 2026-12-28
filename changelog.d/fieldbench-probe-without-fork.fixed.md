- `pinneapple_arena.fieldbench` can now be imported on Windows. It failed on `import resource`, a Unix-only module; the
  memory figures come from the Windows API there.
- `fieldbench` reports `rss_delta_bytes` as `None` when the memory of the process could not be read, instead of 0.
- `fieldbench.tabular.probe_family` now works where `fork` does not exist (Windows). The trial fit runs in a new
  interpreter there, so a fit that hangs or a library that crashes is still reported as an unavailable model instead of
  stopping the benchmark.
