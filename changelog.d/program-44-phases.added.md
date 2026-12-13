- `docs/program/`: the 44-phase roadmap of the computational-engineering platform, with its audit
  (51 packages, 834 kLOC, the 129 validated methods, the three collection errors the suite still
  carries) and the dependency graph the implementation order follows. `scripts/program_status.py`
  reads `docs/program/status.json` and refuses a phase that claims `complete` while an acceptance
  criterion is unverified, has no evidence, or sits on a dependency that has not started.
