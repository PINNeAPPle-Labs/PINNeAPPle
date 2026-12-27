- **Behavior:** Split artifact metadata validation rejects duplicate row indices
  within any one partition rather than silently deduplicating them. Existing
  overlap, range, coverage, row-count and digest checks are preserved.
