- **Behavior:** Surrogate convergence reports no longer claim a tenfold loss
  reduction from an all-zero history or a flat tail when loss changes from zero.
  A single recorded epoch explicitly has insufficient convergence evidence;
  undefined comparison ratios are reported as null. Existing optimization,
  numerical validation, and ordinary report thresholds are unchanged.
