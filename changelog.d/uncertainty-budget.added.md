- **`pinneapple_analysis.uncertainty.gum`: the uncertainty budget, GUM-compatible where it is arithmetic.**
  Independent contributions combine as the root sum of squares of their sensitivity-weighted standard
  uncertainties, and the expanded uncertainty is that value times a coverage factor taken from the normal
  distribution when the degrees of freedom are large and from Student's t when they are small — the GUM's own
  rule (G.3-G.4), not a convenience. The budget table orders the sources by their share, because the first row
  is the one worth attacking.

- A **correlated** budget is refused rather than approximated: the covariance terms are not in the arguments,
  and a number computed without them is smaller than the truth, which is the wrong direction for an uncertainty
  to be wrong in.
