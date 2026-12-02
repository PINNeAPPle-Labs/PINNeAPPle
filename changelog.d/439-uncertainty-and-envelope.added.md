- **A prediction from a learned model carries its interval and its domain** (#439, #440). Four uncertainty heads
  (`pinneapple_analysis.uncertainty.heads`): deep ensembles, MC dropout, split conformal with the finite-sample
  quantile, and Gaussian intervals where a GP exists, all returning `(mean, std)` through one interface; variance and
  temperature scaling (`uncertainty.recalibration`) bring a miscalibrated model back inside the tolerance band, with
  the weighted quantile used for the heteroscedastic case. `GuardedPredictor`
  (`uncertainty.prediction`) is the single `predict()` contract: a value, an interval, and an in-domain flag from the
  training envelope (box, convex hull, Mahalanobis distance), refusing or calling an attached solver fallback outside
  it, with one audit record per fallback. The lab's curation now reads a measured `kind="uncertainty"` check as the
  uncertainty stage of the trust card, and a learned model needs a passing one for tier A.
