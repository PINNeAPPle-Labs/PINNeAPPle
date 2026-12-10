`pinneapple_estimators` gives classical and neural models one contract -- `fit`, `predict`, `save`, `load`, plus a
declared capability set and a metadata manifest -- so that a gradient-boosted thermal model and a trained network are
interchangeable to a caller without either owning a training loop. `check_estimator` is the compatibility suite an
adapter has to pass; `EstimatorRegistry` names every family with the module it needs and refuses a missing one with
the extra to install (`pinneapple[ml]`) and the list of families that work.
