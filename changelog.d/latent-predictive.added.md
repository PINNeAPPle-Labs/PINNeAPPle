`pinneapple_neural.architectures.latent_predictive`: a latent-predictive
(JEPA-style) architecture for time series -- an online GRU encoder, an
EMA target encoder that never receives gradients, a predictor in latent space,
and the VICReg variance/covariance guards against embedding collapse, each
reported separately. `encode()` is the representation a downstream head is fitted
on, so the self-supervised stage never sees a label.
