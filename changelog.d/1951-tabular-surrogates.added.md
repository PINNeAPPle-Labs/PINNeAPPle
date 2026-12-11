`TabularEstimator` covers the shape an engineering table actually has: one independently fitted model per target,
categorical columns encoded once at `fit` (an unseen category arrives as `-1`, not an exception), missing values
imputed from the training rows, and `target_transform="log"` for a positive quantity spanning decades. `hist` needs
nothing beyond scikit-learn; the XGBoost, LightGBM and CatBoost families are behind `pip install pinneapple[ml]`.
