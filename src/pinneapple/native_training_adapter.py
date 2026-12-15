"""Native scalar-field adapter for shared discretizations and explicit case inputs."""

import numpy as np


class NativeScalarAdapter:
    def __init__(
        self, method, *, case_inputs, normalizer, grid_shape=(), coords=None, pde=None, options=None
    ):
        if method not in ("fno", "deeponet", "deeponet_hybrid", "pinn", "mlp"):
            raise ValueError("Unsupported native scalar candidate")
        self.method = method
        self.case_inputs = case_inputs
        self.normalizer = normalizer
        self.grid_shape = tuple(grid_shape)
        self.coords = None if coords is None else np.asarray(coords, dtype=float)
        self.pde = pde
        self.options = dict(options or {})
        if normalizer.mean.size != 1:
            raise ValueError("Native adapter currently supports scalar fields only")
        if method == "fno" and (len(self.grid_shape) not in (1, 2) or min(self.grid_shape) < 2):
            raise ValueError("FNO requires a shared 1D or 2D grid")
        if method in ("deeponet", "deeponet_hybrid", "pinn") and (
            self.coords is None or self.coords.ndim != 2 or not np.isfinite(self.coords).all()
        ):
            raise ValueError("A finite shared coordinate array is required")
        if method == "pinn" and pde is None:
            raise ValueError("PINN requires a native PDE declaration")

    def _arrays(self, records):
        X, Y = [], []
        for row in records:
            x = np.asarray(self.case_inputs[row["case_id"]], dtype=float)
            if x.ndim != 1 or not x.size or not np.isfinite(x).all():
                raise ValueError("Expected finite case conditioning vector")
            y = np.asarray(row["fields"])
            if row["representation"] == "grid":
                if y.shape[0] != 1 or (self.grid_shape and y.shape[1:] != self.grid_shape):
                    raise ValueError("Inconsistent scalar grid shape")
            elif row["representation"] == "points":
                if (
                    y.ndim != 2
                    or y.shape[1] != 1
                    or self.coords is None
                    or not np.array_equal(row["coordinates"], self.coords)
                ):
                    raise ValueError("Expected identical shared point coordinates")
            else:
                raise ValueError("Unsupported representation for native scalar adapter")
            if self.coords is not None and y.size != len(self.coords):
                raise ValueError("Field and shared coordinate sizes disagree")
            X.append(x)
            Y.append(y.reshape(-1) * self.normalizer.scale[0] + self.normalizer.mean[0])
        return np.stack(X), np.stack(Y)

    def fit(self, *, train, validation, seed, budget_seconds):
        from pinneapple_analysis.cost.equal_budget import ComputeBudget
        from pinneapple_analysis.surrogate.methods import CANDIDATES, TrainContext

        Xtr, Ytr = self._arrays(train)
        Xva, Yva = self._arrays(validation)
        ctx = TrainContext(
            Xtr=Xtr,
            Ytr=Ytr,
            Xva=Xva,
            Yva=Yva,
            budget=ComputeBudget(wall_s=budget_seconds),
            seed=seed,
            grid_shape=self.grid_shape,
            coords=self.coords,
            pde=self.pde,
            options=self.options,
        )
        return CANDIDATES[self.method].fit(ctx)

    def evaluate(self, model, *, test, normalizer):
        if normalizer is not self.normalizer:
            raise ValueError("Adapter must use dataset normalizer")
        X, Y = self._arrays(test)
        prediction = np.asarray(model.predict(X))
        if prediction.shape != Y.shape or not np.isfinite(prediction).all():
            raise ValueError("Invalid model predictions")
        error = prediction - Y
        denominator = np.linalg.norm(Y)
        return {
            "rmse": float(np.sqrt(np.mean(error**2))),
            "relative_l2": float(np.linalg.norm(error) / denominator) if denominator else None,
            "test_cases": len(X),
        }

    def predict_case(self, model, row, normalizer):
        if normalizer is not self.normalizer:
            raise ValueError("Normalizer mismatch")
        X, Y = self._arrays([row])
        p = np.asarray(model.predict(X))
        if p.shape != Y.shape or not np.isfinite(p).all():
            raise ValueError("Invalid prediction")
        shape = np.asarray(row["fields"]).shape
        return p[0].reshape(shape), Y[0].reshape(shape)
