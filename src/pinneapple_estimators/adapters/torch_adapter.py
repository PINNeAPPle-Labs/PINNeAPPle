"""The neural adapter: an already-trained ``nn.Module`` behind the estimator contract, without a training loop (#1950).

The neural half of the library already has trainers, schedulers and callbacks, and this adapter deliberately does not
use them. Handing a `torch` module to the contract means passing the two callables the backend actually needs:

    est = TorchEstimator(model, predict_fn=lambda m, x: m(x).detach().numpy(),
                         fit_fn=lambda m, X, y: train_my_way(m, X, y),
                         capabilities=EstimatorCapabilities(differentiable=True, multi_output=True),
                         target_names=("nu_avg",), target_units={"nu_avg": "1"})
    est.fit(X, y)

``fit_fn`` is optional. Without it the adapter wraps a module that is already trained, which is the common case when a
PINNeAPPle trainer produced it and the caller only wants the artifact, the metadata and the batch inference.

``predict_fn`` is what keeps autograd out of the contract: the adapter converts its result to a NumPy array, so a
differentiable estimator is differentiable *through* ``model``, not through ``Estimator.predict``.
:meth:`predict_tensor` is the differentiable door, and it is separate on purpose.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ..base import BaseEstimator
from ..protocol import EstimatorCapabilities


class TorchEstimator(BaseEstimator):
    """``module`` is any ``torch.nn.Module``; the adapter owns nothing but the wrapping.

    The default ``predict_fn`` calls the module in ``eval()`` mode under ``torch.no_grad()`` and stacks the batches,
    which is right for a model whose forward returns a tensor. A module whose forward returns a tuple, a dict or a
    transformed object needs its own ``predict_fn`` -- the adapter will not guess which element of a tuple is the
    answer.
    """

    kind = "torch"
    default_capabilities = EstimatorCapabilities(
        differentiable=True, multi_output=True, uncertainty=False, categorical=False,
        incremental=False, batch_predict=True)

    def __init__(self, module: Any, *, predict_fn: Callable[[Any, Any], Any] | None = None,
                 fit_fn: Callable[[Any, np.ndarray, np.ndarray], Any] | None = None,
                 capabilities: EstimatorCapabilities | None = None, batch_size: int = 4096,
                 trainable: bool = True,
                 seed: int | None = None, feature_names: Sequence[str] | None = None,
                 target_names: Sequence[str] | None = None, feature_units: dict[str, str] | None = None,
                 target_units: dict[str, str] | None = None) -> None:
        super().__init__(seed=seed, feature_names=feature_names, target_names=target_names,
                         feature_units=feature_units, target_units=target_units)
        self.module = module
        self.predict_fn = predict_fn or _default_predict
        self.fit_fn = fit_fn
        self.trainable = bool(trainable)
        self._capabilities = capabilities or self.default_capabilities
        self.batch_size = int(batch_size)

    @property
    def capabilities(self) -> EstimatorCapabilities:
        return self._capabilities

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.fit_fn is not None:
            self.fit_fn(self.module, X, y)
            return
        if self.trainable:
            raise RuntimeError(
                "this TorchEstimator is trainable but has no fit_fn: pass fit_fn= to train through the adapter, or "
                "construct it with trainable=False to register a module that is already trained.")
        # trainable=False: the module arrived trained from a PINNeAPPle trainer, and fit() only registers the shapes
        # so that the metadata and the artifact describe the data the model is meant for.

    def _predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.module.eval()
        rows: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X), self.batch_size):
                chunk = torch.as_tensor(X[start:start + self.batch_size], dtype=torch.float32)
                out = np.asarray(self.predict_fn(self.module, chunk), dtype=np.float64)
                rows.append(out.reshape(len(chunk), -1))
        return np.concatenate(rows, axis=0)

    def predict_tensor(self, x: Any) -> Any:
        """``predict`` without the ``no_grad`` and without the NumPy round trip -- the differentiable path.

        Only meaningful when :attr:`capabilities.differentiable`. It is a separate method because a caller that
        backpropagates into its input must not receive a detached array by accident.
        """
        if not self.capabilities.differentiable:
            raise RuntimeError(f"{self.kind} declares differentiable=False; use predict()")
        self._require_fitted()
        return self.predict_fn(self.module, x)

    def _notes(self) -> dict[str, Any]:
        return {"module": type(self.module).__name__,
                "batch_size": self.batch_size,
                "trains_through_adapter": self.fit_fn is not None,
                "parameters": int(sum(p.numel() for p in getattr(self.module, "parameters", lambda: [])()))}


def _default_predict(module: Any, x: Any) -> Any:
    out = module(x)
    if isinstance(out, dict):
        raise TypeError(
            "the module returned a dict, so the adapter cannot know which entry is the prediction. Pass "
            "predict_fn=lambda m, x: m(x)['<key>'].")
    if isinstance(out, (tuple, list)):
        raise TypeError(
            f"the module returned a {type(out).__name__} of {len(out)} entries, so the adapter cannot know which "
            "one is the prediction. Pass predict_fn=.")
    return out
