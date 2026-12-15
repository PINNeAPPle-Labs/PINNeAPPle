"""One MLP and its derivatives, written once over two autodiff engines: ``JaxMLEngine`` and ``TorchMLEngine``.

The multi-backend question is not "how do I run a torch model on JAX" -- it is "where does the engine get named". This
module is the answer used by the training backends: the network *forward pass* is written once, against five
primitives (`xp.cos`, `xp.sin`, `xp.tanh`, `concatenate`, `matmul`), and each engine supplies them plus the two
things that are genuinely different between torch and jax:

* **the derivatives** -- ``jac_hess`` returns the network's Jacobian and Hessian per point, from ``jax.jacfwd`` on one
  side and ``torch.func.jacfwd`` on the other. Same transform, same forward-mode rule, same numbers.
* **the value-and-gradient of a scalar loss** -- ``value_and_grad`` returns ``(total, terms, grads)`` as numpy, which
  is what makes the two engines comparable element by element instead of merely "both trained something".

Everything above this file (the residual, the loss weights, the training loop) is engine-agnostic: a PDE residual
written against :class:`MLEngine` runs on either engine without a branch, and
:mod:`pinneapple_neural.backend_parity` holds the two to the same numbers.

The parameter layout is the flat dictionary the JAX backend saves to ``.npz`` -- ``embed_b`` (optional), then
``layer{i}_w`` / ``layer{i}_b`` for each layer -- so an artifact, a parity check and a torch evaluation all read the
same tree. Float64 is the default dtype on both engines: agreement at 1e-12 is a claim you can only make in double
precision, and the JAX trainer is the one place that opts into float32 on purpose (for speed, at the protocol's
budget).

    from pinneapple_neural.residual_engines import get_engine

    params = get_engine("torch").params_from_numpy({"layer0_w": W, "layer0_b": b, ...})
    jac, hess = get_engine("torch").jac_hess(params, X)      # (N, F, D) and (N, F, D, D)
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ["ENGINES", "JaxMLEngine", "MLEngine", "TorchMLEngine", "get_engine", "n_layers_of"]


def n_layers_of(params: Mapping[str, Any]) -> int:
    """How many weight matrices the parameter tree carries (``embed_b`` is an embedding, not a layer)."""
    n = sum(1 for k in params if str(k).endswith("_w") and not str(k).startswith("embed"))
    if n == 0:
        raise ValueError(f"no layer weights in the parameter dictionary (keys: {sorted(map(str, params))})")
    return n


class MLEngine:
    """A tanh MLP with an optional fixed Fourier embedding, and the derivatives of that MLP.

    Subclasses supply ``xp`` (the engine's numpy-like module), :meth:`concatenate`, :meth:`asarray`, the two
    derivative transforms, and :meth:`value_and_grad`. The forward pass is written here, once, so the two engines
    cannot drift apart in the arithmetic that the parity check is supposed to be testing.
    """

    name: str = ""
    xp: Any = None

    # -- primitives the subclasses implement -----------------------------------------------------------------
    def asarray(self, x: Any, dtype: Any = None) -> Any:
        raise NotImplementedError

    def to_numpy(self, x: Any) -> np.ndarray:
        raise NotImplementedError

    def concatenate(self, arrays: Sequence[Any], axis: int = -1) -> Any:
        raise NotImplementedError

    def params_from_numpy(self, tree: Mapping[str, Any]) -> dict[str, Any]:
        """The flat parameter dictionary in this engine's arrays, at the engine's default dtype."""
        return {str(k): self.asarray(v) for k, v in tree.items()}

    def params_to_numpy(self, params: Mapping[str, Any]) -> dict[str, np.ndarray]:
        return {str(k): np.asarray(self.to_numpy(v)) for k, v in params.items()}

    def jac_hess(self, params: Mapping[str, Any], x: Any) -> tuple[Any, Any]:
        """``(N, F, D)`` Jacobian and ``(N, F, D, D)`` Hessian of the network at each row of ``x``."""
        raise NotImplementedError

    def value_and_grad(self, loss_fn: Callable[[Mapping[str, Any], Any], Any], params: Mapping[str, Any],
                       x: Any) -> tuple[float, dict[str, float], dict[str, np.ndarray]]:
        """``(total, terms, grads)`` of ``loss_fn`` at ``params``, as numpy, so two engines compare directly."""
        raise NotImplementedError

    # -- the network, written once ---------------------------------------------------------------------------
    def forward(self, params: Mapping[str, Any], x: Any) -> Any:
        """``(N, D) -> (N, F)``: optional Fourier embedding, ``n-1`` tanh layers, one linear layer.

        ``embed_b`` makes the input go through ``[cos(2 pi x B), sin(2 pi x B)]`` with ``B`` fixed -- the same
        embedding the registry's ``modified_mlp`` uses -- which is what lets a plain tanh stack fit an oscillatory
        field at a small budget.
        """
        n = n_layers_of(params)
        h = x
        if "embed_b" in params:
            proj = h @ params["embed_b"]
            h = self.concatenate([self.xp.cos(2.0 * np.pi * proj), self.xp.sin(2.0 * np.pi * proj)], axis=-1)
        for i in range(n - 1):
            h = self.xp.tanh(h @ params[f"layer{i}_w"] + params[f"layer{i}_b"])
        return h @ params[f"layer{n - 1}_w"] + params[f"layer{n - 1}_b"]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class JaxMLEngine(MLEngine):
    """JAX as the engine: ``jax.jacfwd`` twice for the Hessian, ``vmap`` over the points, ``jit`` where it is used."""

    name = "jax"

    def __init__(self) -> None:
        import jax

        jax.config.update("jax_enable_x64", True)          # float64, so agreement with torch is a real number
        import jax.numpy as jnp

        self._jax = jax
        self.xp = jnp
        self.dtype = jnp.float64

    def asarray(self, x: Any, dtype: Any = None) -> Any:
        return self.xp.asarray(x, dtype=dtype or self.dtype)

    def to_numpy(self, x: Any) -> np.ndarray:
        return np.asarray(x)

    def concatenate(self, arrays: Sequence[Any], axis: int = -1) -> Any:
        return self.xp.concatenate(list(arrays), axis=axis)

    def jac_hess(self, params: Mapping[str, Any], x: Any) -> tuple[Any, Any]:
        jax = self._jax

        def one(z: Any) -> Any:
            return self.forward(params, z[None, :])[0]

        return jax.vmap(jax.jacfwd(one))(x), jax.vmap(jax.jacfwd(jax.jacfwd(one)))(x)

    def value_and_grad(self, loss_fn: Callable[[Mapping[str, Any], Any], Any], params: Mapping[str, Any],
                       x: Any) -> tuple[float, dict[str, float], dict[str, np.ndarray]]:
        (total, terms), grads = self._jax.value_and_grad(loss_fn, has_aux=True)(params, x)
        return float(total), {str(k): float(v) for k, v in terms.items()}, \
            {str(k): np.asarray(v) for k, v in grads.items()}


class TorchMLEngine(MLEngine):
    """The same MLP on PyTorch, differentiated with ``torch.func`` (the ``vmap``/``jacfwd`` pair jax exposes)."""

    name = "torch"

    def __init__(self) -> None:
        import torch

        self._t = torch
        self.xp = torch
        self.dtype = torch.float64

    def asarray(self, x: Any, dtype: Any = None) -> Any:
        t = self._t
        if isinstance(x, t.Tensor):
            return x if dtype is None else x.to(dtype)
        # torch.tensor copies (a jax array's numpy view is read-only) and takes a torch dtype, which np.array does not
        return t.tensor(np.asarray(x) if not isinstance(x, np.ndarray) else x, dtype=dtype or self.dtype)

    def to_numpy(self, x: Any) -> np.ndarray:
        return x.detach().cpu().numpy() if isinstance(x, self._t.Tensor) else np.asarray(x)

    def concatenate(self, arrays: Sequence[Any], axis: int = -1) -> Any:
        return self._t.cat(list(arrays), dim=axis)

    def jac_hess(self, params: Mapping[str, Any], x: Any) -> tuple[Any, Any]:
        func = self._t.func

        def one(z: Any) -> Any:
            return self.forward(params, z[None, :])[0]

        return func.vmap(func.jacfwd(one))(x), func.vmap(func.jacfwd(func.jacfwd(one)))(x)

    def value_and_grad(self, loss_fn: Callable[[Mapping[str, Any], Any], Any], params: Mapping[str, Any],
                       x: Any) -> tuple[float, dict[str, float], dict[str, np.ndarray]]:
        leaves = {str(k): self.asarray(v).detach().clone().requires_grad_(True) for k, v in params.items()}
        total, terms = loss_fn(leaves, x)
        grads = self._t.autograd.grad(total, list(leaves.values()))
        return float(total.detach()), {str(k): float(v.detach()) for k, v in terms.items()}, \
            {str(k): self.to_numpy(g) for k, g in zip(leaves, grads, strict=True)}


#: The engines a residual can be written over, by name. ``torch`` is the reference: it is the engine the rest of the
#: library trains on, so a JAX number is compared against it and not the other way round.
ENGINES: dict[str, type] = {"jax": JaxMLEngine, "torch": TorchMLEngine}
_INSTANCES: dict[str, MLEngine] = {}


def get_engine(name: str) -> MLEngine:
    """The engine object for ``name`` (``"torch"`` or ``"jax"``), built once and reused.

    An unknown name is refused with the registered ones; a missing package raises ``ImportError`` naming it, because
    the engine cannot exist without its package and a caller comparing engines needs to know which one is absent.
    """
    key = str(name).strip().lower()
    if key not in ENGINES:
        raise KeyError(f"unknown engine {name!r}; registered: {sorted(ENGINES)}")
    if key not in _INSTANCES:
        try:
            _INSTANCES[key] = ENGINES[key]()
        except ImportError as exc:                          # pragma: no cover - depends on the machine
            raise ImportError(f"the {key!r} engine needs a package that is not installed: {exc}") from exc
    return _INSTANCES[key]
