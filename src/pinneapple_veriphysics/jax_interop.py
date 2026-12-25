"""Framework-independent JAX parameter PyTree bridge to VeriPhysics.

Flax variables, Equinox array parameters, pure JAX dictionaries and other
PyTrees can be adapted by supplying their actual per-point apply function.
No package-specific API or model serialization is assumed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .model_adapter import PhysicsModel, from_jax


def jax_point_model(
    apply: Callable[[Any, Any], Any],
    params: Any,
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    units: Mapping[str, str] | None = None,
    source: str = "",
) -> PhysicsModel:
    """Adapt explicit array PyTree parameters and a native point function.

    The function must map (params, point[d]) to exactly (m,), or a scalar
    for a single output. A new call creates a separately bound parameter
    snapshot. Host prediction/Jacobian uses the existing from_jax adapter;
    numerical finite-difference comparison is available via check_model.
    No backend package is inferred or installed.
    """
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError("jax_point_model requires optional JAX") from exc
    if not callable(apply) or not input_names or not output_names:
        raise ValueError("an apply function and nonempty input/output declarations are required")
    ins, outs = tuple(input_names), tuple(output_names)
    # Snapshot leaves as immutable arrays; the Python PyTree structure is
    # rebuilt as well, so caller mutations do not alter a recorded model.
    frozen = jax.tree.map(lambda leaf: jnp.array(leaf, copy=True), params)

    def point(x):
        if x.shape != (len(ins),):
            raise ValueError(f"expected point shape {(len(ins),)}, got {x.shape}")
        y = jnp.asarray(apply(frozen, x))
        if y.ndim == 0 and len(outs) == 1:
            y = y.reshape(1)
        if y.shape != (len(outs),):
            raise ValueError(f"expected output shape {(len(outs),)}, got {y.shape}")
        return y

    return from_jax(point, input_names=ins, output_names=outs, units=units, source=source)
