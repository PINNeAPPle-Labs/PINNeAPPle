"""Optional native SciML models, not numerical solvers or qualified labels.

The training inputs must already have been accepted by a physical data contract.
No Frontier dependency, runtime installation, fallback or fabricated predictions.
"""

from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from typing import Any

import numpy as np

VERSIONS = {
    "jax": "0.12.2",
    "equinox": "0.13.8",
    "optax": "0.2.9",
    "pdequinox": "0.1.2",
    "jinns": "1.10.2",
}


def _native(*names):
    modules = []
    for name in names:
        try:
            module = import_module(name)
            actual = version(name)
        except ImportError as exc:
            raise ImportError(f"Install optional {name}=={VERSIONS[name]}") from exc
        if actual != VERSIONS[name]:
            raise RuntimeError(
                f"{name}=={actual} is untested; expected {VERSIONS[name]}"
            )
        modules.append(module)
    return modules


def _array(x, name):
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x):
        raise ValueError(f"{name}: expected real numeric values")
    x = x.astype(np.float32)
    if not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name}: empty or nonfinite array")
    return x


def _integer(x, name, low, high):
    if (
        isinstance(x, bool)
        or not isinstance(x, (int, np.integer))
        or not low <= x <= high
    ):
        raise ValueError(f"{name}: expected integer in [{low}, {high}]")
    return int(x)


@dataclass(frozen=True)
class GridSurrogate:
    model: Any
    input_shape: tuple
    output_shape: tuple
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray
    diagnostics: dict

    def predict(self, inputs):
        """Return host values; use model directly for native JAX transformations."""
        x = _array(inputs, "inputs")
        if x.ndim != len(self.input_shape) + 1 or x.shape[1:] != self.input_shape:
            raise ValueError(
                "inputs must match the training batch's channel/grid shape"
            )
        jax, eqx = _native("jax", "equinox")
        out = np.asarray(jax.vmap(self.model)((x - self.x_mean) / self.x_scale))
        out = out * self.y_scale + self.y_mean
        if out.shape != (len(x), *self.output_shape) or not np.isfinite(out).all():
            raise RuntimeError("native surrogate returned invalid predictions")
        return out

    def save_weights(self, path):
        """Native Equinox leaf serialization; architecture and scales must accompany it."""
        (eqx,) = _native("equinox")
        eqx.tree_serialise_leaves(path, self.model)


def fit_pdequinox_fno(
    train_x,
    train_y,
    holdout_x,
    holdout_y,
    *,
    train_ids,
    holdout_ids,
    modes=4,
    width=8,
    blocks=2,
    steps=300,
    lr=0.003,
    seed=0,
    boundary="periodic",
):
    """Fit actual PDEquinox ClassicFNO on channel-first, uniform 1-3D grids.

    Each id names an independent physical group, not a grid cell. Holdout never
    enters scaling, gradients or early stopping. The periodic boundary mode is
    a model architectural choice, not proof of a physically enforced BC.
    """
    x, y, hx, hy = [
        _array(a, n)
        for a, n in zip(
            (train_x, train_y, holdout_x, holdout_y),
            ("train_x", "train_y", "holdout_x", "holdout_y"),
            strict=True,
        )
    ]
    if not 3 <= x.ndim <= 5 or y.ndim != x.ndim or x.shape[0] != y.shape[0]:
        raise ValueError("expected [batch, channels, spatial...] paired data")
    if (
        x.shape[2:] != y.shape[2:]
        or hx.shape[1:] != x.shape[1:]
        or hy.shape[1:] != y.shape[1:]
        or len(hx) != len(hy)
    ):
        raise ValueError("grid or channel mismatch")
    ids, hid = tuple(train_ids), tuple(holdout_ids)
    if (
        len(ids) != len(x)
        or len(hid) != len(hx)
        or any(not isinstance(i, str) or not i.strip() for i in ids + hid)
    ):
        raise ValueError("one nonempty physical-group string per case required")
    if set(ids) & set(hid):
        raise ValueError("group leakage between train and holdout")

    def case_hash(a):
        return sha256(np.ascontiguousarray(np.where(a == 0, 0, a)).tobytes()).digest()

    if {case_hash(a) for a in x} & {case_hash(a) for a in hx}:
        raise ValueError("identical inputs in train and holdout")
    modes = _integer(modes, "modes", 1, min(x.shape[2:]) // 2)
    width = _integer(width, "width", 2, 256)
    blocks = _integer(blocks, "blocks", 1, 16)
    steps = _integer(steps, "steps", 1, 100000)
    seed = _integer(seed, "seed", 0, 2**31 - 1)
    if boundary != "periodic":
        raise ValueError("validated FNO contract is periodic only")
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be positive and finite")
    jax, eqx, optax, pdeqx = _native("jax", "equinox", "optax", "pdequinox")
    import jax.numpy as jnp

    axes = (0, *range(2, x.ndim))
    xm, xs = x.mean(axis=axes, keepdims=True), x.std(axis=axes, keepdims=True)
    ym, ys = y.mean(axis=axes, keepdims=True), y.std(axis=axes, keepdims=True)
    xs, ys = np.where(xs > 0, xs, 1), np.where(ys > 0, ys, 1)
    xn, yn = jnp.asarray((x - xm) / xs), jnp.asarray((y - ym) / ys)
    model = pdeqx.arch.ClassicFNO(
        x.ndim - 2,
        x.shape[1],
        y.shape[1],
        hidden_channels=width,
        num_modes=modes,
        num_blocks=blocks,
        boundary_mode=boundary,
        key=jax.random.PRNGKey(seed),
    )
    optimizer = optax.adam(float(lr))
    state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def update(model, state):
        loss, grad = eqx.filter_value_and_grad(
            lambda m: jnp.mean((jax.vmap(m)(xn) - yn) ** 2)
        )(model)
        updates, state = optimizer.update(
            grad, state, eqx.filter(model, eqx.is_inexact_array)
        )
        return eqx.apply_updates(model, updates), state, loss

    for _ in range(steps):
        model, state, loss = update(model, state)
    if not np.isfinite(float(loss)):
        raise RuntimeError("nonfinite native training loss")
    pred = np.asarray(jax.vmap(model)((hx - xm) / xs)) * ys + ym
    if pred.shape != hy.shape or not np.isfinite(pred).all():
        raise RuntimeError("invalid native holdout predictions")
    rmse = float(np.sqrt(np.mean((pred - hy) ** 2)))
    baseline = np.broadcast_to(ym, hy.shape)
    diagnostics = dict(
        backend="PDEquinox ClassicFNO",
        version=VERSIONS["pdequinox"],
        train_cases=len(x),
        holdout_cases=len(hx),
        train_groups=len(set(ids)),
        holdout_groups=len(set(hid)),
        steps=steps,
        train_loss=float(loss),
        holdout_rmse=rmse,
        mean_baseline_rmse=float(np.sqrt(np.mean((baseline - hy) ** 2))),
        scope="research surrogate; no physical or industrial qualification",
    )
    return GridSurrogate(model, x.shape[1:], y.shape[1:], xm, xs, ym, ys, diagnostics)


def fit_jinns_poisson(
    source, *, left=0.0, right=0.0, points=64, steps=1500, width=16, lr=0.003, seed=0
):
    """Native Jinns PINN for -u''=source(x), 0<x<1, specified end values.

    Source is a user-owned JAX-differentiable scalar callable (not remote code).
    Fixed unit interval, dimensionless; hard endpoint transform. Independent
    residual probe grid is not used in training. No solver certification.
    """
    points = _integer(points, "points", 8, 4096)
    steps = _integer(steps, "steps", 1, 100000)
    width = _integer(width, "width", 2, 256)
    seed = _integer(seed, "seed", 0, 2**31 - 1)
    if not callable(source) or not np.isfinite([left, right, lr]).all() or lr <= 0:
        raise ValueError(
            "source must be callable; endpoints/LR must be finite, LR positive"
        )
    jax, eqx, optax, jinns = _native("jax", "equinox", "optax", "jinns")
    import jax.numpy as jnp

    def transform(x, value, params):
        s = x[0]
        return left * (1 - s) + right * s + s * (1 - s) * value

    nn, p = jinns.nn.PINN_MLP.create(
        eq_type="PDEStatio",
        eqx_network=eqx.nn.MLP(
            1, 1, width, 2, activation=jax.nn.tanh, key=jax.random.PRNGKey(seed)
        ),
        output_transform=transform,
    )
    params = jinns.parameters.Params(nn_params=p)

    def scalar(p, x):
        return jnp.asarray(nn(jnp.atleast_1d(x), p)).reshape(())

    def residual(p, x):
        return -jax.grad(jax.grad(lambda v: scalar(p, v)))(x) - source(x)

    x = (jnp.arange(points) + 0.5) / points
    f = jax.vmap(source)(x)
    if f.shape != x.shape or not np.isfinite(np.asarray(f)).all():
        raise ValueError("source must return one finite scalar per point")
    optimizer = optax.adam(float(lr))
    state = optimizer.init(eqx.filter(params, eqx.is_inexact_array))

    @eqx.filter_jit
    def update(p, state):
        loss, grad = eqx.filter_value_and_grad(
            lambda q: jnp.mean(jax.vmap(lambda z: residual(q, z))(x) ** 2)
        )(p)
        upd, state = optimizer.update(grad, state, eqx.filter(p, eqx.is_inexact_array))
        return eqx.apply_updates(p, upd), state, loss

    for _ in range(steps):
        params, state, loss = update(params, state)
    probe = jnp.linspace(0.0, 1.0, 2 * points + 2)
    u = np.asarray(jax.vmap(lambda z: scalar(params, z))(probe))
    r = np.asarray(jax.vmap(lambda z: residual(params, z))(probe))
    if not np.isfinite(np.r_[u, r, float(loss)]).all():
        raise RuntimeError("nonfinite native PINN output")
    return dict(
        model=nn,
        params=params,
        x=np.asarray(probe),
        u=u,
        residual=r,
        diagnostics=dict(
            backend="Jinns PINN_MLP",
            version=VERSIONS["jinns"],
            steps=steps,
            train_loss=float(loss),
            probe_residual_max=float(np.max(np.abs(r))),
            boundary_error=float(max(abs(u[0] - left), abs(u[-1] - right))),
            scope="dimensionless manufactured research problem",
        ),
    )
