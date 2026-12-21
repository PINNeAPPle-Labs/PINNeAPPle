"""Optional upstream models. No weights or external imports at module load."""
from importlib import import_module

_MODELS = {
    "p3d_s": ("p3d_surrogate", "P3D_S"),
    "tadpole": ("tadpole.model.autoencoder", "TadpoleAutoencoder"),
    "tadpole_encoder": ("tadpole.model.encoder", "TadpoleEncoder"),
    "smart": ("physicsnemo.experimental.models.smart", "SMART"),
    "isla": ("physicsnemo.experimental.models.isla", "ISLA"),
}


def build_3d(name, **kwargs):
    """Construct a native trainable module, preserving its forward signature."""
    if name not in _MODELS:
        raise ValueError(f"Choose one of {sorted(_MODELS)}")
    module, symbol = _MODELS[name]
    try:
        factory = getattr(import_module(module), symbol)
    except (ImportError, AttributeError) as exc:
        raise ImportError(f"{name} needs {module}.{symbol}: {exc}") from exc
    return factory(**kwargs)


def volume_forward(model, fields):
    """Return a differentiable dense field for P3D or Tadpole autoencoder."""
    if fields.ndim != 5:
        raise ValueError("Expected [batch, channels, depth, height, width]")
    result = model(fields)
    y = getattr(result, "sample", result)
    if y.ndim != 5 or y.shape[0] != fields.shape[0] or y.shape[2:] != fields.shape[2:]:
        raise ValueError("Output batch or grid differs from input")
    return y


def online_pairs(simulate, initial, steps):
    """Stream successive fields from a solver without storing a trajectory.

    Accept NumPy arrays or torch tensors. Each solver step gets a private copy.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    tensor = hasattr(initial, "detach")
    state = initial.detach() if tensor else initial.copy()
    for _ in range(steps):
        target = simulate(state.clone() if tensor else state.copy())
        if tensor:
            target = target.detach()
        if target.shape != state.shape:
            raise ValueError("Solver changed field shape")
        previous, state = state, target.clone() if tensor else target.copy()
        yield previous, target
