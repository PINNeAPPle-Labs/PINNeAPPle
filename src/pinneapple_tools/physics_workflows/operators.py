"""Adapters for upstream research code. Only load trusted local checkouts."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace


def build_mesh_operator(name, checkout, **config):
    """Construct a native module without putting upstream 'models' on sys.path."""
    sources = {
        "transolver3": ("models/Transolver_chunk_opt_matrix_mul.py", "Model"),
        "hno_airfrans": ("large_scale/airfrans/models/hno.py", "HNO"),
    }
    if name not in sources:
        raise ValueError(f"Expected one of {tuple(sources)}")
    relative, cls = sources[name]
    root = Path(checkout).resolve(strict=True)
    source = (root / relative).resolve(strict=True)
    if not source.is_relative_to(root):
        raise ValueError("Model source outside checkout")
    spec = spec_from_file_location(f"_pinneapple_{name}", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, cls)(**config)


def mesh_forward(model, name, features, *, positions=None, chunk_size=None):
    """One mesh [points, features] -> [points, outputs], preserving gradients."""
    import torch

    if features.ndim != 2 or not features.shape[0]:
        raise ValueError("Expected a nonempty point matrix")
    if name == "transolver3":
        if positions is not None:
            raise ValueError("Pack coordinates into Transolver-3 features")
        size = features.shape[0] if chunk_size is None else chunk_size
        if not isinstance(size, int) or size < 1:
            raise ValueError("Expected a positive chunk size")
        chunks = [part.unsqueeze(0) for part in features.split(size)]
        result = torch.cat(model(chunks, input_list=True, use_checkpoint=model.training), dim=1)[0]
    elif name == "hno_airfrans":
        if chunk_size is not None:
            raise ValueError("HNO uses a full mesh")
        if positions is None or positions.shape != (len(features), 2):
            raise ValueError("AirfRANS requires [points, 2] coordinates")
        result = model(SimpleNamespace(x=features, pos=positions))
    else:
        raise ValueError(name)
    if result.ndim != 2 or result.shape[0] != len(features):
        raise ValueError("Unexpected point output")
    return result


def onescience_fno(**config):
    """Build OneScience CFDBench Fno2d without changing caller RNG states."""
    import numpy as np
    import torch

    state = np.random.get_state()
    try:
        with torch.random.fork_rng():
            from onescience.models.cfdbench.fno.fno2d import Fno2d
    finally:
        np.random.set_state(state)
    return Fno2d(**config)


def grid_forward(model, fields, case_params, mask=None):
    if fields.ndim != 4 or fields.shape[0] != case_params.shape[0]:
        raise ValueError("Expected [batch, channels, height, width] and batched parameters")
    return model(inputs=fields, case_params=case_params, mask=mask)["preds"]


def pdeformer_grid(model, dag, *, t, x, y=(0.,), z=(0.,), inference=None, chunk_size=8192):
    """Use an already configured MindSpore model and equation DAG."""
    import numpy as np

    axes = tuple(np.asarray(a, dtype=np.float32) for a in (t, x, y, z))
    if any(a.ndim != 1 or not a.size or not np.isfinite(a).all() for a in axes):
        raise ValueError("Expected four nonempty finite coordinate vectors")
    if inference is None:
        from .bridges import cartesian
        result = cartesian(model, dag, *axes, chunk_size=chunk_size)
    else:
        result = np.asarray(inference(model, dag, *axes))
    if result.ndim != 5 or result.shape[:4] != tuple(map(len, axes)) or not np.isfinite(result).all():
        raise ValueError("Expected finite [t, x, y, z, variable] predictions")
    return result
