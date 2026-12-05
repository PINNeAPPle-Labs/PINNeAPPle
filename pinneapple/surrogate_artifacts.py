"""Versioned spatial-model artifacts. Native scalar codecs are not yet supported."""
import hashlib
import json
from pathlib import Path
import numpy as np


def save_spatial(handle, destination):
    import torch
    if handle.architecture not in ("gnn", "unet"):
        raise NotImplementedError("Persistence currently supports GNN and U-Net")
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    row = handle.dataset.partitions["train"][0]
    x, y = handle.adapter._sample(row)
    if handle.architecture == "unet":
        config = {"in_channels": x.shape[1], "out_channels": y.shape[1]}
    else:
        config = {"node_in_dim": x.x.shape[-1], "out_dim": y.shape[-1],
                  "pos_dim": x.pos.shape[-1], "use_pos": True}
    weights = root / "weights.pt"
    torch.save({k: v.detach().cpu() for k,v in handle.model.state_dict().items()}, weights)
    normalizer = handle.dataset.normalizer
    meta = {"format_version": 1, "architecture": handle.architecture,
            "config": config, "mean": normalizer.mean.tolist(),
            "scale": normalizer.scale.tolist(), "training": handle.info(),
            "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    (root / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    return root


def load_spatial(destination, *, device="cpu"):
    """Restore network and normalizer; historical verification is not a new approval."""
    import torch
    from .field_preprocessing import Normalizer
    root = Path(destination)
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if meta["format_version"] != 1:
        raise ValueError("Unsupported artifact version")
    weights = root / "weights.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != meta["weights_sha256"]:
        raise ValueError("Weight checksum mismatch")
    if meta["architecture"] == "unet":
        from pinneapple_neural.architectures.convolutions.unet import UNet2d as Model
    elif meta["architecture"] == "gnn":
        from pinneapple_neural.architectures.graphnn.mesh_graph_net import MeshGraphNet as Model
    else:
        raise ValueError("Unsupported architecture")
    mean, scale = np.asarray(meta["mean"]), np.asarray(meta["scale"])
    if mean.ndim != 1 or mean.shape != scale.shape or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid normalizer")
    model = Model(**meta["config"])
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), Normalizer(mean, scale), meta
