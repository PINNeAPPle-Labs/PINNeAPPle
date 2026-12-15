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
        config = {
            "node_in_dim": x.x.shape[-1],
            "out_dim": y.shape[-1],
            "pos_dim": x.pos.shape[-1],
            "use_pos": True,
        }
    weights = root / "weights.pt"
    torch.save({k: v.detach().cpu() for k, v in handle.model.state_dict().items()}, weights)
    normalizer = handle.dataset.normalizer
    meta = {
        "format_version": 1,
        "architecture": handle.architecture,
        "config": config,
        "mean": normalizer.mean.tolist(),
        "scale": normalizer.scale.tolist(),
        "training": handle.info(),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    from dataclasses import asdict

    from .geometry_features import GraphFeatures

    features = getattr(handle.adapter, "graph_features", None)
    if isinstance(features, GraphFeatures):
        meta["graph_features"] = asdict(features)
    if handle.architecture == "gnn":
        from .geometry_applicability import fit_envelope

        meta["geometry_envelope"] = fit_envelope(handle.dataset.partitions["train"])
    report = getattr(handle, "verification_report", None)
    if report is not None:
        evidence = json.dumps(report, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
        (root / "verification.json").write_bytes(evidence)
        meta["verification_sha256"] = hashlib.sha256(evidence).hexdigest()
    (root / "manifest.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8"
    )
    return root


def load_spatial(destination, *, device="cpu"):
    """Restore network and normalizer; historical verification is not a new approval."""
    import torch

    from .field_preprocessing import Normalizer

    root = Path(destination)
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if meta["format_version"] != 1:
        raise ValueError("Unsupported artifact version")
    if "verification_sha256" in meta:
        evidence = (root / "verification.json").read_bytes()
        if hashlib.sha256(evidence).hexdigest() != meta["verification_sha256"]:
            raise ValueError("Verification evidence checksum mismatch")
        meta["historical_verification"] = json.loads(evidence)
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
    if (
        mean.ndim != 1
        or mean.shape != scale.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("Invalid normalizer")
    model = Model(**meta["config"])
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), Normalizer(mean, scale), meta


class LoadedSpatialModel:
    """Inference-only handle for explicitly prepared, target-free inputs."""

    def __init__(self, network, normalizer, metadata, device):
        self.network = network
        self.normalizer = normalizer
        self.metadata = metadata
        self.device = device
        self.architecture = metadata["architecture"]

    def info(self):
        return {
            "architecture": self.architecture,
            "verification_status": "NOT_EVALUATED",
            "historical_training": self.metadata["training"],
        }

    def predict(self, inputs, *, coordinates=None, edges=None):
        import torch

        x = torch.as_tensor(inputs, dtype=torch.float32, device=self.device)
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite inputs")
        config = self.metadata["config"]
        if self.architecture == "unet":
            if x.ndim != 3 or x.shape[0] != config["in_channels"] or min(x.shape[1:]) < 8:
                raise ValueError("Expected channel-first 2D input")
            batch = x[None]
        else:
            from pinneapple_neural.architectures.graphnn.base import GraphBatch

            pos = torch.as_tensor(coordinates, dtype=torch.float32, device=self.device)
            edge = np.asarray(edges)
            if (
                x.ndim != 2
                or x.shape[1] != config["node_in_dim"]
                or pos.shape != (len(x), config["pos_dim"])
                or not torch.isfinite(pos).all()
            ):
                raise ValueError("Invalid node features or coordinates")
            if (
                edge.ndim != 2
                or edge.shape[0] != 2
                or edge.dtype.kind not in "iu"
                or np.any(edge < 0)
                or np.any(edge >= len(x))
            ):
                raise ValueError("Invalid edge indices")
            batch = GraphBatch(
                x=x[None],
                pos=pos[None],
                edge_index=torch.as_tensor(edge, dtype=torch.long, device=self.device),
            )
        with torch.inference_mode():
            result = self.network(batch).y[0].cpu().numpy()
        if self.architecture == "unet":
            result = np.moveaxis(result, 0, -1)
        if result.shape[-1] != self.normalizer.mean.size or not np.isfinite(result).all():
            raise ValueError("Invalid output")
        return self.normalizer.inverse(result)

    def predict_mesh(self, path, *, feature_builder=None):
        from .geometry_inputs import predict_mesh

        if feature_builder is None:
            from .geometry_features import GraphFeatures

            spec = self.metadata.get("graph_features")
            if spec is None:
                raise ValueError("Artifact has no declared graph feature specification")
            feature_builder = GraphFeatures(**spec)
        return predict_mesh(self, path, feature_builder=feature_builder)

    def predict_cad(self, path, *, mesh_size, feature_builder=None, dimension=3):
        from tempfile import TemporaryDirectory

        from .geometry_inputs import mesh_step

        if self.architecture != "gnn":
            raise ValueError("CAD inference currently requires GNN")
        with TemporaryDirectory() as directory:
            mesh = mesh_step(
                path, Path(directory) / "geometry.msh", mesh_size=mesh_size, dimension=dimension
            )
            return self.predict_mesh(mesh, feature_builder=feature_builder)

    def view(self, prediction, **options):
        from .field_visualization import view_prediction

        return view_prediction(prediction, **options)

    def applicability(self, coordinates, edges, *, tolerance=0.05):
        from .geometry_applicability import screen_geometry

        envelope = self.metadata.get("geometry_envelope")
        if envelope is None:
            return {"status": "NOT_EVALUATED", "physics_verified": False}
        return screen_geometry(coordinates, edges, envelope, tolerance=tolerance)

    def trust_report(self, prediction=None):
        applicability = (prediction or {}).get("applicability", {"status": "NOT_EVALUATED"})
        return {
            "architecture": self.architecture,
            "historical_verification": self.metadata.get("historical_verification"),
            "applicability": applicability,
            "uncertainty_status": "NOT_EVALUATED",
            "prediction_verification_status": "NOT_EVALUATED",
            "approved_for_prediction": False,
        }

    def prediction_interval(self, prediction, *, calibration_path):
        from .calibration_artifact import load_calibration

        calibration, channel, unit = load_calibration(self, calibration_path)
        fields = np.asarray(prediction["fields"])
        if fields.ndim < 2 or fields.shape[-1] != self.normalizer.mean.size:
            raise ValueError("Expected channel-last physical fields")
        return dict(calibration.interval(fields[..., channel]), channel=channel, unit=unit)

    def verify_prediction(self, prediction, *, checks):
        from .prediction_checks import verify_prediction

        return verify_prediction(prediction, checks=checks)
