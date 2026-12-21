"""Inference exchange on PhysicsDataBundle. No implicit interpolation or unit conversion."""
import numpy as np

from pinneapple_data.schema.exchange import _layout, point_features, prediction_bundle

from .operators import mesh_forward, pdeformer_grid

__all__ = ["point_features", "prediction_bundle", "predict_pdeformer", "predict_transolver"]




def predict_pdeformer(model, dag, template, *, outputs, inference=None, chunk_size=8192):
    """Evaluate the supplied equation on the template grid in model coordinates."""
    mesh = template.manifest.mesh
    if mesh.kind != "grid" or mesh.axis_names != ["t", "x", "y", "z"]:
        raise ValueError("Expected grid axes t,x,y,z including singleton dimensions")
    shape, vectors = _layout(template)
    axes = dict(zip(mesh.axis_names, vectors))
    for v in vectors:
        if not np.array_equal(v, v.astype(np.float32).astype(v.dtype)):
            raise ValueError("Declare grid coordinates at PDEformer float32 precision")
    result = pdeformer_grid(model, dag, **axes, inference=inference, chunk_size=chunk_size)
    return prediction_bundle(template, result.reshape(int(np.prod(shape)), -1),
                             outputs=outputs, source="PDEformer-2")


def predict_transolver(model, bundle, *, coordinates, fields, outputs, chunk_size=None):
    """Run a PyTorch Transolver-3 in eval mode on one point set."""
    import torch

    if model.training:
        raise ValueError("Call model.eval() before inference")
    if "t" in bundle.axes and len(bundle.axis_array("t")) != 1:
        raise ValueError("Select one time slice before mesh inference")
    a = point_features(bundle, coordinates=coordinates, fields=fields)
    param = next(model.parameters())
    with torch.no_grad():
        x = torch.as_tensor(a, device=param.device, dtype=param.dtype)
        if not torch.isfinite(x).all():
            raise ValueError("Input overflow in model dtype")
        y = mesh_forward(model, "transolver3", x, chunk_size=chunk_size)
        return prediction_bundle(bundle, y.cpu().numpy(), outputs=outputs, source="Transolver-3")
