"""Explicit DoMINO NIM inference via NVIDIA PhysicsNeMo-CFD."""
import math
from pathlib import Path


def domino_infer(stl, velocity, *, endpoint="http://localhost:8000/v1/infer",
                 stencil_size=1, point_cloud_size=500000):
    """Send a mesh to the selected server. Return the upstream output dictionary."""
    path = Path(stl)
    if path.suffix.lower() != ".stl" or not path.is_file():
        raise ValueError("Expected an existing STL mesh")
    if not math.isfinite(velocity) or velocity <= 0:
        raise ValueError("Expected positive finite stream velocity")
    if any(type(i) is not int or i < 1 for i in (stencil_size, point_cloud_size)):
        raise ValueError("Expected positive integer sampling parameters")
    from physicsnemo.cfd.evaluation.nims import call_domino_nim

    return call_domino_nim(
        stl_path=str(path), inference_api_url=endpoint, verbose=False,
        data={"stream_velocity": str(velocity), "stencil_size": str(stencil_size),
              "point_cloud_size": str(point_cloud_size)},
    )
