"""Optional matplotlib visualization of nodal predictions."""

import numpy as np


def view_prediction(prediction, *, channel=0, unit="", title="Predicted field", save=None):
    import matplotlib.pyplot as plt

    points = np.asarray(prediction["coordinates"])
    fields = np.asarray(prediction["fields"])
    if (
        points.ndim != 2
        or points.shape[1] not in (2, 3)
        or fields.ndim != 2
        or len(points) != len(fields)
    ):
        raise ValueError("Expected aligned 2D/3D coordinates and nodal fields")
    if not len(points) or not np.isfinite(points).all() or not np.isfinite(fields).all():
        raise ValueError("Expected finite nonempty predictions")
    if not isinstance(channel, int) or not 0 <= channel < fields.shape[1]:
        raise ValueError("Invalid field channel")
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d" if points.shape[1] == 3 else None)
    artist = ax.scatter(*points.T, c=fields[:, channel], s=5, cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if points.shape[1] == 3:
        ax.set_zlabel("z")
        ax.set_box_aspect(np.maximum(np.ptp(points, axis=0), 1e-12))
    else:
        ax.set_aspect("equal")
    fig.colorbar(artist, ax=ax, label=unit)
    if save is not None:
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig
