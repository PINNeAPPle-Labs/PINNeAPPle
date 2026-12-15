"""Bridge physical predictions to VeriPhysics without guessing axes or physics."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PredictionBundle:
    manifest: object
    axes: tuple
    coordinates: dict
    fields: dict

    def field_array(self, name):
        return self.fields[name]

    def axis_array(self, name):
        return self.coordinates[name]


def prediction_builder(*, metadata, channels):
    """Metadata maps case IDs to manifest, axes and axis coordinate arrays.
    Channels explicitly name each output channel, including vector components.
    Only structured grids are supported by this builder.
    """
    channels = tuple(channels)
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("Unique output channels required")

    def build(architecture, adapter, model, records, normalizer):
        cases = []
        for row in records:
            if row["representation"] != "grid":
                raise ValueError(
                    "Structured grid metadata required; mesh gates need a separate builder"
                )
            meta = metadata[row["case_id"]]
            axes = tuple(meta["axes"])
            coords = {a: np.asarray(meta["coordinates"][a], dtype=float) for a in axes}
            if (
                len(set(axes)) != len(axes)
                or not axes
                or any(
                    v.ndim != 1 or not v.size or not np.isfinite(v).all() or np.any(np.diff(v) <= 0)
                    for v in coords.values()
                )
            ):
                raise ValueError("Invalid structured axes")
            p, y = adapter.predict_case(model, row, normalizer)
            if architecture != "unet":
                p, y = np.moveaxis(p, 0, -1), np.moveaxis(y, 0, -1)
            shape = tuple(len(coords[a]) for a in axes) + (len(channels),)
            if (
                p.shape != shape
                or y.shape != shape
                or not np.isfinite(p).all()
                or not np.isfinite(y).all()
            ):
                raise ValueError("Prediction/reference mismatch with declared grid")
            for i, field in enumerate(channels):
                pred = PredictionBundle(meta["manifest"], axes, coords, {field: p[..., i]})
                ref = PredictionBundle(meta["manifest"], axes, coords, {field: y[..., i]})
                cases.append(
                    {
                        "case_id": row["case_id"],
                        "field": field,
                        "predicted": pred,
                        "reference": ref,
                        "options": meta.get("field_options", {}).get(field, {}),
                    }
                )
        return cases

    return build
