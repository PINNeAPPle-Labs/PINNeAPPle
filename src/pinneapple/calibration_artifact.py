"""Explicit calibration sidecars bound to a persisted model and output channel."""

import json
import math
from dataclasses import asdict
from pathlib import Path

from .case_conformal import FieldCalibration


def save_calibration(calibration, model, destination, *, channel, unit):
    if not isinstance(channel, int) or channel < 0 or not isinstance(unit, str) or not unit.strip():
        raise ValueError("Declare output channel and unit")
    digest = model.metadata["weights_sha256"]
    payload = {
        "version": 1,
        "weights_sha256": digest,
        "channel": channel,
        "unit": unit,
        "calibration": asdict(calibration),
    }
    with Path(destination).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False, indent=2)


def load_calibration(model, source):
    payload = json.loads(Path(source).read_text(encoding="utf-8"))
    if payload["version"] != 1 or payload["weights_sha256"] != model.metadata["weights_sha256"]:
        raise ValueError("Calibration artifact does not match model weights")
    c = FieldCalibration(**payload["calibration"])
    if (
        not 0 < c.alpha < 1
        or not math.isfinite(c.radius)
        or c.radius < 0
        or not isinstance(c.groups, int)
        or c.groups < 1
        or math.ceil((c.groups + 1) * (1 - c.alpha)) > c.groups
    ):
        raise ValueError("Invalid calibration metadata")
    channel = payload["channel"]
    if not isinstance(channel, int) or not 0 <= channel < model.normalizer.mean.size:
        raise ValueError("Invalid calibration channel")
    return c, channel, payload["unit"]
