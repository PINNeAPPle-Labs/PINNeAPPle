"""Blocking PPF execution and transactional export of one object's trajectory."""

import json
from collections.abc import Sequence
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..cae.model import Mesh
from .gates import run_gates
from .ppf import bundle_from_ppf


def _object_ids(session, name):
    # Isolate this upstream internal API. Never silently assume identity order.
    from frontend._session_ import kept_vertex_order

    mapping = kept_vertex_order(session.info.path)
    if mapping is None or name not in mapping:
        raise ValueError(f"No recorded PPF vertex map for {name!r}")
    return np.asarray(mapping[name])


def run_ppf_series(
    session,
    reference: Mesh,
    frames: Sequence[int],
    output: str | Path,
    *,
    object_name: str,
    length_unit: str,
    license: str,
    inputs: Sequence[str] = (),
    execute: bool = True,
    pinned_nodes: Sequence[int] = (),
    sphere: tuple[float, float, float, float] | None = None,
) -> Path:
    """Start a fresh built session or read a completed one with execute=False.

    sphere is optional (x, y, z, radius) in world coordinates. The minimum
    signed nodal gap only measures distance to an idealized static sphere.
    """
    dest = Path(output)
    if dest.exists():
        raise FileExistsError(dest)
    steps = list(frames)
    if not steps or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in steps):
        raise ValueError("Supply nonnegative integer frames")
    steps = list(map(int, steps))
    if steps != sorted(set(steps)):
        raise ValueError("Frames must be strictly increasing")
    if not object_name or not license.strip() or length_unit not in ("m", "cm", "mm"):
        raise ValueError("Supply object name, dataset license and length unit")
    if sphere is not None:
        s = np.asarray(sphere, dtype=float)
        if s.shape != (4,) or not np.isfinite(s).all() or s[3] <= 0:
            raise ValueError("Expected finite sphere center and positive radius")
    pins = np.asarray(pinned_nodes)
    if pins.size and (pins.ndim != 1 or pins.dtype.kind not in "iu"
                      or pins.min() < 0 or pins.max() >= len(reference.points)):
        raise ValueError("Invalid pinned reference node")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if session.is_running():
        raise RuntimeError("PPF session is busy")
    if execute:
        if session.finished() or session.get.saved() or session.get.vertex() is not None:
            raise RuntimeError("Provide a fresh session or use execute=False for completed runs")
        session.start(force=False, blocking=True)
    if not session.finished():
        raise RuntimeError("PPF did not report completion")
    ids = _object_ids(session, object_name)
    records = []
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "series"
        stage.mkdir()
        np.save(stage / "vertex_ids.npy", ids, allow_pickle=False)
        for frame in steps:
            bundle = bundle_from_ppf(
                session.get, frame, reference, vertex_ids=ids,
                length_unit=length_unit, license=license, inputs=inputs,
            )
            report = run_gates(bundle, gates=["integrity", "units", "location"])
            if any(check.passed is not True for check in report.results):
                raise ValueError(f"PPF frame {frame} failed schema checks: {report}")
            disp = bundle.field_array("DISP")
            folder = f"frame_{frame:06d}"
            record = dict(frame=frame, path=folder, digest=bundle.digest(),
                          max_displacement=float(np.linalg.norm(disp, axis=1).max()))
            if pins.size:
                record["max_pin_drift"] = float(np.linalg.norm(disp[pins], axis=1).max())
            if sphere is not None:
                xyz = bundle.array("mesh:nodes") + disp
                record["min_nodal_gap"] = float(np.linalg.norm(xyz - s[:3], axis=1).min() - s[3])
            bundle.save(stage / folder)
            records.append(record)
        index = dict(object_name=object_name, pinned_nodes=pins.tolist(), length_unit=length_unit, frames=records,
                     sphere=None if sphere is None else s.tolist())
        (stage / "series.json").write_text(json.dumps(index, indent=2, allow_nan=False), encoding="utf-8")
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)
    return dest / "series.json"
