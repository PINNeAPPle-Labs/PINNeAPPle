"""Offline visual-asset audit. No geometry or physics certification."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from catalog import MODELS, load_model


def inspect(scene, cutaway):
    counts = Counter()
    parts = Counter()
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key].copy()
        if not np.isfinite(transform).all() or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"Invalid coordinates in {node}")
        mesh.apply_transform(transform)
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"Invalid mesh in {node}")
        counts["instances"] += 1
        counts["open_or_nonmanifold"] += int(not mesh.is_watertight)
        counts["inconsistent_winding"] += int(not mesh.is_winding_consistent)
        counts["degenerate_faces"] += int((~mesh.nondegenerate_faces()).sum())
        if cutaway and not key.startswith("Exterior"):
            digest = hashlib.sha256(mesh.vertices.astype("<f8").tobytes())
            digest.update(mesh.faces.astype("<i8").tobytes())
            parts[digest.hexdigest()] += 1
    if not counts or (cutaway and not parts):
        raise ValueError("Missing expected geometry")
    return dict(counts), parts


def audit():
    report = dict(schema=1, evidence="L0", scale="normalized",
                  simulation_ready=False, reference_comparison="not evaluated",
                  assets={}, families={})
    for family in ("Gen", "Raptor"):
        cores = []
        for name in MODELS:
            if not name.startswith(family):
                continue
            for cut in (False, True):
                file = name + ("_corte.glb" if cut else ".glb")
                stats, parts = inspect(load_model(name, cutaway=cut), cut)
                stats["sha256"] = hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()
                report["assets"][file] = stats
                if cut:
                    cores.append(parts)
        shared = cores[0].copy()
        for core in cores[1:]:
            shared &= core
        report["families"][family] = dict(
            shared_instances=sum(shared.values()),
            internal_instances=[sum(c.values()) for c in cores],
            identical_geometry=all(c == cores[0] for c in cores))
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
