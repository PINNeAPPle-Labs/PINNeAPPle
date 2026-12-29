"""Train on two native crash trajectories and evaluate a third one."""

import argparse
import json
from pathlib import Path

import numpy as np

from pinneapple_data.schema.ppf_graph import predict, train
from pinneapple_simulation.numerical_solvers.crash_cases import pole_impact


def benchmark(out):
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    runs = []
    for speed in (14, 18, 16):
        r = pole_impact({"velocity": speed}, frames=21)
        if r.out_of_envelope or not np.isfinite(r.displacement).all():
            raise ValueError(f"Invalid crash run at {speed} m/s")
        if runs and not (np.array_equal(points, r.mesh.nodes)
                         and np.array_equal(blocks[0][1], r.mesh.elements)
                         and np.array_equal(times, r.times)):
            raise ValueError("Inconsistent crash meshes or time samples")
        points, blocks, times = r.mesh.nodes, [("hexahedron", r.mesh.elements)], r.times
        runs.append(r.displacement)
        report[f"peak_sampled_force_N_{speed}mps"] = float(np.linalg.norm(r.contact_force, axis=1).max())
    model = train(points, blocks, runs[:2])
    np.savez(out / "gnn.npz", **model)
    u = runs[2]
    predicted = predict(points, blocks, u[:-1], model)
    np.savez(out / "held_out.npz", points=points, cells=blocks[0][1], times=times,
             displacement=u, predicted=predicted)
    report.update(iterations=int(model["iterations"]), converged=bool(model["converged"]))
    for name, y in [("gnn", predicted), ("persistence", u[1:-1]),
                    ("linear", 2*u[1:-1] - u[:-2])]:
        report[name + "_rmse_m"] = float(np.mean((u[2:] - y)**2)**0.5)
    (out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(benchmark(parser.parse_args().output))
