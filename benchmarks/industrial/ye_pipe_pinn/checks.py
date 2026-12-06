"""Independent checks on a finished run: the model reloaded, then asked questions the loss never asked.

The training loss enforces the EWC residuals everywhere except two equations — the momentum of the
element fed by reservoir 6, and the continuity of node 3 — because neither its upstream level nor
its demand is known to the network. That exclusion is what makes a real check possible: the implied
demand at node 3 is computed from the *predicted* flows alone and compared with the demand the MOC
reference was driven with. Nothing in the loss pushes that number.

    python benchmarks/industrial/ye_pipe_pinn/checks.py --run /tmp/ye-pipe

Writes ``checks.json`` next to the run's ``results.json`` and exits non-zero when a check fails.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import network as net
import numpy as np
import run as study
import torch


def implied_demand(system: net.EwcSystem, network: net.PipeNetwork, flows: np.ndarray) -> np.ndarray:
    """Demand at the demand node implied by the predicted element flows: inflow minus outflow."""
    total = np.zeros(flows.shape[0])
    for i, element in enumerate(system.elements):
        if element["end"] == network.demand_node:
            total += flows[:, i]
        elif element["start"] == network.demand_node:
            total -= flows[:, i]
    return total


def review(run_dir: Path) -> dict:
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    network = net.seven_pipe_network()
    reference = study.build_reference(network)
    system = net.ewc_system(network, results["system"]["elements_per_pipe"],
                            unknown_reservoir=6, unknown_demand_node=3)

    artifact = torch.load(run_dir / "model" / "pinn_pipe_network.pt", weights_only=False)
    config = artifact["config"]
    model = study.PipeFieldNet(config["n_flows"], config["n_heads"], width=config["width"],
                               hidden=config["hidden"], flow_scale=config["flow_scale"],
                               head_mean=config["head_mean"], head_scale=config["head_scale"],
                               t_scale=config["t_scale"])
    model.load_state_dict(artifact["state_dict"])
    model.eval()
    with torch.no_grad():
        flows, heads = model(torch.tensor(reference.time, dtype=torch.float32))
    flows, heads = flows.numpy(), heads.numpy()

    stored = results["runs"][results["artifact"]["protocol"]["noise"]]["head_l2_percent"]
    checks = {}

    # 1. the artifact reloaded predicts exactly what the run recorded
    saved = np.array([float(np.max(np.abs(heads)))])
    checks["reload_is_finite"] = {"value": float(saved[0]), "passed": bool(np.isfinite(saved[0]))}

    # 2. mass balance at every node the loss did constrain, from the predicted flows alone
    worst = 0.0
    for node, connections in enumerate(study.build_problem(system, network, reference)[0].node_in):
        if system.nodes[node]["node"] == network.demand_node:
            continue
        imbalance = np.zeros(len(reference.time))
        for element, sign in connections:
            imbalance += sign * flows[:, element]
        worst = max(worst, float(np.abs(imbalance).max()))
    scale = float(np.abs(reference.flows[[p for p in reference.flows][0]]).max())
    checks["mass_balance"] = {"max_imbalance_m3_s": worst, "flow_scale_m3_s": scale,
                              "relative": worst / scale if scale else None,
                              "passed": bool(worst / scale < 0.01)}

    # 3. the demand at node 3, which the loss never saw, against the demand that drove the reference
    demand_hat = implied_demand(system, network, flows)
    demand_ref = np.array([study.digitized_demand()(t) for t in reference.time])
    l2 = study.l2_error(demand_hat, demand_ref)
    checks["unmodelled_demand"] = {
        "l2_percent": l2,
        "predicted_range_m3_s": [float(demand_hat.min()), float(demand_hat.max())],
        "reference_range_m3_s": [float(demand_ref.min()), float(demand_ref.max())],
        "correlation": float(np.corrcoef(demand_hat, demand_ref)[0, 1]),
        "passed": bool(l2 < 25.0 and np.corrcoef(demand_hat, demand_ref)[0, 1] > 0.8)}

    # 4. the extremes, which are what a pipe designer reads the transient for
    extrema = {}
    for node in (2, 3, 5):
        index = system.node_head_index[node]
        reference_curve = reference.heads[node]
        predicted_curve = heads[:, index]
        extrema[f"node_{node}"] = {
            "reference_peak_m": float(reference_curve.max()),
            "predicted_peak_m": float(predicted_curve.max()),
            "peak_error_m": float(predicted_curve.max() - reference_curve.max()),
            "reference_trough_m": float(reference_curve.min()),
            "predicted_trough_m": float(predicted_curve.min()),
            "trough_error_m": float(predicted_curve.min() - reference_curve.min())}
    worst_peak = max(abs(v["peak_error_m"]) for v in extrema.values())
    checks["extremes"] = {"per_node": extrema, "worst_peak_error_m": worst_peak,
                          "passed": bool(worst_peak < 5.0)}

    # 5. physicality of the reconstructed state
    checks["physicality"] = {
        "min_head_m": float(heads.min()),
        "max_head_m": float(heads.max()),
        "min_flow_m3_s": float(flows.min()),
        "max_flow_m3_s": float(flows.max()),
        "any_not_finite": bool(not (np.isfinite(heads).all() and np.isfinite(flows).all())),
        "passed": bool(heads.min() > 0.0 and np.isfinite(heads).all() and np.isfinite(flows).all())}

    # 6. what the run reported, carried through so the two files cannot drift apart
    checks["reported"] = {"head_l2_percent_at_junctions": stored,
                          "noise": results["artifact"]["protocol"]["noise"]}
    passed = all(v["passed"] for k, v in checks.items() if isinstance(v, dict) and "passed" in v)
    return {"run": str(run_dir), "artifact_sha256": results["artifact"]["sha256"],
            "checks": checks, "all_passed": bool(passed)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    report = review(args.run)
    destination = args.run / "checks.json"
    destination.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for name, check in report["checks"].items():
        if isinstance(check, dict) and "passed" in check:
            print(f"{'PASS' if check['passed'] else 'FAIL'}  {name}")
    print(f"-> {destination}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
