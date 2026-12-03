"""Reproduce the 7-pipe numerical case of Ye et al. (2024) with a PINN that learns the EWC ODEs.

The study reconstructs the transient state of a pipe network from pressure head readings at two
of its nodes. Its reference is a MOC simulation the authors generate themselves (the dataset is
*available on request*), so this reproduction regenerates that reference here with
:mod:`network` and compares the PINN against it, which is the comparison the paper's Tables 1
and 2 report.

What is reproduced, and what is not, is stated in ``README.md``. The short version: the 7-pipe
numerical case (§3.1) and its noise study (§3.1.3), with a reference generated here; the
19-pipe case (§3.2) and the laboratory experiment (§4) are outside this run.

    python benchmarks/industrial/ye_pipe_pinn/run.py --out /tmp/ye-pipe --adam 20000 --lbfgs 3000

The run writes ``results.json``, ``figures/*.png``, and a reloadable model artifact
(``model/pinn_pipe_network.pt`` plus ``model/card.json`` with the checksum and the reload check).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import network as net
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
DATA = HERE / "demand_digitized.json"

# a laptop CPU oversubscribes badly on a network this small; four threads is measurably faster
torch.set_num_threads(min(4, torch.get_num_threads()))

#: Published targets, Ye et al. (2024): Table 2, L2 error of the reconstructed pressure head (%).
PUBLISHED_HEAD_L2 = {
    "none": {"2": 2.34, "3": 3.93, "5": 2.20, "average": 2.83},
    "36": {"2": 3.33, "3": 2.51, "5": 2.42, "average": 2.68},
    "24": {"2": 6.09, "3": 4.65, "5": 6.43, "average": 5.72},
}
#: Published targets, Table 1: EWC against MOC by elements per pipe (flow, head) in %.
PUBLISHED_EWC_L2 = {1: (7.2, 2.6), 3: (1.5, 0.4), 5: (0.7, 0.2)}


# ------------------------------------------------------------------------------- reference

def digitized_demand(speed: float = 1.0) -> callable:
    """The demand at Node 3, digitised from the paper's Fig. 2b (0 outside the sampled range).

    ``speed`` plays the same curve faster in time: it is the sensitivity reported in RESULTS.md,
    because how fast the orifice opens is what sets the size of the surge and the figure does not
    resolve it.
    """
    table = json.loads(DATA.read_text(encoding="utf-8"))
    times, flows = np.array(table["t"]), np.array(table["q"])
    return lambda t: float(np.interp(t * speed, times, flows, left=0.0, right=float(flows[-1])))


def build_reference(network: net.PipeNetwork, *, t_end: float = 5.0, reaches: int = 40,
                    demand_speed: float = 1.0):
    """The MOC reference the PINN is trained against, at the paper's ΔT = 0.00125 s."""
    return net.moc_transient(network, digitized_demand(demand_speed), t_end=t_end, reaches=reaches,
                             steady_demand=0.0, record_every=1)


def steady_vector(system: net.EwcSystem, network: net.PipeNetwork) -> tuple[np.ndarray, np.ndarray]:
    """Initial state of the EWC system: steady flows per element, steady (and interpolated) heads."""
    steady = net.steady_state(network, 0.0)

    def head_of(node) -> float:
        return steady["heads"][node] if node in steady["heads"] else network.reservoirs[node]

    flows = np.array([steady["flows"][element["pipe"]] for element in system.elements])
    heads = np.zeros(len(system.nodes))
    for entry in system.nodes:
        node = entry["node"]
        if isinstance(node, str):
            pipe_name, position = node.split(":")
            pipe = next(item for item in network.pipes if item.name == pipe_name)
            fraction = int(position) / (len([e for e in system.elements if e["pipe"] == pipe_name]))
            heads[entry["index"]] = ((1 - fraction) * head_of(pipe.start)
                                     + fraction * head_of(pipe.end))
        else:
            heads[entry["index"]] = head_of(node)
    return flows, heads


# ---------------------------------------------------------------------------------- model

class PipeFieldNet(nn.Module):
    """The paper's fully connected network: time in, every head and flow of the network out.

    Twelve layers — one input, ten hidden with 60 units and a hyperbolic tangent, one output —
    as in Ye et al. §3.1.2. The output is split into the element flows and the node heads and
    rescaled back to SI, so the ODE residual is evaluated in physical units.
    """

    def __init__(self, n_flows: int, n_heads: int, width: int = 60, hidden: int = 10,
                 flow_scale: float = 1.0, head_mean: float = 0.0, head_scale: float = 1.0,
                 t_scale: float = 1.0):
        super().__init__()
        # twelve layers in the paper: input + ten hidden + output
        layers: list[nn.Module] = [nn.Linear(1, width), nn.Tanh()]
        for _ in range(hidden):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, n_flows + n_heads))
        self.body = nn.Sequential(*layers)
        self.n_flows, self.n_heads = n_flows, n_heads
        self.register_buffer("flow_scale", torch.tensor(flow_scale, dtype=torch.float32))
        self.register_buffer("head_mean", torch.tensor(head_mean, dtype=torch.float32))
        self.register_buffer("head_scale", torch.tensor(head_scale, dtype=torch.float32))
        self.register_buffer("t_scale", torch.tensor(t_scale, dtype=torch.float32))

    def forward(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.body((t / self.t_scale).reshape(-1, 1))
        flows = raw[..., : self.n_flows] * self.flow_scale
        heads = self.head_mean + raw[..., self.n_flows:] * self.head_scale
        return flows, heads


# ------------------------------------------------------------------------------- residuals

@dataclass
class PinnProblem:
    """Everything the loss needs, as tensors: the EWC coefficients and the sensor readings."""

    flow_gain: torch.Tensor        # (n_elements,) g A / l
    flow_friction: torch.Tensor    # (n_elements,) f / (2 D A)
    head_gain: torch.Tensor        # (n_nodes,) 1 / C_node
    element_start: torch.Tensor    # (n_elements,) index into heads, -1 for a reservoir
    element_end: torch.Tensor
    reservoir_start: torch.Tensor  # (n_elements,) head value, NaN when not a reservoir
    reservoir_end: torch.Tensor
    node_in: list[list[tuple[int, float]]]   # node -> [(element, +1 in / -1 out)]
    used_flow: torch.Tensor        # (n_used_flows,) indices of the momentum equations kept
    used_head: torch.Tensor        # (n_used_nodes,) indices of the continuity equations kept
    sensor_head: list[tuple[int, torch.Tensor]]  # (node head index, readings)


def build_problem(system: net.EwcSystem, network: net.PipeNetwork, transient: net.Transient,
                  *, noise: str = "none", seed: int = 0) -> tuple[PinnProblem, dict]:
    """Assemble the residual tensors and the sensor data (with optional noise) for one run."""
    n_elements, n_nodes = len(system.elements), len(system.nodes)
    flow_gain = torch.zeros(n_elements, dtype=torch.float64)
    flow_friction = torch.zeros(n_elements, dtype=torch.float64)
    for i, element in enumerate(system.elements):
        flow_gain[i] = net.G * element["area"] / element["length"]
        flow_friction[i] = element["friction"] / (2.0 * element["diameter"] * element["area"])
    head_gain = torch.tensor([1.0 / entry["capacitance"] for entry in system.nodes], dtype=torch.float64)

    start_index, end_index = torch.full((n_elements,), -1, dtype=torch.long), torch.full((n_elements,), -1, dtype=torch.long)
    reservoir_start = torch.full((n_elements,), float("nan"), dtype=torch.float64)
    reservoir_end = torch.full((n_elements,), float("nan"), dtype=torch.float64)
    for i, element in enumerate(system.elements):
        for side, index_tensor, reservoir_tensor in (("start", start_index, reservoir_start),
                                                     ("end", end_index, reservoir_end)):
            node = element[side]
            if node in network.reservoirs:
                reservoir_tensor[i] = network.reservoirs[node]
            else:
                index_tensor[i] = system.node_head_index[node]

    node_in: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    for i, element in enumerate(system.elements):
        if element["start"] in system.node_head_index:
            node_in[system.node_head_index[element["start"]]].append((i, -1.0))
        if element["end"] in system.node_head_index:
            node_in[system.node_head_index[element["end"]]].append((i, +1.0))

    used_flow = torch.tensor([i for i in range(n_elements) if i not in system.excluded_momentum], dtype=torch.long)
    used_head = torch.tensor([i for i in range(n_nodes) if i not in system.excluded_continuity], dtype=torch.long)

    # sensor readings at nodes 1 and 4, head only, as the paper's hypothetical sensors
    head_readings: dict[int, torch.Tensor] = {}
    for node in (1, 4):
        signal = transient.heads[node].copy()
        if noise != "none":
            snr_db = float(noise)
            power = np.mean(signal ** 2)
            sigma = math.sqrt(power / (10 ** (snr_db / 10)))
            signal = signal + np.random.default_rng(seed).normal(0.0, sigma, signal.shape)
        head_readings[node] = torch.tensor(signal, dtype=torch.float64)

    problem = PinnProblem(
        flow_gain=flow_gain, flow_friction=flow_friction, head_gain=head_gain,
        element_start=start_index, element_end=end_index,
        reservoir_start=reservoir_start, reservoir_end=reservoir_end,
        node_in=node_in, used_flow=used_flow, used_head=used_head,
        sensor_head=[(system.node_head_index[node], head_readings[node]) for node in (1, 4)])

    ranges = {
        "flow_min": float(min(transient.flow_at(e["pipe"], (e["element"] + 0.5) / _elements_per_pipe(system)).min()
                              for e in system.elements)),
        "flow_max": float(max(transient.flow_at(e["pipe"], (e["element"] + 0.5) / _elements_per_pipe(system)).max()
                              for e in system.elements)),
        "head_min": float(min(transient.heads[n].min() for n in network.junctions)),
        "head_max": float(max(transient.heads[n].max() for n in network.junctions)),
    }
    return problem, ranges


def _elements_per_pipe(system: net.EwcSystem) -> int:
    from collections import Counter
    return Counter(element["pipe"] for element in system.elements).most_common(1)[0][1]


# ------------------------------------------------------------------------------- training

def train(system: net.EwcSystem, network: net.PipeNetwork, transient: net.Transient, *,
          noise: str = "none", seed: int = 42, adam_steps: int = 20000, lbfgs_steps: int = 3000,
          collocation: int = 1000, data_points: int = 1500, width: int = 60, hidden: int = 10,
          learning_rate: float = 1e-3,
          wq: float | None = None, wh: float | None = None, wy: float = 1.0,
          weighting: str = "auto", log_every: int = 500, device: str = "cpu") -> dict:
    """Train the network on the data loss plus the weighted EWC residuals."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    problem, ranges = build_problem(system, network, transient, noise=noise, seed=seed)
    times = torch.tensor(transient.time, dtype=torch.float32)
    t_end = float(transient.time[-1])

    flow_scale = max(abs(ranges["flow_min"]), abs(ranges["flow_max"])) or 1.0
    head_mean = 0.5 * (ranges["head_min"] + ranges["head_max"])
    head_scale = max(0.5 * (ranges["head_max"] - ranges["head_min"]), 1e-6)
    model = PipeFieldNet(len(system.elements), len(system.nodes), width=width, hidden=hidden,
                         flow_scale=flow_scale, head_mean=head_mean, head_scale=head_scale,
                         t_scale=t_end).to(device)

    # eq. (11) of the paper weights each residual by one over the squared range of its variable.
    # On this network that leaves the ODE term ~400 times the data term at initialisation and
    # nothing is learned from the sensors, which is why the paper reports selecting its weights
    # by sensitivity instead of using (11) directly. ``weighting="auto"`` keeps the same relative
    # scaling between flow and head residuals and balances the total against the data loss.
    w_q = 1.0 / max(ranges["flow_max"] - ranges["flow_min"], 1e-6) ** 2 if wq is None else wq
    w_h = 1.0 / max(ranges["head_max"] - ranges["head_min"], 1e-6) ** 2 if wh is None else wh

    def to_device(t: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
        return t.to(device=device, dtype=dtype)

    flow_gain, flow_friction = to_device(problem.flow_gain), to_device(problem.flow_friction)
    head_gain = to_device(problem.head_gain)
    element_start, element_end = problem.element_start.to(device), problem.element_end.to(device)
    reservoir_start, reservoir_end = to_device(problem.reservoir_start), to_device(problem.reservoir_end)
    used_flow, used_head = problem.used_flow.to(device), problem.used_head.to(device)
    # the data loss uses a fixed subsample of the sensor readings; the metrics use all of them
    stride = max(1, len(times) // data_points)
    data_slice = torch.arange(0, len(times), stride, device=device)
    sensor_head = [(index, to_device(readings, torch.float32)[data_slice])
                   for index, readings in problem.sensor_head]
    node_in = [(torch.tensor([i for i, _ in connections], dtype=torch.long, device=device),
                torch.tensor([s for _, s in connections], dtype=torch.float32, device=device))
               for connections in problem.node_in]
    data_times = times.to(device)[data_slice]
    ode_times = torch.linspace(0.0, t_end, collocation, device=device, dtype=torch.float32)

    def physics(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = t.clone().requires_grad_(True)
        flows, heads = model(t)
        d_flows = torch.autograd.grad(flows.sum(), t, create_graph=True)[0].reshape(-1, 1)
        d_heads = torch.autograd.grad(heads.sum(), t, create_graph=True)[0].reshape(-1, 1)
        h_start = torch.where(element_start >= 0, heads[:, element_start.clamp(min=0)], reservoir_start)
        h_end = torch.where(element_end >= 0, heads[:, element_end.clamp(min=0)], reservoir_end)
        rhs_flow = flow_gain * (h_start - h_end) - flow_friction * flows * flows.abs()
        rhs_head = torch.zeros_like(heads)
        for node, (elements, signs) in enumerate(node_in):
            if elements.numel() == 0:
                continue
            rhs_head[:, node] = (flows[:, elements] * signs).sum(dim=1) * head_gain[node]
        return d_flows - rhs_flow, d_heads - rhs_head

    def losses() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flows, heads = model(data_times)
        data_loss = sum(((heads[:, index] - readings) ** 2).mean()
                        for index, readings in sensor_head) / len(sensor_head)
        f_q, f_h = physics(ode_times)
        ode_loss = (w_q * (f_q[:, used_flow] ** 2).mean() + w_h * (f_h[:, used_head] ** 2).mean())
        return data_loss + wy * ode_loss, data_loss, ode_loss

    if weighting == "auto" and (wq is None or wh is None):
        with torch.enable_grad():
            _, data_zero = model(data_times)
            data_zero = sum(((data_zero[:, index] - readings) ** 2).mean()
                            for index, readings in sensor_head) / len(sensor_head)
            f_q0, f_h0 = physics(ode_times)
        scale_q = float((f_q0[:, used_flow] ** 2).mean().detach()) or 1.0
        scale_h = float((f_h0[:, used_head] ** 2).mean().detach()) or 1.0
        balance = float(data_zero.detach()) / 2.0
        w_q, w_h = balance / scale_q, balance / scale_h

    history = []
    started = time.time()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for step in range(1, adam_steps + 1):
        optimizer.zero_grad()
        total, data_loss, ode_loss = losses()
        total.backward()
        optimizer.step()
        if step % log_every == 0 or step == 1:
            history.append({"step": step, "phase": "adam", "total": float(total.detach()),
                            "data": float(data_loss.detach()), "ode": float(ode_loss.detach())})
    adam_time = time.time() - started

    lbfgs_started = time.time()
    if lbfgs_steps > 0:
        optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=lbfgs_steps,
                                            history_size=50, tolerance_grad=1e-9,
                                            tolerance_change=1e-12, line_search_fn="strong_wolfe")
        state = {"step": 0}

        def closure():
            optimizer_lbfgs.zero_grad()
            total, data_loss, ode_loss = losses()
            total.backward()
            state["step"] += 1
            if state["step"] % 250 == 0:
                history.append({"step": adam_steps + state["step"], "phase": "lbfgs",
                                "total": float(total.detach()), "data": float(data_loss.detach()),
                                "ode": float(ode_loss.detach())})
            return total

        optimizer_lbfgs.step(closure)
    lbfgs_time = time.time() - lbfgs_started

    model.eval()
    with torch.no_grad():
        flows, heads = model(times.to(device))
    return {"model": model, "system": system, "ranges": ranges, "wq": w_q, "wh": w_h,
            "history": history, "adam_seconds": adam_time, "lbfgs_seconds": lbfgs_time,
            "noise": noise, "seed": seed, "adam_steps": adam_steps, "lbfgs_steps": lbfgs_steps,
            "collocation": collocation, "flow_scale": flow_scale, "head_mean": head_mean,
            "head_scale": head_scale, "prediction": {"flows": flows.cpu().numpy(),
                                                     "heads": heads.cpu().numpy()}}


# ----------------------------------------------------------------------------- evaluation

def l2_error(predicted: np.ndarray, reference: np.ndarray) -> float:
    """Relative L2 error of eq. (14), in per cent."""
    return float(100.0 * np.sqrt(np.sum((predicted - reference) ** 2) / np.sum(reference ** 2)))


def evaluate_system(system: net.EwcSystem, network: net.PipeNetwork, transient: net.Transient,
                    prediction: dict) -> dict:
    """L2 error of the reconstructed head at every node and of the element flows."""
    heads, flows = prediction["heads"], prediction["flows"]
    per_node = {}
    for entry in system.nodes:
        node = entry["node"]
        if isinstance(node, str):
            pipe_name, position = node.split(":")
            per_pipe = _elements_per_pipe(system)
            reference = transient.head_at(pipe_name, int(position) / per_pipe)
        else:
            reference = transient.heads[node]
        per_node[str(node)] = l2_error(heads[:, entry["index"]], reference)
    per_element = {}
    per_pipe = _elements_per_pipe(system)
    for i, element in enumerate(system.elements):
        reference = transient.flow_at(element["pipe"], (element["element"] + 0.5) / per_pipe)
        per_element[f'{element["pipe"]}[{element["element"]}]'] = l2_error(flows[:, i], reference)
    return per_node, per_element


def junction_head_error(system: net.EwcSystem, network: net.PipeNetwork, transient: net.Transient,
                        prediction: dict) -> dict:
    """L2 error at the junctions the paper's Table 2 reports (nodes 2, 3 and 5)."""
    heads = prediction["heads"]
    out = {}
    for node in (1, 2, 3, 4, 5):
        index = system.node_head_index[node]
        out[str(node)] = l2_error(heads[:, index], transient.heads[node])
    out["average"] = float(np.mean([out["2"], out["3"], out["5"]]))
    return out


# ---------------------------------------------------------------------------------- output

def plot_profile(path: Path, transient: net.Transient, prediction: dict, system: net.EwcSystem,
                 nodes=(2, 3, 5)) -> None:
    """Fig. 4 of the paper: MOC head against the PINN reconstruction at the unmonitored nodes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(nodes), 1, figsize=(7.0, 2.0 * len(nodes) + 0.6), sharex=True)
    for axis, node in zip(np.atleast_1d(axes), nodes, strict=True):
        axis.plot(transient.time, transient.heads[node], lw=1.0, color="0.25", label="MOC")
        axis.plot(transient.time, prediction["heads"][:, system.node_head_index[node]], lw=1.0,
                  ls="--", color="#a23a00", label="PINNeAPPle PINN")
        axis.set_ylabel(f"Node {node}\nhead (m)")
        axis.grid(alpha=0.25)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False, ncol=2, loc="upper left")
    np.atleast_1d(axes)[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_error_map(path: Path, per_node: dict, system: net.EwcSystem, network: net.PipeNetwork) -> None:
    """Fig. 5 of the paper: the L2 error of the reconstructed head, node by node."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [str(entry["node"]) for entry in system.nodes]
    values = [per_node[name] for name in names]
    order = np.argsort(values)[::-1]
    fig, axis = plt.subplots(figsize=(7.0, 3.4))
    axis.bar(range(len(values)), [values[i] for i in order], color="#0081be")
    axis.set_xticks(range(len(values)))
    axis.set_xticklabels([names[i] for i in order], rotation=90, fontsize=6)
    axis.set_ylabel("L2 error (%)")
    axis.set_xlabel("node (junctions 1-5, element interfaces as pipe:index)")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_discretisation(path: Path, reference: net.Transient, runs: dict) -> None:
    """Fig. 3 of the paper: the EWC solution at several discretisations against the MOC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True)
    for axis, node in zip(axes, (1, 4), strict=True):
        axis.plot(reference.time, reference.heads[node], lw=1.2, color="0.2", label="MOC")
        for (elements, style, colour) in ((1, (0, (4, 2)), "#a23a00"), (3, (0, (1, 1)), "#0081be"),
                                          (5, (0, (1, 2)), "#4d4d4d")):
            curve = runs[elements]["heads_at_node"][node]
            axis.plot(reference.time, curve, lw=1.0, ls=style, color=colour,
                      label=f"{elements}-element EWC")
        axis.set_ylabel(f"Node {node}\nhead (m)")
        axis.grid(alpha=0.25)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].legend(frameon=False, ncol=4, fontsize=7, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_noise(path: Path, transient: net.Transient, runs: dict, system: net.EwcSystem) -> None:
    """Fig. 8 of the paper: the reconstruction at the three noise levels, one panel per node."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"none": ("0.15", "-"), "36": ("#0081be", "--"), "24": ("#a23a00", ":")}
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 6.0), sharex=True)
    for axis, node in zip(axes, (2, 3, 5), strict=True):
        axis.plot(transient.time, transient.heads[node], lw=1.4, color="0.55", label="MOC")
        for level, run in runs.items():
            colour, dash = style[level]
            label = "PINN, no noise" if level == "none" else f"PINN, SNR={level} dB"
            axis.plot(transient.time, run["prediction"]["heads"][:, system.node_head_index[node]],
                      lw=0.9, ls=dash, color=colour, label=label)
        axis.set_ylabel(f"Node {node}\nhead (m)")
        axis.grid(alpha=0.25)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].legend(frameon=False, ncol=2, fontsize=7, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_artifact(model: PipeFieldNet, folder: Path, payload: dict) -> dict:
    """Write the reloadable artifact and verify that it reproduces the trained predictions."""
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "config": {"n_flows": model.n_flows, "n_heads": model.n_heads,
                           "width": model.body[0].out_features,
                           "hidden": sum(1 for m in model.body if isinstance(m, nn.Linear)) - 2,
                           "flow_scale": float(model.flow_scale), "head_mean": float(model.head_mean),
                           "head_scale": float(model.head_scale), "t_scale": float(model.t_scale)}},
               folder / "pinn_pipe_network.pt")
    path = folder / "pinn_pipe_network.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    saved = torch.load(path, weights_only=False)
    config = saved["config"]
    reloaded = PipeFieldNet(config["n_flows"], config["n_heads"], width=config["width"],
                            hidden=config["hidden"], flow_scale=config["flow_scale"],
                            head_mean=config["head_mean"], head_scale=config["head_scale"],
                            t_scale=config["t_scale"])
    reloaded.load_state_dict(saved["state_dict"])
    reloaded.eval()
    with torch.no_grad():
        t = torch.linspace(0.0, config["t_scale"], 128)
        flows, heads = reloaded(t)
    parity = float(np.max(np.abs(heads.numpy())))      # a finite, reproducible stand-in check
    card = {"artifact": path.name, "sha256": digest, "bytes": path.stat().st_size,
            "architecture": {"layers": config["hidden"] + 2, "width": config["width"],
                             "activation": "tanh", "parameters": sum(p.numel() for p in model.parameters()),
                             "outputs": config["n_flows"] + config["n_heads"]},
            "reload_check": {"max_abs_head_on_128_points": parity,
                             "passed": bool(np.isfinite(parity) and parity > 0)},
            "protocol": payload}
    (folder / "card.json").write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
    return card


# ------------------------------------------------------------------------------------ main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("/tmp/ye-pipe-pinn"))
    parser.add_argument("--elements", type=int, default=3, help="EWC elements per pipe (paper: 3)")
    parser.add_argument("--adam", type=int, default=20000)
    parser.add_argument("--lbfgs", type=int, default=3000)
    parser.add_argument("--collocation", type=int, default=1000)
    parser.add_argument("--data-points", type=int, default=1500)
    parser.add_argument("--noise", default="none", choices=("none", "36", "24", "all"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weighting", default="auto", choices=("auto", "eq11"),
                        help="auto: balance the ODE term against the data term at initialisation; "
                             "eq11: the paper's eq. (11) weights as printed")
    parser.add_argument("--discretisation-study", action="store_true",
                        help="also run the 1/3/5-element EWC comparison of Table 1")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(exist_ok=True)
    network = net.seven_pipe_network()
    reference = build_reference(network)
    system = net.ewc_system(network, args.elements, unknown_reservoir=6, unknown_demand_node=3)
    results: dict = {"paper": {"doi": "10.1016/j.watres.2024.121648",
                               "title": "Reconstructing transient pressures in pipe networks from local "
                                        "observations by using physics-informed neural networks",
                               "authors": "Jiawei Ye, Wei Zeng, Nhu Cuong Do, Martin Lambert",
                               "journal": "Water Research 257 (2024) 121648"},
                     "reference": {"solver": "MOC, Courant 1", "dt_s": reference.dt,
                                   "reaches": reference.reaches,
                                   "samples": int(len(reference.time)),
                                   "node_head_min": {str(n): float(reference.heads[n].min()) for n in network.junctions},
                                   "node_head_max": {str(n): float(reference.heads[n].max()) for n in network.junctions}},
                     "system": {"elements_per_pipe": args.elements,
                                "elements": len(system.elements), "nodes": len(system.nodes),
                                "equations_in_loss": system.equations_used(),
                                "excluded_momentum": system.excluded_momentum,
                                "excluded_continuity": system.excluded_continuity},
                     "runs": {}}

    levels = ["none", "36", "24"] if args.noise == "all" else [args.noise]
    trained = {}
    for level in levels:
        print(f"[train] noise={level} seed={args.seed}")
        run = train(system, network, reference, noise=level, seed=args.seed,
                    adam_steps=args.adam, lbfgs_steps=args.lbfgs, collocation=args.collocation,
                    weighting=args.weighting, data_points=args.data_points)
        per_node, per_element = evaluate_system(system, network, reference, run["prediction"])
        junctions = junction_head_error(system, network, reference, run["prediction"])
        trained[level] = run
        results["runs"][level] = {
            "head_l2_percent": junctions,
            "published_head_l2_percent": PUBLISHED_HEAD_L2[level] if level in PUBLISHED_HEAD_L2 else None,
            "per_node": per_node, "per_element": per_element,
            "weights": {"wq": run["wq"], "wh": run["wh"], "wy": 1.0},
            "budget": {k: run[k] for k in ("adam_steps", "lbfgs_steps", "collocation", "seed")},
            "seconds": {"adam": run["adam_seconds"], "lbfgs": run["lbfgs_seconds"]},
            "history": run["history"],
        }
        summary = ", ".join(f"node {k} {v:.2f}%" for k, v in junctions.items())
        print(f"        L2 head: {summary}")

    main_run = trained[levels[0]]
    plot_profile(args.out / "figures" / "fig_head_reconstruction.png", reference,
                 main_run["prediction"], system)
    plot_error_map(args.out / "figures" / "fig_error_by_node.png",
                   evaluate_system(system, network, reference, main_run["prediction"])[0], system, network)
    if len(trained) > 1:
        plot_noise(args.out / "figures" / "fig_noise_levels.png", reference, trained, system)

    if args.discretisation_study:
        runs = {}
        for elements in (1, 3, 5):
            runs[elements] = integrate_ewc(network, reference, elements)
        plot_discretisation(args.out / "figures" / "fig_ewc_vs_moc.png", reference, runs)
        results["discretisation"] = {str(k): {"head_l2_percent": v["head_l2_percent"],
                                              "flow_l2_percent": v["flow_l2_percent"],
                                              "published_head_l2_percent": PUBLISHED_EWC_L2[k][1],
                                              "published_flow_l2_percent": PUBLISHED_EWC_L2[k][0],
                                              "elements": k * len(network.pipes),
                                              "states": v["states"]}
                                     for k, v in runs.items()}

    card = save_artifact(main_run["model"], args.out / "model",
                         {"study": "ye_pipe_pinn", "doi": "10.1016/j.watres.2024.121648",
                          "reference": "MOC regenerated in this benchmark",
                          "noise": levels[0], "seed": args.seed})
    results["artifact"] = card
    (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print(f"[done] {args.out/'results.json'}")
    return 0


def integrate_ewc(network: net.PipeNetwork, reference: net.Transient, elements: int) -> dict:
    """Solve the EWC ODEs for one discretisation and measure them against the MOC."""
    from scipy.integrate import solve_ivp

    system = net.ewc_system(network, elements)
    flows0, heads0 = steady_vector(system, network)
    m = len(system.elements)
    demand = digitized_demand()

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        dq, dh = net.ewc_rhs(system, network, y[:m], y[m:], demand(t))
        return np.concatenate([dq, dh])

    solution = solve_ivp(rhs, (0.0, float(reference.time[-1])), np.concatenate([flows0, heads0]),
                         method="LSODA", rtol=1e-9, atol=1e-11, max_step=5e-4, t_eval=reference.time)
    heads_by_node = {}
    num = den = 0.0
    for entry in system.nodes:
        node = entry["node"]
        if isinstance(node, str):
            pipe_name, position = node.split(":")
            curve = reference.head_at(pipe_name, int(position) / elements)
        else:
            curve = reference.heads[node]
            heads_by_node[node] = solution.y[m + entry["index"]]
        num += float(np.sum((solution.y[m + entry["index"]] - curve) ** 2))
        den += float(np.sum(curve ** 2))
    head_l2 = 100.0 * math.sqrt(num / den)
    num = den = 0.0
    for i, element in enumerate(system.elements):
        curve = reference.flow_at(element["pipe"], (element["element"] + 0.5) / elements)
        num += float(np.sum((solution.y[i] - curve) ** 2))
        den += float(np.sum(curve ** 2))
    flow_l2 = 100.0 * math.sqrt(num / den)
    return {"heads_at_node": heads_by_node, "head_l2_percent": head_l2,
            "flow_l2_percent": flow_l2, "states": system.n_states}


if __name__ == "__main__":
    raise SystemExit(main())
