"""Pipe-network transient solver and the elastic water column (EWC) system it feeds.

This is the reference machinery for the Ye et al. (2024) replication
(``benchmarks/industrial/ye_pipe_pinn``). Two models of the same network live here:

* :func:`moc_transient` — the method of characteristics (MOC), Wylie & Streeter's
  compatibility solution of the 1-D unsteady pipe equations on a Courant-1 grid. It is the
  *reference*: the paper generates its own training data with it (Ye et al., §3.1.1), so a
  reproduction that cannot read the authors' files regenerates the reference the same way.
* :func:`ewc_system` — the elastic water column model (Zeng, Zecchin & Lambert 2022;
  Ye et al. eqs. 1-3), which writes the same network as a set of ODEs, one per pipe element
  and one per node. This is what the PINN embeds as its physics.

Equations, as printed in Ye et al. (2024) §2.1 with ``L = l/(g A)``, ``R = f l/(2 g D A^2)``
and ``C = g A l / a^2`` per element of length ``l``:

    dq/dt = -L^-1 R |q| q + L^-1 A_I^T h_I + L^-1 A_R^T h_R      (1)
    dh_I/dt = (1/2 |A_I| C)^-1 (A_I q - D_I sqrt(h_I))           (2)

Written per element and per node, with the element's storage split half to each of its
two ends, (1) and (2) are

    dq_k/dt = (g A / l_k) (h_start - h_end) - f / (2 D A) q_k |q_k|
    dh_j/dt = (a^2 / (g A)) (sum of flows into j - sum out of j - demand_j) / l_j

with ``l_j`` the half-element lengths meeting at ``j``. The construction is checked against
the MOC and against the paper's own discretisation table (``test_network.py``).

Units are SI throughout: m, s, m^3/s, m of head.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.80665


@dataclass(frozen=True)
class Pipe:
    """One straight pipe segment of constant section."""

    name: str
    start: int
    end: int
    length: float = 50.0
    diameter: float = 0.2
    wave_speed: float = 1000.0
    friction: float = 0.012

    @property
    def area(self) -> float:
        return np.pi * self.diameter ** 2 / 4.0

    @property
    def impedance(self) -> float:
        """``B = a / (g A)``: the head change per unit flow along a characteristic."""
        return self.wave_speed / (G * self.area)


@dataclass
class PipeNetwork:
    """A network of pipes between junctions, with fixed-head reservoirs and one demand node."""

    pipes: list[Pipe]
    reservoirs: dict[int, float]
    demand_node: int

    @property
    def junctions(self) -> list[int]:
        nodes = {p.start for p in self.pipes} | {p.end for p in self.pipes}
        return sorted(nodes - set(self.reservoirs))

    def check(self) -> list[str]:
        """Topology problems that would make the transient meaningless."""
        problems = []
        for junction in self.junctions:
            touching = [p for p in self.pipes if junction in (p.start, p.end)]
            if len(touching) < 2:
                problems.append(f"node {junction} touches {len(touching)} pipe(s): a dead end")
        if self.demand_node not in self.junctions:
            problems.append(f"demand node {self.demand_node} is not a junction")
        for pipe in self.pipes:
            if pipe.start == pipe.end:
                problems.append(f"pipe {pipe.name} starts and ends at node {pipe.start}")
            if pipe.length <= 0 or pipe.diameter <= 0 or pipe.wave_speed <= 0:
                problems.append(f"pipe {pipe.name} has a non-positive parameter")
        return problems


def seven_pipe_network() -> PipeNetwork:
    """The 7-pipe network of Ye et al. §3.1.1 (also Zeng et al. 2022), Fig. 2a.

    Reservoir 6 at 50 m, reservoir 7 at 48 m; five junctions; the demand sits at node 3.
    Every pipe is 50 m of 0.2 m internal diameter, a = 1000 m/s, f = 0.012.
    """
    return PipeNetwork(
        pipes=[
            Pipe("P1", 6, 1),
            Pipe("P2", 1, 2),
            Pipe("P3", 2, 3),
            Pipe("P4", 3, 4),
            Pipe("P5", 4, 7),
            Pipe("P6", 1, 5),
            Pipe("P7", 5, 2),
        ],
        reservoirs={6: 50.0, 7: 48.0},
        demand_node=3,
    )


# ---------------------------------------------------------------------------- steady state

def pipe_flow_from_head(pipe: Pipe, dh: float) -> float:
    """Steady Darcy-Weisbach flow for a head difference ``dh``: ``Q = sign(dh) sqrt(2 g D A^2 |dh| / (f L))``."""
    return float(np.sign(dh) * np.sqrt(2.0 * G * pipe.diameter * pipe.area ** 2 * abs(dh)
                                    / (pipe.friction * pipe.length)))


def steady_state(network: PipeNetwork, demand: float = 0.0, *, tol: float = 1e-10) -> dict:
    """Heads at the junctions and flows in the pipes for a constant demand (Newton on the heads).

    The equations are the nodal continuity balances with the steady friction law; the
    Jacobian is assembled analytically. Returns ``{"heads": {node: h}, "flows": {pipe: q}}``.
    """
    from scipy.optimize import root

    junctions = network.junctions
    index = {node: i for i, node in enumerate(junctions)}
    fixed = dict(network.reservoirs)

    def head(node: int, x: np.ndarray) -> float:
        return x[index[node]] if node in index else fixed[node]

    def residuals(x: np.ndarray) -> np.ndarray:
        balance = np.zeros(len(junctions))
        for pipe in network.pipes:
            q = pipe_flow_from_head(pipe, head(pipe.start, x) - head(pipe.end, x))
            if pipe.start in index:
                balance[index[pipe.start]] -= q
            if pipe.end in index:
                balance[index[pipe.end]] += q
        balance[index[network.demand_node]] -= demand
        return balance

    guess = np.linspace(min(fixed.values()), max(fixed.values()), len(junctions))
    solution = root(residuals, guess, tol=tol)
    if not solution.success and np.abs(residuals(solution.x)).max() > 1e-6:
        raise RuntimeError(f"steady state did not converge: {solution.message}")
    heads = {node: float(head(node, solution.x)) for node in junctions}
    flows = {pipe.name: pipe_flow_from_head(pipe, heads.get(pipe.start, fixed.get(pipe.start))
                                            - heads.get(pipe.end, fixed.get(pipe.end)))
             for pipe in network.pipes}
    return {"heads": heads, "flows": flows}


# ------------------------------------------------------------------------ method of characteristics

@dataclass
class Transient:
    """Result of a MOC run: time, heads at the nodes, flows along each pipe."""

    time: np.ndarray
    heads: dict[int, np.ndarray]          # node -> head(t)
    flows: dict[str, np.ndarray]          # pipe -> flow(t) at the upstream end
    pipe_heads: dict[str, np.ndarray]     # pipe -> head(t, x), shape (nt, n_reaches + 1)
    pipe_flows: dict[str, np.ndarray]     # pipe -> flow(t, x), same shape
    reaches: int
    dx: float
    dt: float

    def head_at(self, pipe: str, fraction: float) -> np.ndarray:
        """Head history at a fraction of a pipe's length (0 = start, 1 = end)."""
        column = int(round(fraction * self.reaches))
        return self.pipe_heads[pipe][:, column]

    def flow_at(self, pipe: str, fraction: float) -> np.ndarray:
        """Flow history at a fraction of a pipe's length."""
        column = int(round(fraction * self.reaches))
        return self.pipe_flows[pipe][:, column]


def moc_transient(network: PipeNetwork, demand_fn, *, t_end: float, reaches: int = 40,
                  steady_demand: float = 0.0, record_every: int = 1) -> Transient:
    """Transient of the network by the method of characteristics.

    ``demand_fn(t)`` gives the demand at ``network.demand_node`` in m^3/s. The grid is
    Courant-1 (``dt = dx / a``) with the same number of reaches in every pipe of equal length.
    ``steady_demand`` is the demand of the initial steady state, i.e. the flow the transient
    departs from.

    Compatibility equations and the junction boundary condition follow Wylie & Streeter
    (1993), ch. 3: along ``dx/dt = +a`` ``H = C_P - B Q``, along ``dx/dt = -a``
    ``H = C_M + B Q``; at a node the heads meet and the flows balance against the demand.
    """
    problems = network.check()
    if problems:
        raise ValueError("; ".join(problems))
    lengths = {round(pipe.length, 9) for pipe in network.pipes}
    if len(lengths) != 1:
        raise ValueError("every pipe of the network must have the same length for a Courant-1 grid")
    dx = network.pipes[0].length / reaches
    dt = dx / network.pipes[0].wave_speed
    steps = int(round(t_end / dt))

    steady = steady_state(network, steady_demand)
    heads = {node: steady["heads"][node] for node in network.junctions}
    # a pipe starts from its steady flow, distributed linearly in head along the pipe
    pipe_h = {}
    for pipe in network.pipes:
        h_start = heads.get(pipe.start, network.reservoirs.get(pipe.start))
        h_end = heads.get(pipe.end, network.reservoirs.get(pipe.end))
        pipe_h[pipe.name] = np.linspace(h_start, h_end, reaches + 1)
    pipe_q = {pipe.name: np.full(reaches + 1, steady["flows"][pipe.name]) for pipe in network.pipes}

    kept = list(range(0, steps + 1, record_every))
    time = np.array([step * dt for step in kept])
    head_hist = {node: np.zeros(len(kept)) for node in network.junctions}
    flow_hist = {pipe.name: np.zeros(len(kept)) for pipe in network.pipes}
    pipe_hist = {pipe.name: np.zeros((len(kept), reaches + 1)) for pipe in network.pipes}
    flow_field = {pipe.name: np.zeros((len(kept), reaches + 1)) for pipe in network.pipes}

    ends = {node: [] for node in set(network.junctions) | set(network.reservoirs)}
    for pipe in network.pipes:
        ends[pipe.start].append((pipe, "start"))
        ends[pipe.end].append((pipe, "end"))

    def record(slot: int) -> None:
        for node in network.junctions:
            head_hist[node][slot] = heads[node]
        for pipe in network.pipes:
            flow_hist[pipe.name][slot] = pipe_q[pipe.name][0]
            pipe_hist[pipe.name][slot] = pipe_h[pipe.name]
            flow_field[pipe.name][slot] = pipe_q[pipe.name]

    record(0)
    slot = 1
    for step in range(1, steps + 1):
        t = step * dt
        new_h, new_q = {}, {}
        # interior points, one characteristic from each side
        for pipe in network.pipes:
            b = pipe.impedance
            r = pipe.friction * dx / (2.0 * G * pipe.diameter * pipe.area ** 2)
            h_old, q_old = pipe_h[pipe.name], pipe_q[pipe.name]
            h_new, q_new = h_old.copy(), q_old.copy()
            q = q_old
            cp = h_old[:-2] + b * q[:-2] - r * q[:-2] * np.abs(q[:-2])
            cm = h_old[2:] - b * q[2:] + r * q[2:] * np.abs(q[2:])
            h_new[1:-1] = 0.5 * (cp + cm)
            q_new[1:-1] = (cp - h_new[1:-1]) / b
            new_h[pipe.name], new_q[pipe.name] = h_new, q_new

        # boundaries: reservoirs first (fixed head), then the junctions (unknown head)
        demand = float(demand_fn(t))
        for node, connections in ends.items():
            if node in network.reservoirs:
                fixed_head = network.reservoirs[node]
                for pipe, side in connections:
                    b = pipe.impedance
                    r = pipe.friction * dx / (2.0 * G * pipe.diameter * pipe.area ** 2)
                    if side == "start":
                        neighbour_h = pipe_h[pipe.name][1]
                        neighbour_q = pipe_q[pipe.name][1]
                        cm = neighbour_h - b * neighbour_q + r * neighbour_q * abs(neighbour_q)
                        new_q[pipe.name][0] = (fixed_head - cm) / b
                        new_h[pipe.name][0] = fixed_head
                    else:
                        neighbour_h = pipe_h[pipe.name][-2]
                        neighbour_q = pipe_q[pipe.name][-2]
                        cp = neighbour_h + b * neighbour_q - r * neighbour_q * abs(neighbour_q)
                        new_q[pipe.name][-1] = (cp - fixed_head) / b
                        new_h[pipe.name][-1] = fixed_head
                continue
            # a junction: sum of the characteristic relations against the nodal continuity
            numerator, denominator = 0.0, 0.0
            for pipe, side in connections:
                b = pipe.impedance
                r = pipe.friction * dx / (2.0 * G * pipe.diameter * pipe.area ** 2)
                if side == "end":                     # flow arrives here: C+ relation
                    neighbour_h = pipe_h[pipe.name][-2]
                    neighbour_q = pipe_q[pipe.name][-2]
                    cp = neighbour_h + b * neighbour_q - r * neighbour_q * abs(neighbour_q)
                    numerator += cp / b
                else:                                 # flow leaves here: C- relation
                    neighbour_h = pipe_h[pipe.name][1]
                    neighbour_q = pipe_q[pipe.name][1]
                    cm = neighbour_h - b * neighbour_q + r * neighbour_q * abs(neighbour_q)
                    numerator += cm / b
                denominator += 1.0 / b
            node_demand = demand if node == network.demand_node else 0.0
            junction_head = (numerator - node_demand) / denominator
            heads[node] = junction_head
            for pipe, side in connections:
                b = pipe.impedance
                r = pipe.friction * dx / (2.0 * G * pipe.diameter * pipe.area ** 2)
                if side == "end":
                    neighbour_h, neighbour_q = pipe_h[pipe.name][-2], pipe_q[pipe.name][-2]
                    cp = neighbour_h + b * neighbour_q - r * neighbour_q * abs(neighbour_q)
                    new_q[pipe.name][-1] = (cp - junction_head) / b
                    new_h[pipe.name][-1] = junction_head
                else:
                    neighbour_h, neighbour_q = pipe_h[pipe.name][1], pipe_q[pipe.name][1]
                    cm = neighbour_h - b * neighbour_q + r * neighbour_q * abs(neighbour_q)
                    new_q[pipe.name][0] = (junction_head - cm) / b
                    new_h[pipe.name][0] = junction_head

        pipe_h, pipe_q = new_h, new_q
        if step in kept:
            record(slot)
            slot += 1

    return Transient(time=time, heads=head_hist, flows=flow_hist, pipe_heads=pipe_hist,
                     pipe_flows=flow_field, reaches=reaches, dx=dx, dt=dt)


# ------------------------------------------------------------------------------ EWC ODE system

@dataclass
class EwcSystem:
    """The network as a set of ODEs: one flow per element, one head per non-reservoir node.

    ``element_flow[i]`` and ``node_head[i]`` are indices into the PINN's output vector, so the
    same object orders the network's state for the solver and for the network training.
    """

    elements: list[dict]                  # {"pipe", "index", "start", "end", "length", "area", ...}
    nodes: list[dict]                     # {"node", "index", "length", "kind"}
    element_flow_index: dict[int, int]
    node_head_index: dict[int, int]
    excluded_momentum: list[int] = field(default_factory=list)
    excluded_continuity: list[int] = field(default_factory=list)

    @property
    def n_states(self) -> int:
        return len(self.elements) + len(self.nodes)

    def equations_used(self) -> int:
        return (len(self.elements) - len(self.excluded_momentum)
                + len(self.nodes) - len(self.excluded_continuity))


def ewc_system(network: PipeNetwork, elements_per_pipe: int, *,
               unknown_reservoir: int | None = None,
               unknown_demand_node: int | None = None) -> EwcSystem:
    """Discretise every pipe into ``elements_per_pipe`` elements and assemble the EWC state.

    ``unknown_reservoir`` drops the momentum equation of the element adjacent to that
    reservoir (its head is not known in the reconstruction); ``unknown_demand_node`` drops the
    continuity equation at that junction (its demand is not known either). Both are what
    Ye et al. §3.1.2 exclude, and their exclusion is what takes the 42 ODEs of the 3-element
    model down to the 40 the paper reports in its loss function.
    """
    nodes: dict[object, dict] = {}
    elements: list[dict] = []

    def register(node, kind: str) -> None:
        if node not in nodes:
            nodes[node] = {"node": node, "kind": kind, "capacitance": 0.0, "index": None}

    for pipe in network.pipes:
        register(pipe.start, "reservoir" if pipe.start in network.reservoirs else "junction")
        register(pipe.end, "reservoir" if pipe.end in network.reservoirs else "junction")
        length = pipe.length / elements_per_pipe
        previous = pipe.start
        for k in range(elements_per_pipe):
            following = pipe.end if k == elements_per_pipe - 1 else f"{pipe.name}:{k + 1}"
            if following != pipe.end:
                register(following, "interface")
            elements.append({"pipe": pipe.name, "element": k, "start": previous,
                             "end": following, "length": length, "area": pipe.area,
                             "diameter": pipe.diameter, "friction": pipe.friction,
                             "wave_speed": pipe.wave_speed})
            previous = following

    # each element's storage, C = g A l / a^2, is split half to each of its two ends
    for element in elements:
        capacitance = G * element["area"] * element["length"] / element["wave_speed"] ** 2
        nodes[element["start"]]["capacitance"] += capacitance / 2.0
        nodes[element["end"]]["capacitance"] += capacitance / 2.0

    resolved = [item for item in nodes.values() if item["kind"] != "reservoir"]
    resolved.sort(key=lambda item: (item["kind"], str(item["node"])))
    for index, item in enumerate(resolved):
        item["index"] = index

    system = EwcSystem(elements=elements, nodes=resolved,
                       element_flow_index={i: i for i in range(len(elements))},
                       node_head_index={item["node"]: item["index"] for item in resolved})
    if unknown_reservoir is not None:
        system.excluded_momentum = [i for i, e in enumerate(elements) if e["start"] == unknown_reservoir]
    if unknown_demand_node is not None:
        system.excluded_continuity = [system.node_head_index[unknown_demand_node]]
    return system


def ewc_rhs(system: EwcSystem, network: PipeNetwork, flows: np.ndarray, heads: np.ndarray,
            demand: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Right-hand sides of eqs. (1) and (2): ``dq/dt`` for the elements, ``dh/dt`` for the nodes.

    ``flows`` and ``heads`` are indexed as in :class:`EwcSystem`.
    """
    dq = np.zeros(len(system.elements))
    dh = np.zeros(len(system.nodes))
    for i, element in enumerate(system.elements):
        area = element["area"]
        h_start = (network.reservoirs[element["start"]] if element["start"] in network.reservoirs
                   else heads[system.node_head_index[element["start"]]])
        h_end = (network.reservoirs[element["end"]] if element["end"] in network.reservoirs
                 else heads[system.node_head_index[element["end"]]])
        q = flows[i]
        dq[i] = (G * area / element["length"]) * (h_start - h_end) \
            - element["friction"] / (2.0 * element["diameter"] * area) * q * abs(q)
    for entry in system.nodes:
        node = entry["node"]
        net = 0.0
        for i, element in enumerate(system.elements):
            if element["end"] == node:
                net += flows[i]
            elif element["start"] == node:
                net -= flows[i]
        if node == network.demand_node:
            net -= demand
        dh[entry["index"]] = net / entry["capacitance"]
    return dq, dh
