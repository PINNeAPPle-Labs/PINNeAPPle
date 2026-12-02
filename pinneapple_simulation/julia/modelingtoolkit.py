"""A thermal-fluid circuit built from acausal components in ModelingToolkit, and the same circuit in Modelica (#506).

ModelingToolkit is Julia's acausal-modelling library: components declare ports, `connect` ties ports together, and
the tool turns the network into the ODE system -- the Julia counterpart of the Modelica path
:mod:`pinneapple_simulation.external_solvers.modelica` (#459) already had, with symbolic index reduction and
structural simplification instead of a Modelica tool.

The circuit is a lumped heat exchanger: a heater delivers ``Q`` into a wall node (``C_wall``), the wall exchanges heat
with a fluid node (``C_fluid``) through ``R_wall`` and leaks to ambient through ``R_leak``, and the fluid leaves at
its own temperature carrying ``mdot_cp * (T_fluid - T_amb)`` away. At steady state the energy balance has a closed
form, and that is the physics check on every row of the sweep -- not a comparison of the solver with itself::

    Q_f = Q / (1 + (1 / mdot_cp + R_wall) / R_leak)
    T_fluid = T_amb + Q_f / mdot_cp          T_wall = T_fluid + Q_f * R_wall

    from pinneapple_simulation.julia.modelingtoolkit import CircuitParams, simulate_circuit, sweep_circuit

    run = simulate_circuit(CircuitParams(Q=1000.0), t_end=1800.0)      # T_wall(t), T_fluid(t)
    table = sweep_circuit([CircuitParams(Q=q) for q in (500.0, 1000.0, 2000.0)])   # a dataset, checked

The Modelica comparison (:func:`compare_with_modelica`) runs the same equations written in Modelica through
OpenModelica when it is installed, and says so when it is not -- it never reports agreement it did not measure.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

__all__ = [
    "CircuitParams",
    "MODELICA_MODEL",
    "available",
    "compare_with_modelica",
    "simulate_circuit",
    "steady_state",
    "sweep_circuit",
]


@dataclass(frozen=True)
class CircuitParams:
    """The circuit's parameters, in SI units (the ones the Modelica model declares)."""

    Q: float = 1000.0        # heater power [W]
    C_wall: float = 5.0e3    # wall heat capacity [J/K]
    C_fluid: float = 2.0e3   # fluid heat capacity [J/K]
    R_wall: float = 1.0e-2   # wall -> fluid thermal resistance [K/W]
    R_leak: float = 0.5      # wall -> ambient leak [K/W]
    T_amb: float = 293.15    # ambient and inlet temperature [K]
    mdot_cp: float = 500.0   # mass flow times specific heat [W/K]

    def julia_kwargs(self) -> str:
        """The parameters as a Julia keyword-argument list (``Q = 1000.0, C_wall = 5000.0, ...``)."""
        return ", ".join(f"{key} = {float(value)!r}" for key, value in asdict(self).items())


def steady_state(params: CircuitParams) -> dict[str, float]:
    """The energy balance at ``t -> inf``, in closed form: ``{"Q_fluid", "T_fluid", "T_wall"}``.

    The heater's power leaves through the fluid (``mdot_cp * (T_fluid - T_amb)``) and through the leak, so the
    fluid's share is ``Q_f = Q / (1 + (1/mdot_cp + R_wall)/R_leak)``.
    """
    q_fluid = params.Q / (1.0 + (1.0 / params.mdot_cp + params.R_wall) / params.R_leak)
    t_fluid = params.T_amb + q_fluid / params.mdot_cp
    t_wall = t_fluid + q_fluid * params.R_wall
    return {"Q_fluid": float(q_fluid), "T_fluid": float(t_fluid), "T_wall": float(t_wall)}


MODELICA_MODEL = """model PINNeAPPleThermalCircuit
  "The same thermal-fluid circuit as the ModelingToolkit one, written in Modelica (no library needed)"
  parameter Real Q(unit="W") = 1000;
  parameter Real C_wall(unit="J/K") = 5000;
  parameter Real C_fluid(unit="J/K") = 2000;
  parameter Real R_wall(unit="K/W") = 0.01;
  parameter Real R_leak(unit="K/W") = 0.5;
  parameter Real T_amb(unit="K") = 293.15;
  parameter Real mdot_cp(unit="W/K") = 500;
  Real T_wall(unit="K", start=T_amb, fixed=true);
  Real T_fluid(unit="K", start=T_amb, fixed=true);
equation
  C_wall * der(T_wall) = Q - (T_wall - T_fluid) / R_wall - (T_wall - T_amb) / R_leak;
  C_fluid * der(T_fluid) = (T_wall - T_fluid) / R_wall - mdot_cp * (T_fluid - T_amb);
end PINNeAPPLEThermalCircuit;
"""
"""The Modelica version of the circuit: the same two-node energy balance, in Modelica's syntax."""


JULIA_SOURCE = r'''
module PinneappleThermal

using ModelingToolkit
using ModelingToolkit: t_nounits as t, D_nounits as D
import DifferentialEquations as DE

"""A thermal port: the node temperature, and the heat flow into the component (Modelica's HeatPort)."""
@connector function ThermalPort(; name)
    # `connect=Flow` is what tells ModelingToolkit that q is the flow variable of the connector (the one `connect`
    # sums); without it the circuit comes out unbalanced -- 7 equations and 4 states -- instead of solvable
    @variables T(t) q(t) [connect=Flow]
    System(Equation[], t, [T, q], []; name=name)     # no equations: the port's unknowns are named explicitly
end

"""A lumped thermal capacity: ``C dT/dt = q``."""
@component function HeatCapacitor(; name, C, T0)
    @named port = ThermalPort()
    @parameters C=C
    eqs = [D(port.T) ~ port.q / C]
    System(eqs, t; systems=[port], name=name, initial_conditions=Dict(port.T => T0))
end

"""A thermal resistance between two ports: ``q_a = (T_a - T_b)/R``, and the heat is conserved."""
@component function ThermalResistor(; name, R)
    @named a = ThermalPort()
    @named b = ThermalPort()
    @parameters R=R
    eqs = [a.q ~ (a.T - b.T) / R, a.q + b.q ~ 0]
    System(eqs, t; systems=[a, b], name=name)
end

"""A prescribed heat inflow ``Q`` into the network."""
@component function HeatSource(; name, Q)
    @named port = ThermalPort()
    @parameters Q=Q
    eqs = [port.q ~ -Q]
    System(eqs, t; systems=[port], name=name)
end

"""An ideal temperature: the port is held at ``T_ref``."""
@component function FixedTemperature(; name, T_ref)
    @named port = ThermalPort()
    @parameters T_ref=T_ref
    eqs = [port.T ~ T_ref]
    System(eqs, t; systems=[port], name=name)
end

"""A fluid stream leaving the port: it carries ``mdot_cp * (T - T_in)`` away."""
@component function ConvectiveOutlet(; name, mdot_cp, T_in)
    @named port = ThermalPort()
    @parameters mdot_cp=mdot_cp T_in=T_in
    eqs = [port.q ~ mdot_cp * (port.T - T_in)]
    System(eqs, t; systems=[port], name=name)
end

"""The circuit: heater -> wall node -> (resistance) -> fluid node -> outlet, with a leak from the wall to ambient."""
function thermal_circuit(; Q=1000.0, C_wall=5.0e3, C_fluid=2.0e3, R_wall=1.0e-2, R_leak=0.5,
                         T_amb=293.15, mdot_cp=500.0)
    @named heater = HeatSource(Q=Q)
    @named wall = HeatCapacitor(C=C_wall, T0=T_amb)
    @named fluid = HeatCapacitor(C=C_fluid, T0=T_amb)
    @named r_wall = ThermalResistor(R=R_wall)
    @named r_leak = ThermalResistor(R=R_leak)
    @named ambient = FixedTemperature(T_ref=T_amb)
    @named outlet = ConvectiveOutlet(mdot_cp=mdot_cp, T_in=T_amb)
    connections = [
        connect(heater.port, wall.port),
        connect(wall.port, r_wall.a),
        connect(r_wall.b, fluid.port),
        connect(fluid.port, outlet.port),
        connect(wall.port, r_leak.a),
        connect(r_leak.b, ambient.port),
    ]
    # the two node temperatures are exposed by name instead of being looked for among the simplified unknowns:
    # structural simplification renames a state after whichever subsystem it met first, so `wall₊port₊T` is not a
    # name the caller can rely on. As observed variables they keep the names this model gives them.
    @variables T_wall(t) T_fluid(t)
    observed_eqs = [T_wall ~ wall.port.T, T_fluid ~ fluid.port.T]
    # the subsystems have to be named here: `connect` names their ports, and the parent has to be told which
    # systems those names belong to (ModelingToolkit 11 does not infer them from the equations)
    @named circuit = System(connections, t; systems=[heater, wall, fluid, r_wall, r_leak, ambient, outlet],
                            observed=observed_eqs)
    return structural_simplify(circuit), T_wall, T_fluid
end

"""Simulate the circuit and return the unknowns by name."""
function simulate_circuit(; Q=1000.0, C_wall=5.0e3, C_fluid=2.0e3, R_wall=1.0e-2, R_leak=0.5,
                          T_amb=293.15, mdot_cp=500.0, t_end=1800.0, saveat=nothing, alg_name="Rodas5P",
                          reltol=1e-9, abstol=1e-11)
    sys, T_wall, T_fluid = thermal_circuit(; Q=Q, C_wall=C_wall, C_fluid=C_fluid, R_wall=R_wall, R_leak=R_leak,
                                           T_amb=T_amb, mdot_cp=mdot_cp)
    prob = DE.ODEProblem(sys, [], (0.0, Float64(t_end)))
    alg = Core.eval(DE, Meta.parse(String(alg_name)))
    alg = alg isa Type ? alg() : alg        # `Rodas5P` is a type; `solve` wants the instance
    kw = (reltol=Float64(reltol), abstol=Float64(abstol))
    kw = saveat === nothing ? kw : (; kw..., saveat=Float64.(saveat))
    sol = DE.solve(prob, alg; kw...)
    y = Array(sol)
    return Dict{String,Any}(
        "t" => Float64.(collect(sol.t)),
        "names" => String.(string.(unknowns(sys))),
        "T_wall" => Float64.(collect(sol[T_wall])),
        "T_fluid" => Float64.(collect(sol[T_fluid])),
        "values" => y isa Matrix{Float64} ? y : Matrix{Float64}(y),
        "retcode" => string(sol.retcode),
        "success" => DE.SciMLBase.successful_retcode(sol),
    )
end

end # module
'''

_MTK = None


def _module():
    """The loaded ``PinneappleThermal`` module (starts Julia, loads ModelingToolkit on first use)."""
    global _MTK
    if _MTK is None:
        from .runtime import session

        jl = session("ModelingToolkit")
        jl.eval(JULIA_SOURCE)
        _MTK = jl.eval("PinneappleThermal")
    return _MTK


def available() -> bool:
    """True when ModelingToolkit loads from the pinned environment and the circuit module compiles."""
    try:
        _module()
        return True
    except Exception:                                             # noqa: BLE001 - an availability probe
        return False


def _values_by_name(result: dict) -> dict[str, np.ndarray]:
    names = [str(name) for name in result["names"]]
    values = np.asarray(result["values"], dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for row, name in zip(values, names, strict=False):
        out[name] = row
    return out


def simulate_circuit(params: CircuitParams, *, t_end: float = 1800.0, n_points: int = 121,
                     alg: str = "Rodas5P", rtol: float = 1e-9, atol: float = 1e-11) -> dict[str, Any]:
    """Simulate the circuit and return ``{"t", "T_wall", "T_fluid", "success", "steady_state", ...}``.

    The two node temperatures come back under the names the Julia model gives them (``T_wall``, ``T_fluid``), as
    observed variables: structural simplification renames a state after whichever subsystem it met first, so the raw
    unknown names are not something to match on. They are reported beside the unknowns, not instead of them.
    """
    saveat = np.linspace(0.0, float(t_end), int(n_points))
    result = _module().simulate_circuit(**{key: float(value) for key, value in asdict(params).items()},
                                        t_end=float(t_end), saveat=saveat, alg_name=str(alg),
                                        reltol=float(rtol), abstol=float(atol))
    by_name = _values_by_name(result)
    named = {}
    for node in ("T_wall", "T_fluid"):
        if node in result:
            named[node] = np.asarray(result[node], dtype=np.float64)
    for name, values in by_name.items():
        named.setdefault(name, values)
    expected = steady_state(params)
    t = np.asarray(result["t"], dtype=np.float64)
    final = {key: float(named[key][-1]) for key in ("T_wall", "T_fluid") if key in named}
    return {
        "t": t,
        **named,
        "success": bool(result["success"]),
        "retcode": str(result["retcode"]),
        "params": params,
        "steady_state": expected,
        "reached": final,
        "steady_state_error": {key: abs(final[key] - expected[key]) / abs(expected[key])
                               for key in final},
        "unknowns": sorted(by_name),
    }


def sweep_circuit(designs: list[CircuitParams], *, t_end: float = 1800.0, n_points: int = 61,
                  alg: str = "Rodas5P") -> dict[str, np.ndarray]:
    """Run every design and return one rectangular table: the parameters, the simulated steady state, and the error.

    This is the dataset step of the issue: one row per design, the simulated end of the transient beside the closed
    form, and the relative difference between them as a column -- a dataset a surrogate can be fitted to, with its
    physics check carried along.
    """
    rows: list[dict[str, float]] = []
    for params in designs:
        run = simulate_circuit(params, t_end=t_end, n_points=n_points, alg=alg)
        row = {f"param_{key}": float(value) for key, value in asdict(params).items()}
        for key in ("T_wall", "T_fluid"):
            row[f"sim_{key}"] = float(run["reached"][key])
            row[f"exact_{key}"] = float(run["steady_state"][key])
            row[f"error_{key}"] = float(run["steady_state_error"][key])
        row["success"] = float(run["success"])
        rows.append(row)
    table: dict[str, np.ndarray] = {}
    if rows:
        for key in rows[0]:
            table[key] = np.array([row[key] for row in rows], dtype=np.float64)
    return table


def compare_with_modelica(params: CircuitParams, *, t_end: float = 1800.0, n_points: int = 61) -> dict[str, Any]:
    """The ModelingToolkit circuit against the same circuit in Modelica, through OpenModelica (#459 path).

    Returns ``{"ran", "reason", "max_relative_difference", "modelica", "toolkit"}``. ``ran`` is False -- with the
    reason -- when OpenModelica is not installed here; the difference is then absent, never assumed.
    """
    from ..external_solvers.modelica.omc import omc_available, simulate_mo

    toolkit = simulate_circuit(params, t_end=t_end, n_points=n_points)
    how = omc_available()
    if how is None:
        return {"ran": False,
                "reason": "OpenModelica is not installed here (no `omc` on PATH and no docker image); install "
                          "OpenModelica to run the Modelica side of this comparison",
                "max_relative_difference": None, "toolkit": toolkit, "modelica": None}
    import tempfile
    from pathlib import Path

    work = Path(tempfile.mkdtemp(prefix="pinneapple_mo_"))
    model_path = work / "PINNeAPPleThermalCircuit.mo"
    model_path.write_text(MODELICA_MODEL, encoding="utf-8")
    parameters = {key: float(value) for key, value in asdict(params).items()}
    model = simulate_mo(model_path, "PINNeAPPleThermalCircuit", stop_time=float(t_end),
                        number_of_intervals=int(n_points), parameters=parameters,
                        variables=["T_wall", "T_fluid"], workdir=work)
    t_toolkit = np.asarray(toolkit["t"], dtype=np.float64)
    t_model = np.asarray(model["time"], dtype=np.float64)
    worst = 0.0
    for key in ("T_wall", "T_fluid"):
        ref = np.interp(t_toolkit, t_model, np.asarray(model[key], dtype=np.float64))
        sim = np.asarray(toolkit[key], dtype=np.float64)
        worst = max(worst, float(np.max(np.abs(sim - ref) / np.abs(ref))))
    return {"ran": True, "reason": "", "max_relative_difference": worst,
            "toolkit": toolkit, "modelica": model, "how": how}
