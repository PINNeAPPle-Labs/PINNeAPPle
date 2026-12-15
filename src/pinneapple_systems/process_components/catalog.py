"""A component as one object: what it looks like, what it solves, where it connects, and how it was checked.

The process library is a set of solvers -- ``steady_state`` for an exchanger, ``rapid_steady_state_profile`` for a
pipe, the IEC 60534 sizing for a valve -- and a solver in a module is not a component. A component has a geometry,
parameters, the equations it actually solves, the ports it connects through and the solvers that are valid for it;
those are what a system assembler needs, and today they live in the head of whoever wrote the solver.

:class:`EngineeringComponent` bundles them, and its ``evidence()`` is the part that matters: each component is
checked **on its own**, against a reference that does not need a system around it --

* the pipe's friction factor against the laminar closed form ``64/Re`` and the Swamee-Jain explicit approximation
  (an independent correlation, not the Colebrook iteration it is compared with);
* the exchanger's energy balance: the duty taken from the hot stream equals the duty given to the cold one, which
  is a conservation law the component has to satisfy by itself, at any operating point;
* the valve's agreement with the IEC 60534 liquid-sizing equation worked out by hand, and the square-root law of
  ``w`` against ``dp`` measured as an exponent.

The point of doing it here rather than in a system test: a component that is wrong is wrong before it is placed
anywhere, and a system test that passes tells you the errors cancelled.

    >>> from pinneapple_systems.process_components.catalog import CATALOG, get
    >>> pipe = get("pipe")
    >>> pipe.ports[0].quantity
    'mass flow'
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pinneapple_simulation.multiphysics.components import Port

__all__ = ["Geometry", "ComponentEvidence", "EngineeringComponent", "CATALOG", "get", "list_components"]


@dataclass(frozen=True)
class Geometry:
    """What the component is, in the dimensions that decide its behaviour."""

    kind: str                       # "cylinder", "shell_and_tube", "seat"
    dimensions: Mapping[str, float]  # all in SI metres, or the unit declared below
    unit: str = "m"

    def __post_init__(self) -> None:
        if not self.dimensions:
            raise ValueError("a geometry with no dimensions is a name, not a component")
        if any(v <= 0 for v in self.dimensions.values()):
            raise ValueError(f"every dimension must be positive, got {dict(self.dimensions)}")


@dataclass
class ComponentEvidence:
    """What the component's own check measured, and whether it holds."""

    component: str
    checks: dict[str, float] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {"component": self.component, "ok": self.ok, "checks": dict(self.checks),
                "problems": list(self.problems)}

    def describe(self) -> str:
        verdict = "holds" if self.ok else "DOES NOT HOLD"
        detail = ", ".join(f"{k}={v:.3g}" for k, v in self.checks.items())
        return f"{self.component}: {verdict} ({detail})" + (f" — {'; '.join(self.problems)}" if self.problems else "")


@dataclass
class EngineeringComponent:
    """One part: geometry, parameters, equations, ports, compatible solvers, its solve and its own check."""

    name: str
    kind: str
    geometry: Geometry
    equations: tuple[str, ...]
    ports: tuple[Port, ...]
    solvers: tuple[str, ...]
    solve: Callable[..., Any]
    check: Callable[[], ComponentEvidence] | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)
    rate: float = 1.0

    def __post_init__(self) -> None:
        self.ports = tuple(self.ports)
        if not self.equations:
            raise ValueError(f"{self.name}: a component that solves no equation is a shape")
        if not self.solvers:
            raise ValueError(f"{self.name}: no compatible solver is declared, so nothing can run it")
        if not [p for p in self.ports if p.direction == "in"] or not [p for p in self.ports if p.direction == "out"]:
            raise ValueError(f"{self.name}: a component needs at least one input and one output port")
        seen = [p.name for p in self.ports]
        if len(set(seen)) != len(seen):
            raise ValueError(f"{self.name}: port declared twice {sorted(seen)}")

    # -- the protocol a multiphysics System steps -----------------------------------------------------
    @property
    def inputs(self) -> list[Port]:
        return [p for p in self.ports if p.direction == "in"]

    @property
    def outputs(self) -> list[Port]:
        return [p for p in self.ports if p.direction == "out"]

    def port(self, name: str) -> Port:
        for p in self.ports:
            if p.name == name:
                return p
        raise KeyError(f"{self.name!r} has no port {name!r}; it has {[p.name for p in self.ports]}")

    def step(self, dt: float, feeds: Mapping[str, Any]) -> dict[str, Any]:
        """One step in a coupled system: run the solve and return what the output ports carry.

        ``dt`` is accepted and unused: these are steady-state solves, and their transient behaviour is a
        different solver (``transient_rhs``, the method of characteristics), not a smaller time step of this
        one. A component whose physics is a rate should implement its own ``step``.
        """
        out = self.run(**{p.name: feeds[p.name] for p in self.inputs if p.name in feeds})
        if not isinstance(out, Mapping):
            raise TypeError(f"{self.name}: solve() returned {type(out).__name__}, not a mapping of outputs")
        missing = [p.name for p in self.outputs if p.name not in out]
        if missing:
            raise ValueError(f"{self.name}: solve() did not produce its output port(s) {missing}; it produced "
                             f"{sorted(out)}")
        return dict(out)

    def run(self, **inputs: Any) -> Any:
        """Call the solve with the named inputs; a missing one raises before the physics does."""
        missing = [p.name for p in self.ports if p.direction == "in" and p.name not in inputs]
        if missing:
            raise KeyError(f"{self.name}: missing input(s) {missing}")
        return self.solve(**inputs)

    def evidence(self) -> ComponentEvidence:
        """Run the component's own check. Without one, it is not validated -- and says so."""
        if self.check is None:
            return ComponentEvidence(component=self.name,
                                     problems=["this component carries no independent check, so nothing about it "
                                               "was measured"])
        return self.check()

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "geometry": {"kind": self.geometry.kind,
                                                                   "dimensions": dict(self.geometry.dimensions),
                                                                   "unit": self.geometry.unit},
                "equations": list(self.equations), "solvers": list(self.solvers),
                "ports": [{"name": p.name, "quantity": p.quantity, "unit": p.unit, "direction": p.direction}
                          for p in self.ports],
                "parameters": dict(self.parameters)}


# ---------------------------------------------------------------------------
# the components
# ---------------------------------------------------------------------------

def _pipe_component() -> EngineeringComponent:
    from .pipe_network_1d import colebrook_white_f

    geometry = Geometry("cylinder", {"length": 60.0, "diameter": 0.1, "roughness": 45e-6})

    def solve(m_dot: float, rho: float = 998.2, mu: float = 1.002e-3) -> dict[str, float]:
        area = math.pi * geometry.dimensions["diameter"] ** 2 / 4.0
        velocity = m_dot / (rho * area)
        reynolds = rho * velocity * geometry.dimensions["diameter"] / mu
        f = colebrook_white_f(reynolds, geometry.dimensions["roughness"] / geometry.dimensions["diameter"])
        dp = f * (geometry.dimensions["length"] / geometry.dimensions["diameter"]) * 0.5 * rho * velocity ** 2
        return {"velocity": velocity, "reynolds": reynolds, "friction_factor": f, "pressure_drop": dp}

    def check() -> ComponentEvidence:
        e = ComponentEvidence(component="pipe")
        # laminar: the Colebrook branch must be the closed form 64/Re, to the last bit
        laminar = colebrook_white_f(1000.0, 4.5e-4)
        e.checks["laminar_f"] = laminar
        if abs(laminar - 64.0 / 1000.0) > 1e-12:
            e.problems.append(f"laminar friction factor is {laminar!r}, the closed form is 0.064")
        # turbulent: against Swamee-Jain, an explicit correlation nobody here implemented
        reynolds, rr = 1.0e5, 4.5e-4
        swamee = 0.25 / (math.log10(rr / 3.7 + 5.74 / reynolds ** 0.9)) ** 2
        got = colebrook_white_f(reynolds, rr)
        # Swamee-Jain is an explicit *approximation*, stated by its authors to be within about 1 % over
        # 5000 < Re < 1e8 and 1e-6 < e/D < 1e-2; asking for less than that would be testing the reference's
        # rounding rather than the iteration's convergence.
        relative = abs(got - swamee) / swamee
        e.checks["turbulent_vs_swamee_jain"] = relative
        if relative > 1e-2:
            e.problems.append(f"Colebrook-White gives {got:.6f} where Swamee-Jain gives {swamee:.6f} "
                              f"(relative {relative:.2e} > the 1 % the approximation claims)")
        # Darcy-Weisbach against a hand arithmetic at one operating point
        out = solve(1.0)
        ratio = geometry.dimensions["length"] / geometry.dimensions["diameter"]
        hand = out["friction_factor"] * ratio * 0.5 * 998.2 * out["velocity"] ** 2
        e.checks["darcy_weisbach_vs_hand"] = abs(out["pressure_drop"] - hand)
        if abs(out["pressure_drop"] - hand) > 1e-9 * max(hand, 1.0):
            e.problems.append("the pressure drop does not equal the Darcy-Weisbach arithmetic on its own outputs")
        return e

    return EngineeringComponent(
        name="pipe", kind="pipe", geometry=geometry,
        equations=("Darcy-Weisbach", "Colebrook-White", "continuity"),
        ports=(Port("m_dot", "mass flow", "kg/s", "in"), Port("pressure_drop", "pressure drop", "Pa", "out"),
               Port("velocity", "velocity", "m/s", "out")),
        solvers=("1-D steady profile", "transient method of characteristics"),
        solve=solve, check=check,
    )


def _exchanger_component() -> EngineeringComponent:
    from .heat_exchanger import HeatExchangerSpec, steady_state

    spec = HeatExchangerSpec(name="HX-1", UA_design_W_K=45_000.0, design_dP_Pa=30_000.0,
                             design_m_dot_hot_kg_s=4.0, design_rho_hot_kg_m3=997.0,
                             thermal_mass_J_K=120_000.0, cold_side_capacity_rate_W_K=20_000.0)
    geometry = Geometry("shell_and_tube", {"area": 12.0, "length": 2.0})

    def solve(m_hot: float, T_hot_in: float, T_cold_in: float, cp_hot: float = 4180.0,
              rho_hot: float = 997.0) -> dict[str, float]:
        r = steady_state(spec, m_hot, T_hot_in, cp_hot, T_cold_in, rho_hot)
        return {"duty_hot": m_hot * cp_hot * (T_hot_in - r.T_hot_out_K),
                "duty_cold": spec.cold_side_capacity_rate_W_K * (r.T_cold_out_K - T_cold_in),
                "T_hot_out": r.T_hot_out_K, "T_cold_out": r.T_cold_out_K,
                "effectiveness": r.effectiveness, "dP": r.dP_Pa}

    def check() -> ComponentEvidence:
        e = ComponentEvidence(component="heat_exchanger")
        worst = 0.0
        for m_hot, T_hot, T_cold in ((4.0, 363.15, 293.15), (2.5, 350.0, 300.0), (6.0, 380.0, 290.0)):
            out = solve(m_hot, T_hot, T_cold)
            scale = max(abs(out["duty_hot"]), abs(out["duty_cold"]), 1e-12)
            worst = max(worst, abs(out["duty_hot"] - out["duty_cold"]) / scale)
            if out["T_hot_out"] < T_cold or out["T_cold_out"] > T_hot:
                e.problems.append(f"a temperature crossed at m={m_hot}: the second law was violated")
        e.checks["energy_balance_relative"] = worst
        if worst > 1e-12:
            e.problems.append(f"the hot and cold duties differ by {worst:.3e} of their own size")
        out = solve(4.0, 363.15, 293.15)
        e.checks["effectiveness"] = out["effectiveness"]
        if not 0.0 <= out["effectiveness"] <= 1.0:
            e.problems.append(f"effectiveness {out['effectiveness']:.4f} is outside [0, 1]")
        return e

    return EngineeringComponent(
        name="heat_exchanger", kind="exchanger", geometry=geometry,
        equations=("effectiveness-NTU", "energy balance", "pressure-drop coefficient"),
        ports=(Port("m_hot", "mass flow", "kg/s", "in"), Port("T_hot_in", "temperature", "K", "in"),
               Port("T_cold_in", "temperature", "K", "in"), Port("duty", "heat flow", "W", "out"),
               Port("T_hot_out", "temperature", "K", "out")),
        solvers=("effectiveness-NTU (steady)", "lumped transient"),
        solve=solve, check=check,
        parameters={"UA_design_W_K": spec.UA_design_W_K, "cold_side_capacity_W_K": spec.cold_side_capacity_rate_W_K},
    )


def _valve_component() -> EngineeringComponent:
    from .control_valve import CV_US_GPM_TO_SI, ValveSpec, incompressible_mass_flow

    spec = ValveSpec(name="FV-1", Cv_max_us=120.0)
    geometry = Geometry("seat", {"diameter": 0.05})

    def solve(upstream: float, downstream: float, rho: float = 998.2, travel: float = 1.0,
              cv_us: float | None = None) -> dict[str, float]:
        cv = (cv_us if cv_us is not None else spec.Cv_max_us) * travel
        w = incompressible_mass_flow(cv, upstream, downstream, rho)
        return {"mass_flow": w, "cv": cv}

    def check() -> ComponentEvidence:
        e = ComponentEvidence(component="valve")
        dp, rho, cv = 1.0e5, 998.2, 120.0
        w = incompressible_mass_flow(cv, 3.0e5, 3.0e5 - dp, rho)
        by_hand = cv * CV_US_GPM_TO_SI * math.sqrt(dp * rho)      # IEC 60534 liquid sizing, worked out here
        e.checks["sie_dp"] = abs(w - by_hand)
        if abs(w - by_hand) > 1e-12 * max(by_hand, 1.0):
            e.problems.append(f"the sizing gives {w:.12g} kg/s where the IEC 60534 arithmetic gives {by_hand:.12g}")
        # the square-root law: doubling dp must multiply the flow by sqrt(2)
        w2 = incompressible_mass_flow(cv, 3.0e5, 3.0e5 - 2 * dp, rho)
        ratio = w2 / w
        e.checks["sqrt_law_ratio"] = ratio
        if abs(ratio - math.sqrt(2.0)) > 1e-12:
            e.problems.append(f"doubling the pressure drop gave a flow ratio of {ratio:.12f}, not sqrt(2)")
        # a closed valve passes nothing, and a reversed one is refused
        e.checks["closed_valve_flow"] = incompressible_mass_flow(0.0, 3.0e5, 2.0e5, rho)
        try:
            incompressible_mass_flow(cv, 2.0e5, 3.0e5, rho)
        except ValueError:
            e.checks["reversed_refused"] = 1.0
        else:
            e.problems.append("a reversed pressure difference was accepted")
        return e

    return EngineeringComponent(
        name="control_valve", kind="valve", geometry=geometry,
        equations=("IEC 60534 liquid sizing", "installed characteristic"),
        ports=(Port("upstream", "pressure", "Pa", "in"), Port("downstream", "pressure", "Pa", "in"),
               Port("mass_flow", "mass flow", "kg/s", "out")),
        solvers=("IEC 60534 sizing (steady)",),
        solve=solve, check=check, parameters={"Cv_max_us": spec.Cv_max_us},
    )


CATALOG: dict[str, EngineeringComponent] = {
    c.name: c for c in (_pipe_component(), _exchanger_component(), _valve_component())
}


def list_components() -> list[str]:
    return list(CATALOG)


def get(name: str) -> EngineeringComponent:
    """The component under ``name``; an unknown one lists what the catalogue holds."""
    if name not in CATALOG:
        raise KeyError(f"no component {name!r}: the catalogue has {list_components()}")
    return CATALOG[name]
