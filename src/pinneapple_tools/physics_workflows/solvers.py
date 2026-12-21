"""Reference pipe and finite-element project checks. SI units."""
import json
import math
import subprocess
from pathlib import Path


def pipe_drop(length, diameter, velocity, density=998.2, viscosity=1.002e-3):
    """Compare accepted AgentCFD reference pressure loss with Poiseuille."""
    if not all(math.isfinite(v) and v > 0 for v in (length, diameter, velocity, density, viscosity)):
        raise ValueError("All pipe inputs must be positive and finite")
    re = density * velocity * diameter / viscosity
    if re >= 2300:
        raise ValueError("Outside the laminar reference domain")
    from agentcfd import Model, boundaries, fluids, geometry, outputs, procedures, studies

    model = Model(
        name="pinneapple-pipe", study=studies.internal_flow(),
        domain=geometry.circular_pipe(length=length, diameter=diameter),
        fluid=fluids.newtonian("fluid", density=density, dynamic_viscosity=viscosity),
    ).boundaries(inlet=boundaries.mean_velocity_inlet(velocity), outlet=boundaries.pressure_outlet(),
                 wall=boundaries.no_slip_wall())
    result = model.step(procedure=procedures.steady(), output=outputs.standard()).run(provider="reference")
    result.require_accepted()
    quantity = result.quantities["flow.pressure_drop"]
    if quantity.unit != "Pa":
        raise ValueError(f"Unexpected pressure unit: {quantity.unit}")
    dp = float(quantity.value)
    expected = 32 * viscosity * length * velocity / diameter**2
    if not math.isclose(dp, expected, rel_tol=1e-8):
        raise ValueError("Pressure loss inconsistent with Poiseuille")
    return {"reynolds": re, "pressure_drop_pa": dp, "reference_pa": expected}


def check_fem(project, *, initialize=False, runtime=False, executable="agentfem"):
    """Optionally scaffold a new static-solid project. Never execute case.py."""
    path = Path(project).resolve()
    if initialize:
        if path.exists():
            raise FileExistsError(path)
        subprocess.run([executable, "init", str(path), "--template", "static-solid", "--json"],
                       capture_output=True, text=True, check=True, timeout=60)
    command = [executable, "check", "--project", str(path), "--json"]
    if runtime:
        command.append("--runtime")
    result = subprocess.run(command, capture_output=True, text=True, timeout=90, check=True)
    return json.loads(result.stdout)
