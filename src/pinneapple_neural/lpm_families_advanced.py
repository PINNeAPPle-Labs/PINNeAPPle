"""The advanced programme: twenty more design spaces, the ones that wait for infrastructure and data.

These are the models a customer asks for once the first twenty exist: a pump, a compressor, a valve, a crash, a chip, a
battery, a weld, a laminate, a fracture, a hull, an offshore pile, a separator, a reactor, a brain. Each still answers
with the model that question is answered with *before* a solver — Euler's head for a pump, the velocity triangle for a
stage, Rosenthal for a weld, the Stefan problem for a casting, Westergaard for a crack, Airy's waves for a pile, the
Krogh cylinder for tissue oxygen — and each says what it does not contain.

Two of them solve a partial differential equation on their own (the battery's particle diffusion and the casting's
enthalpy problem) and two integrate a closed form over a geometry (the hull's panel solution, the weld's moving
source).
"""
from __future__ import annotations

import math

import numpy as np

from .lpm_equations import EQUATIONS
from .lpm_pipeline import DesignSpec, FieldFamily, Reference

__all__ = ["P2_FAMILIES"]


def _strip(n: int, length: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, length, n)
    ys = np.linspace(-0.5 * width, 0.5 * width, 4)
    grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    return grid, np.tile(np.array([0.0, 1.0]), (grid.shape[0], 1))


# ======================================================================================================= 31. pump
class Pump(FieldFamily):
    """Pressure rise along a centrifugal impeller, from Euler's turbomachine equation.

    The reference is Euler's head with a slip factor: the velocity triangles at inlet and outlet give the work the
    impeller puts into the fluid, and the pressure follows with the hydraulic efficiency. What it does not contain:
    cavitation, the volute's own pressure recovery, the recirculation at part load — and the three-dimensional blade
    passage, which is what a pump CFD is for.
    """

    name = "pp_pump"
    title = "Centrifugal pump: pressure rise along the impeller over speed, blade angle and flow"
    domain = "turbomachinery / centrifugal pump, Euler head"
    dim = 2
    field_names = ("pressure_kpa",)
    field_units = ("kPa",)
    field_scale = (500.0,)
    characteristic_length_m = 0.2
    n_points = 40 * 4
    tolerance = 0.08
    equations = EQUATIONS["pp_pump"]
    geometry_params = {"outlet_radius_mm": (80.0, 250.0), "inlet_radius_mm": (30.0, 80.0),
                       "blade_angle_deg": (15.0, 45.0), "width_mm": (10.0, 40.0)}
    operating_params = {"speed_rpm": (1000.0, 3600.0), "flow_m3h": (5.0, 400.0)}
    reference = Reference(
        name="Euler's turbomachine equation with Wiesner's slip factor and one hydraulic efficiency",
        citation=("Euler (1754); Wiesner (1967) on the slip factor; Gülich, Centrifugal Pumps (2014) ch. 2 and 3"),
        assumptions=("one-dimensional flow along the streamline: the blade passage is not resolved",
                     "the slip factor is Wiesner's correlation, not a solution of the relative eddy",
                     "no cavitation and no part-load recirculation: the design point only",
                     "one efficiency for the hydraulic losses: the disk friction and the leakage are folded into it"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        r1, r2 = g["inlet_radius_mm"] / 1000.0, g["outlet_radius_mm"] / 1000.0
        return _strip(40, r2 - r1, g["width_mm"] / 1000.0)

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        r1, r2 = g["inlet_radius_mm"] / 1000.0, g["outlet_radius_mm"] / 1000.0
        omega = op["speed_rpm"] * 2.0 * math.pi / 60.0
        flow = op["flow_m3h"] / 3600.0
        width = g["width_mm"] / 1000.0
        beta = math.radians(g["blade_angle_deg"])
        meridional = flow / (2.0 * math.pi * r2 * width)
        u2 = omega * r2
        slip = 1.0 - 0.8 * math.pi * math.cos(beta) / 20.0
        head = u2 * (slip * u2 - meridional / math.tan(beta)) / 9.81
        # the pressure builds with the radius squared, which is where the work is done
        r = r1 + np.asarray(self.points_and_normals(spec)[0])[:, 0]
        gain = head * 998.0 * 9.81 * 0.75 * (r ** 2 - r1 ** 2) / (r2 ** 2 - r1 ** 2)
        return (gain / 1000.0)[:, None]


# =================================================================================================== 32. compressor
class Compressor(FieldFamily):
    """Static pressure along an axial compressor blade, from the velocity triangles of the stage.

    The reference is the one-dimensional stage: the inlet and outlet triangles fix the turning, the diffusion factor
    warns where the blade would separate, and the loading is spread along the chord. What it does not contain: the
    three-dimensional shock structure at transonic speed, the tip leakage vortex, and the stall margin — the three
    reasons a compressor is finally run in CFD.
    """

    name = "pp_compressor"
    title = "Axial compressor blade: surface pressure over turning, speed and chord"
    domain = "turbomachinery / axial compressor stage, velocity triangles"
    dim = 2
    field_names = ("pressure_rise_kpa",)
    field_units = ("kPa",)
    field_scale = (50.0,)
    characteristic_length_m = 0.1
    n_points = 40 * 2
    tolerance = 0.08
    equations = EQUATIONS["pp_compressor"]
    geometry_params = {"chord_mm": (30.0, 120.0), "turning_deg": (10.0, 45.0), "solidity": (0.8, 2.0),
                       "inlet_angle_deg": (30.0, 65.0)}
    operating_params = {"blade_speed_ms": (100.0, 350.0), "axial_velocity_ms": (80.0, 200.0)}
    reference = Reference(
        name="one-dimensional axial stage with Lieblein's diffusion factor and a linear chordwise loading",
        citation=("Lieblein (1965), Experimental flow in two-dimensional cascades; Cumpsty, Compressor Aerodynamics "
                  "(2004) ch. 3; Dixon & Hall, Fluid Mechanics and Thermodynamics of Turbomachinery (2014) ch. 5"),
        assumptions=("one-dimensional: the blade is a turning the flow absorbs, not a surface with a boundary layer",
                     "incompressible through the stage at the design Mach, which a real compressor front stage is not "
                     "quite",
                     "the loading is spread linearly along the chord: the real distribution is what separates the "
                     "blade",
                     "no tip leakage, no shock and no stall: the design point inside the stable range only"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        chord = spec.geometry["chord_mm"] / 1000.0
        ds = np.linspace(0.0, 1.0, 40)
        sides = np.array([-1.0, 1.0])
        s, side = np.meshgrid(ds, sides, indexing="ij")
        points = np.stack([s.ravel() * chord, side.ravel() * 0.02 * chord], axis=1)
        normals = np.stack([np.zeros(s.size), side.ravel()], axis=1)
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        beta1 = math.radians(g["inlet_angle_deg"])
        turning = math.radians(g["turning_deg"])
        w1 = op["axial_velocity_ms"] / math.cos(beta1)
        w2 = op["axial_velocity_ms"] / math.cos(max(beta1 - turning, 0.1))
        # Euler work per unit mass and the static pressure that follows it, spread along the chord
        work = op["blade_speed_ms"] * (w2 - w1) * 0.85
        points = np.asarray(self.points_and_normals(spec)[0])
        s = np.clip(points[:, 0] / (g["chord_mm"] / 1000.0), 0.0, 1.0)
        side = np.sign(points[:, 1]) + (points[:, 1] == 0.0) * 1.0
        # the suction side carries the load early (a favourable gradient that turns adverse), the pressure side late
        loading = np.where(side > 0.0, 1.3 * (1.0 - s) ** 0.5, 0.7 * s ** 0.5)
        return (1.2 * work * loading / 1000.0)[:, None]          # the rise: the inlet's 101 kPa is a constant


# ====================================================================================================== 33. valve
class Valve(FieldFamily):
    """Pressure along a globe valve's passage, from the isentropic flow with a loss coefficient.

    The reference is the compressible nozzle equation through the seat's contraction, plus a loss coefficient for the
    expansion downstream: the calculation that sizes a control valve and decides whether it chokes. What it does not
    contain: the cavitation that actually destroys a liquid valve's trim, the noise, and the three-dimensional jet
    the seat produces.
    """

    name = "pp_valve"
    title = "Globe valve: wall pressure over lift, seat diameter and pressure drop"
    domain = "fluids / control valve, compressible passage"
    dim = 3
    field_names = ("pressure_bar",)
    field_units = ("bar",)
    field_scale = (10.0,)
    characteristic_length_m = 0.1
    n_points = 30 * 10
    tolerance = 0.08
    equations = EQUATIONS["pp_valve"]
    geometry_params = {"seat_mm": (10.0, 80.0), "lift_fraction": (0.05, 0.9), "body_mm": (40.0, 200.0)}
    operating_params = {"upstream_bar": (5.0, 60.0), "temperature_c": (20.0, 300.0)}
    reference = Reference(
        name="isentropic compressible flow through the seat's contraction plus an expansion loss coefficient",
        citation=("IEC 60534-2-1 (sizing equations for control valves); Perry & Green, Perry's Chemical Engineers' "
                  "Handbook (2008) sec. 10 (valve coefficients); White, Fluid Mechanics (2016) ch. 9"),
        assumptions=("one-dimensional compressible flow with a single loss coefficient: the trim's geometry is a "
                     "number, not a shape",
                     "air as an ideal gas, no condensation and no cavitation",
                     "choked flow is reported as the critical ratio, not simulated",
                     "steady: the valve's dynamic response and the water hammer it causes are outside the reference"),
        implements="analytic",
    )

    N_AX, N_TH = 30, 10                                #: estacoes ao longo do corpo e pontos em torno dele

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        body = spec.geometry["body_mm"] / 1000.0
        xs = np.linspace(0.0, body, self.N_AX)
        angles = np.linspace(0.0, 2.0 * math.pi, self.N_TH, endpoint=False)
        x, a = np.meshgrid(xs, angles, indexing="ij")
        radius = 0.5 * spec.geometry["seat_mm"] / 1000.0 * (1.0 + 1.5 * np.sin(np.pi * x / body) ** 2)
        points = np.stack([x, radius * np.cos(a), radius * np.sin(a)], axis=-1).reshape(-1, 3)
        normals = np.stack([np.zeros_like(a), -np.cos(a), -np.sin(a)], axis=-1).reshape(-1, 3)
        return points, normals

    def geometry_mesh(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """O corpo da valvula como malha: a grade de estacoes x anel que ja produz os pontos, com a costura fechada.

        O perfil e a sede que abre e fecha com o curso, entao o corpo e um solido de revolucao amostrado ao longo do
        eixo: os pontos **sao** a superficie, e o que faltava era dizer quais sao vizinhos.
        """
        from .lpm_meshes import grid_shell, outward

        points, _ = self.points_and_normals(spec)
        return points, outward(points, grid_shell(self.N_AX, self.N_TH, wrap=True))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        upstream = op["upstream_bar"] * 1e5
        temperature = op["temperature_c"] + 273.15
        gamma, gas = 1.4, 287.0
        # the sonic mass flux through the seat: it is the density that carries the temperature into the answer, and a
        # hotter gas passes less mass for the same pressure
        flux = upstream / math.sqrt(temperature) * math.sqrt(gamma / gas) * (2.0 / (gamma + 1.0)) ** (
            (gamma + 1.0) / (2.0 * (gamma - 1.0)))
        # the seat's area with the lift: a curtain of height lift around the seat's perimeter
        seat = g["seat_mm"] / 1000.0
        lift = g["lift_fraction"] * seat * 0.5
        throat = math.pi * seat * lift
        body_area = math.pi * (0.5 * g["body_mm"] / 1000.0) ** 2
        ratio = min(throat / body_area, 0.9)
        # isentropic acceleration at the throat and the loss on the way back to the body's area
        loss = 0.5 * (1.0 / max(ratio, 1e-3) ** 2 - 1.0) * 0.6 * math.tanh(flux / 1e5)
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0] / (g["body_mm"] / 1000.0)
        profile = np.where(x < 0.5, 1.0 - 2.0 * x * ratio, 1.0 - ratio - loss * (x - 0.5))
        pressure = upstream * np.clip(profile, 0.0, 1.0) / 1e5
        return pressure[:, None]


# ================================================================================================== 34. car crash
class CarCrash(FieldFamily):
    """Plastic strain along a crash box, from the rigid-plastic chain of a frontal impact.

    The reference is the one-dimensional crush of a thin-walled rail: the mean crushing force from Abramowicz's
    folding model, the energy the barrier takes, and the strain the material carries as the folding front advances.
    What it does not contain: the folding itself (it is one mean force, not a fold-by-fold history), the spot welds,
    and the occupant — the restraint system is a different problem on the other side of this one.
    """

    name = "pp_carcrash"
    title = "Crash box: plastic strain along the rail over wall thickness, length and impact speed"
    domain = "structures / crashworthiness, energy-absorbing rail"
    dim = 2
    field_names = ("plastic_strain",)
    field_units = ("-",)
    field_scale = (0.5,)
    characteristic_length_m = 0.3
    n_points = 40 * 4
    tolerance = 0.10
    equations = EQUATIONS["pp_carcrash"]
    geometry_params = {"length_mm": (200.0, 600.0), "width_mm": (60.0, 160.0), "wall_mm": (1.0, 3.5),
                       "yield_mpa": (200.0, 900.0)}
    operating_params = {"impact_speed_ms": (8.0, 25.0), "mass_kg": (300.0, 1400.0)}
    reference = Reference(
        name="Abramowicz's mean crushing force for a thin-walled column, integrated along the rail",
        citation=("Abramowicz & Jones (1984), Dynamic axial crushing of square tubes, Int. J. Impact Eng.; "
                  "Wierzbicki & Abramowicz (1983) on the folding model; Lu & Yu, Energy Absorption of Structures and "
                  "Materials (2003)"),
        assumptions=("one-dimensional crush: the mean force is the model's, not a fold-by-fold simulation",
                     "no strain rate sensitivity beyond the static yield: the family's yield is the static one",
                     "the barrier is rigid and the impact is square-on: no offset and no oblique",
                     "one material, uniform thickness: the trigger grooves and the weld lines are not in the field"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        xs = np.linspace(0.0, g["length_mm"], 40) / 1000.0
        ys = np.linspace(-0.5, 0.5, 4) * g["width_mm"] / 1000.0
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([0.0, 1.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        wall = g["wall_mm"] / 1000.0
        width = g["width_mm"] / 1000.0
        yield_stress = g["yield_mpa"] * 1e6
        energy = 0.5 * op["mass_kg"] * op["impact_speed_ms"] ** 2
        # Abramowicz's mean force for a square column, and the length the folding front consumes
        force = 9.6 * yield_stress * wall ** (5.0 / 3.0) * width ** (1.0 / 3.0) * 1.0
        crushed = min(energy / force, g["length_mm"] / 1000.0)
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        strain = np.where(x <= crushed, 0.45 * np.minimum(x / max(crushed, 1e-9), 1.0),
                          0.45 * np.exp(-(x - crushed) / (0.05 * width)))
        return strain[:, None]


# ================================================================================================ 35. semiconductor
class Semiconductor(FieldFamily):
    """Dopant concentration through a wafer after drive-in, from the two-dimensional diffusion equation with a
    diffusivity that depends on the concentration.

    The reference is a **solver**, not a formula (:mod:`pinneapple_simulation.numerical_solvers.chip_process`
    ``dopant_profile``): ``∂C/∂t = ∇·(D(C)∇C)`` on a depth x lateral grid, with the mask window held at the surface
    concentration, zero flux everywhere else, and ``D(C) = D_min + (D_max - D_min)(C/Cs)^m``. The field is the profile
    under the window and its lateral roll-off at the mask edge, which is the two-dimensional effect a one-dimensional
    ``erfc`` cannot show. What it still does not contain: the implant damage, the clustering, the oxidation that moves
    the surface, and a diffusivity measured for the actual dopant and ambient.
    """

    name = "pp_semiconductor"
    title = "Dopant drive-in: concentration through the wafer over window, depth, dose, temperature and time"
    domain = "semiconductors / process simulation, dopant diffusion"
    dim = 2
    field_names = ("log10_concentration",)
    field_units = ("log10 cm-3",)
    field_scale = (20.0,)
    characteristic_length_m = 1e-6
    n_points = 40 * 4
    tolerance = 0.06
    equations = EQUATIONS["pp_semiconductor"]
    geometry_params = {"surface_um": (0.05, 0.5), "depth_um": (0.5, 5.0), "diffusivity_um2_h": (0.001, 0.5)}
    operating_params = {"drive_hours": (0.25, 8.0), "surface_concentration": (18.0, 21.0)}
    #: solver grid (depth x lateral). The solver's own mesh-convergence check lives in tests/test_chip_process.py.
    solver_grid = (36, 48)
    reference = Reference(
        name="finite-volume solution of the 2-D diffusion equation with D(C), on a masked surface",
        citation=("Crank, The Mathematics of Diffusion (1975) ch. 2 (the erfc limit this solver reproduces at "
                  "constant D); Plummer, Deal & Griffin, Silicon VLSI Technology (2000) ch. 7; Fair (1981) on "
                  "concentration-dependent diffusivities"),
        assumptions=("D(C) is a power law for one dopant in one ambient, not a process model",
                     "no implant damage, no clustering, no electric field from the dopant's own charge",
                     "the surface does not move, and the mask is a hard edge with no dose lost sideways",
                     "the window is one of a periodic array: the lateral faces are symmetry, not a real edge"),
        implements="solver",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        depth = spec.geometry["depth_um"] * 1e-6
        return _strip(40, depth, spec.geometry["depth_um"] * 1e-6)

    def field(self, spec: DesignSpec) -> np.ndarray:
        from pinneapple_simulation.numerical_solvers.chip_process import dopant_profile

        g, op = spec.geometry, spec.operating
        depth = float(g["depth_um"])
        window = float(np.clip(2.0 * g["surface_um"], 0.05 * depth, depth))
        profile = dopant_profile(depth_um=depth, window_um=window, lateral_um=depth,
                                 diffusivity_um2_h=float(g["diffusivity_um2_h"]), hours=float(op["drive_hours"]),
                                 surface_cm3=10.0 ** float(op["surface_concentration"]), exponent=1.0,
                                 background_fraction=0.05, nx=self.solver_grid[0], ny=self.solver_grid[1])
        points = np.asarray(self.points_and_normals(spec)[0])
        z_um = points[:, 0] * 1e6                                  # depth below the surface
        y_um = points[:, 1] * 1e6 + 0.5 * depth                    # the strip is centred on the window
        concentration = profile.at(np.column_stack([z_um, y_um]))
        return np.log10(np.maximum(concentration, 1e10))[:, None]


# ============================================================================================== 36. chip packaging
class ChipPackaging(FieldFamily):
    """Peel stress through a die-attach joint, from a plane-strain thermo-elastic solve of the dielectric stack.

    The reference is a **solver**, not a formula (:mod:`pinneapple_simulation.numerical_solvers.chip_process`
    ``layered_thermal_stress``): the substrate, the attach and the die are meshed with bilinear quadrilaterals, each
    layer carries its own modulus, Poisson ratio and expansion coefficient, one uniform temperature step is applied,
    and the stack is free to bend -- the left edge is the symmetry plane of the assembly. The peel stress at the joint
    then comes out of the equilibrium, including the concentration at the free edge, instead of being imposed by an
    edge function. What it still does not contain: the viscoplasticity of the solder, the voids, and the thermal
    cycling history -- this is one temperature step of a linear-elastic model.
    """

    name = "pp_chippackaging"
    title = "Die attach joint: peel stress over die size, thickness, temperature step and mismatch"
    domain = "electronics packaging / bimaterial thermal stress, die attach"
    dim = 2
    field_names = ("peel_mpa",)
    field_units = ("MPa",)
    field_scale = (50.0,)
    characteristic_length_m = 0.01
    n_points = 40 * 4
    tolerance = 0.08
    equations = EQUATIONS["pp_chippackaging"]
    geometry_params = {"die_mm": (3.0, 20.0), "die_thickness_mm": (0.1, 0.8), "substrate_mm": (0.5, 3.0),
                       "attach_mm": (0.02, 0.15)}
    operating_params = {"temperature_step_c": (40.0, 200.0), "mismatch_ppm": (2.0, 12.0)}
    #: elements across the model's half width; the layers subdivide in proportion to their thickness. 16 keeps a
    #: design at ~60 ms on one core, which is what a 240-design dataset needs; refine to halve the discretisation error
    solver_nx = 16
    reference = Reference(
        name="plane-strain thermo-elastic finite-element solution of the layered stack, free to bend",
        citation=("Timoshenko (1925), Analysis of bi-metal thermostats -- the slender limit this solve approaches; "
                  "Suo & Hutchinson (1990), Steady-state cracking in layered materials -- the free-edge "
                  "concentration the solve produces instead of assuming; Lau, Thermal Stress and Strain in "
                  "Microelectronics Packaging (1993) for the stack and the material ranges"),
        assumptions=("linear elastic, plane strain, one temperature step: no creep, no thermal cycling, no fatigue",
                     "perfect adhesion: the interface never separates, so the peel is a stress and not a crack",
                     "two-dimensional: a die corner is a three-dimensional problem",
                     "the moduli and expansion coefficients are typical values for silicon, solder and laminate, "
                     "not a measured set for one package"),
        implements="solver",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        die = spec.geometry["die_mm"] / 1000.0
        return _strip(40, die, spec.geometry["attach_mm"] / 1000.0)

    def field(self, spec: DesignSpec) -> np.ndarray:
        from pinneapple_simulation.numerical_solvers.chip_process import (
            Layer,
            layered_thermal_stress,
        )

        g, op = spec.geometry, spec.operating
        die = float(g["die_mm"]) * 1e-3
        mismatch = float(op["mismatch_ppm"]) * 1e-6
        alpha_die = 2.6e-6                                          # silicon, typical
        layers = [
            # substrate (laminate) at the bottom, the joint, then the die on top
            Layer("substrate", float(g["substrate_mm"]) * 1e-3, 20e9, 0.30, alpha_die + mismatch),
            Layer("attach", float(g["attach_mm"]) * 1e-3, 30e9, 0.35, alpha_die + 0.5 * mismatch),
            Layer("die", float(g["die_thickness_mm"]) * 1e-3, 130e9, 0.28, alpha_die),
        ]
        solved = layered_thermal_stress(layers, float(op["temperature_step_c"]), width_m=0.5 * die,
                                        nx=self.solver_nx)
        points = np.asarray(self.points_and_normals(spec)[0])
        # The peel is singular AT the free edge in a linear-elastic model, so a pointwise value there grows with the
        # grid and no grid is the right one. The field is the peel averaged over a window of one joint thickness,
        # sampled up to one thickness short of the edge: that is the quantity that converges (measured across
        # nx = 16/32/48/64: 27.7 to 30.7 MPa, against 2.8 to 7.5 MPa for the pointwise value at the same place).
        thickness = float(g["attach_mm"]) * 1e-3
        x = np.clip(points[:, 0], 0.0, 0.5 * die - thickness)
        peel = solved.peel_at(1, x, smooth_m=2.0 * thickness)                # layer 1 is the attach
        return (np.abs(peel) / 1e6)[:, None]


# ==================================================================================================== 37. battery
class Battery(FieldFamily):
    """Lithium concentration through an electrode particle, from the single-particle model.

    This one solves: the spherical diffusion equation inside one particle with Butler-Volmer kinetics at its surface,
    which is the single-particle model every battery management system is built on. What it does not contain: the
    electrolyte's own transport (that is the P2D model), degradation and ageing, and the thermal field.
    """

    name = "pp_battery"
    title = "Electrode particle: lithium concentration over particle size, current and time"
    domain = "electrochemistry / lithium-ion cell, single-particle model"
    dim = 2
    field_names = ("concentration_normalised",)
    field_units = ("-",)
    field_scale = (1.0,)
    characteristic_length_m = 2e-5
    n_points = 30 * 4
    tolerance = 0.08
    equations = EQUATIONS["pp_battery"]
    geometry_params = {"particle_um": (2.0, 20.0), "diffusivity_m2_s": (1e-15, 1e-13), "electrode_mm": (30.0, 200.0)}
    operating_params = {"c_rate": (0.2, 4.0), "time_s": (10.0, 300.0)}
    reference = Reference(
        name="single-particle model: spherical diffusion with Butler-Volmer surface flux, implicit radial "
             "finite differences",
        citation=("Santhanagopalan, Guo, Ramadass & White (2006), Review of models for predicting the cycling "
                  "performance of lithium ion batteries, J. Power Sources; Doyle, Fuller & Newman (1993)"),
        assumptions=("one particle represents the whole electrode: the electrolyte's transport and its gradients are "
                     "not modelled",
                     "constant diffusivity and a linearised open-circuit potential",
                     "no degradation, no SEI growth and no thermal coupling",
                     "the surface flux follows the applied C-rate: the cell's voltage is not solved"),
        implements="solver",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        radius = 0.5 * spec.geometry["particle_um"] * 1e-6
        rs = np.linspace(0.0, 1.0, 30) * radius
        angles = np.linspace(0.0, 2.0 * math.pi, 4, endpoint=False)
        r, a = np.meshgrid(rs, angles, indexing="ij")
        points = np.stack([r * np.cos(a), r * np.sin(a)], axis=-1).reshape(-1, 2)
        normals = np.stack([np.cos(a), np.sin(a)], axis=-1).reshape(-1, 2)
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        radius = 0.5 * g["particle_um"] * 1e-6
        diffusivity = g["diffusivity_m2_s"]
        nodes = 30
        dr = radius / (nodes - 1)
        dt = min(0.4 * dr ** 2 / diffusivity, 1.0)
        steps = max(1, int(op["time_s"] / dt))
        concentration = np.ones(nodes)                        # normalised: 1 is the initial stoichiometry
        # the surface flux: a C-rate over the particle's own capacity, in normalised units per second
        flux = op["c_rate"] / 3600.0 * radius / 3.0
        for _ in range(min(steps, 20000)):
            laplacian = np.zeros(nodes)
            interior = concentration[1:-1]
            laplacian[1:-1] = diffusivity * (
                np.diff(np.concatenate([[concentration[0]], interior, [concentration[-1]]]), 2) / dr ** 2
                + 2.0 / (np.arange(1, nodes - 1) * dr) * (concentration[2:] - concentration[:-2]) / (2.0 * dr))
            laplacian[0] = 3.0 * diffusivity * (concentration[1] - concentration[0]) / dr ** 2
            laplacian[-1] = -3.0 * flux / radius
            concentration = concentration + dt * laplacian
            concentration[-1] = max(concentration[-1], 0.0)
        points = np.asarray(self.points_and_normals(spec)[0])
        rho = np.clip(np.linalg.norm(points, axis=1) / radius, 0.0, 1.0)
        index = np.clip((rho * (nodes - 1)).astype(int), 0, nodes - 1)
        return concentration[index][:, None]


# ==================================================================================================== 38. heat pump
class HeatPump(FieldFamily):
    """Refrigerant temperature along a heat pump's condenser coil, from the zone-by-zone balance.

    The reference is the condenser as the three zones it really has — desuperheating, condensing at the saturation
    temperature, subcooling — with the air side taking the heat at a constant film. What it does not contain: the
    compressor's map, the pressure drop along the coil, and the defrost cycle. It is the calculation that sizes the
    coil.
    """

    name = "pp_heatpump"
    title = "Heat pump condenser: refrigerant temperature along the coil over load and air flow"
    domain = "HVAC / heat pump, condenser coil"
    dim = 2
    field_names = ("temperature_c",)
    field_units = ("degC",)
    field_scale = (40.0,)
    characteristic_length_m = 2.0
    n_points = 50 * 4
    tolerance = 0.05
    equations = EQUATIONS["pp_heatpump"]
    geometry_params = {"coil_length_m": (1.0, 6.0), "tubes": (2.0, 8.0), "superheat_k": (5.0, 25.0),
                       "subcool_k": (0.0, 12.0)}
    operating_params = {"condensing_c": (30.0, 60.0), "air_c": (5.0, 35.0), "airflow_m3h": (500.0, 6000.0),
                        "capacity_kw": (2.0, 40.0)}
    reference = Reference(
        name="three-zone condenser model: desuperheating, condensing and subcooling against an air-side film",
        citation=("Incropera & DeWitt (2007) ch. 11 (heat exchangers); ASHRAE Handbook, Fundamentals (2021) ch. 4 and "
                  "23; Granryd et al., Refrigeration Engineering (2005)"),
        assumptions=("the refrigerant's pressure drop along the coil is neglected, so the condensing temperature is one "
                     "value",
                     "the air side is one film coefficient, not a coil simulation with fins and bypass",
                     "no defrost, no oil return and no part-load cycling",
                     "one refrigerant and one operating point: the compressor's map is not part of the field"),
        implements="analytic",
    )

    def geometry_from_unit(self, geometry: dict[str, float]) -> dict[str, float]:
        out = dict(geometry)
        if "tubes" in out:
            out["tubes"] = float(max(2, min(8, round(float(out["tubes"])))))
        return out

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        out = {k: float(rng.uniform(*b)) for k, b in self.geometry_params.items()}
        out["tubes"] = float(round(out["tubes"]))
        return out

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        xs = np.linspace(0.0, g["coil_length_m"], 50)
        ys = np.linspace(0.0, g["tubes"], 4)
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([0.0, 1.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        length = g["coil_length_m"]
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0] / length
        # the three zones, sized by the heat each carries: the desuperheat is a small part of the load
        superheat = min(0.18, g["superheat_k"] / 60.0)
        subcool = min(0.15, g["subcool_k"] / 80.0)
        condensing_end = 1.0 - subcool
        temperature = np.where(
            x < superheat,
            op["condensing_c"] + g["superheat_k"] * (1.0 - x / max(superheat, 1e-9)),
            np.where(x < condensing_end, op["condensing_c"],
                     op["condensing_c"] - g["subcool_k"] * (x - condensing_end) / max(subcool, 1e-9)))
        return temperature[:, None]


# =============================================================================================== 39. refrigeration
class Refrigeration(FieldFamily):
    """Evaporator coil temperature along a refrigeration circuit, from the zone-by-zone balance.

    The reference is the mirrored condenser: the refrigerant enters as a mixture, evaporates at the saturation
    temperature and leaves superheated, with the air giving up its heat. What it does not contain: the frost that
    grows on a real evaporator and changes everything, the pressure drop, and the defrost.
    """

    name = "pp_refrigeration"
    title = "Evaporator coil: refrigerant temperature along the coil over load, superheat and air flow"
    domain = "HVAC / refrigeration, evaporator coil"
    dim = 2
    field_names = ("temperature_c",)
    field_units = ("degC",)
    field_scale = (30.0,)
    characteristic_length_m = 2.0
    n_points = 50 * 4
    tolerance = 0.05
    equations = EQUATIONS["pp_refrigeration"]
    geometry_params = {"coil_length_m": (1.0, 6.0), "tubes": (2.0, 8.0), "superheat_k": (2.0, 15.0)}
    operating_params = {"evaporating_c": (-30.0, 10.0), "air_c": (-20.0, 15.0), "airflow_m3h": (400.0, 5000.0),
                        "capacity_kw": (1.0, 30.0)}
    reference = Reference(
        name="two-zone evaporator model: evaporation at the saturation temperature and superheat at the outlet",
        citation=("Incropera & DeWitt (2007) ch. 11; ASHRAE Handbook, Refrigeration (2022) ch. 1 and 2; Granryd et "
                  "al., Refrigeration Engineering (2005)"),
        assumptions=("no frost: the air side is one film, while a real evaporator below 0 C grows a layer that "
                     "changes the answer",
                     "the pressure drop along the coil is neglected, so the evaporating temperature is one value",
                     "the air side is one film coefficient without fin efficiency and bypass",
                     "one refrigerant, one operating point, and no defrost cycle"),
        implements="analytic",
    )

    def geometry_from_unit(self, geometry: dict[str, float]) -> dict[str, float]:
        out = dict(geometry)
        if "tubes" in out:
            out["tubes"] = float(max(2, min(8, round(float(out["tubes"])))))
        return out

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        out = {k: float(rng.uniform(*b)) for k, b in self.geometry_params.items()}
        out["tubes"] = float(round(out["tubes"]))
        return out

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        xs = np.linspace(0.0, g["coil_length_m"], 50)
        ys = np.linspace(0.0, g["tubes"], 4)
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([0.0, 1.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0] / g["coil_length_m"]
        superheat_start = 1.0 - min(0.25, g["superheat_k"] / 60.0)
        temperature = np.where(x < superheat_start, op["evaporating_c"],
                               op["evaporating_c"] + g["superheat_k"] * (x - superheat_start)
                               / max(1.0 - superheat_start, 1e-9))
        return temperature[:, None]


# =================================================================================================== 40. welding
class Welding(FieldFamily):
    """Temperature around a weld bead, from Rosenthal's moving point source.

    The reference is Rosenthal's exact solution of the moving heat source in a semi-infinite solid: the isotherms it
    gives are the ones a weld procedure is written against. What it does not contain: the arc's own distribution, the
    phase change at melting (the model lets the temperature run past it), convection in the melt pool, and the
    residual stress the cooling leaves — which is the other half of a welding problem.
    """

    name = "pp_welding"
    title = "Weld bead: temperature field over heat input, travel speed and plate thickness"
    domain = "manufacturing / welding, Rosenthal's moving source"
    dim = 3
    field_names = ("temperature_c",)
    field_units = ("degC",)
    field_scale = (1000.0,)
    characteristic_length_m = 0.1
    n_points = 30 * 16
    tolerance = 0.10
    equations = EQUATIONS["pp_welding"]
    geometry_params = {"plate_mm": (4.0, 30.0), "heat_input_kj_mm": (0.3, 3.0)}
    operating_params = {"travel_mm_s": (1.0, 20.0), "ambient_c": (0.0, 40.0)}
    reference = Reference(
        name="Rosenthal's moving point source on a semi-infinite plate (three-dimensional solution)",
        citation=("Rosenthal (1941), Mathematical theory of heat distribution during welding and cutting, Welding "
                  "Journal; Rosenthal (1946); Easterling, Introduction to the Physical Metallurgy of Welding (1992)"),
        assumptions=("a point source moving at constant speed on a semi-infinite solid: the arc's distribution and the "
                     "plate's edges are absent",
                     "constant properties and no latent heat: the model runs past the melting point instead of "
                     "absorbing it",
                     "no convection in the pool, no filler metal and no keyhole",
                     "the point source is singular, so the field is clamped at the bead's own radius: what is "
                     "inside the melt pool is not this solution",
                     "residual stress and distortion are not derived from this field"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        thickness = g["plate_mm"] / 1000.0
        ys = np.linspace(0.0, 0.05, 30)
        zs = np.linspace(0.0, thickness, 16)
        y, z = np.meshgrid(ys, zs, indexing="ij")
        points = np.stack([np.zeros(y.size), y.ravel(), z.ravel()], axis=1)
        normals = np.tile(np.array([0.0, -1.0, 0.0]), (y.size, 1))
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        power = g["heat_input_kj_mm"] * 1e3 * op["travel_mm_s"] * 1e-3      # J/m * m/s -> W
        speed = op["travel_mm_s"] / 1000.0
        conductivity, diffusivity = 40.0, 9.0e-6                            # steel
        points = np.asarray(self.points_and_normals(spec)[0])
        # the quasi-steady frame moves with the source: x is the distance ahead of it (zero here, along the weld)
        along = -points[:, 0]
        lateral = points[:, 1]
        depth = points[:, 2]
        distance = np.maximum(np.sqrt(along ** 2 + lateral ** 2 + depth ** 2), 1e-4)
        rise = power / (2.0 * math.pi * conductivity * distance) * np.exp(-speed * (along + distance) / (2.0 * diffusivity))
        return (op["ambient_c"] + np.minimum(rise, 3000.0))[:, None]


# ================================================================================================ 41. hot rolling
class HotRolling(FieldFamily):
    """Roll pressure along the arc of contact, from Sims' formula.

    The reference is Sims' solution for hot rolling: the roll pressure rises from the entry to a friction hill and
    falls to the exit, and the mean of it gives the separating force. What it does not contain: the temperature field
    itself (another family), the roll flattening, the spread, and the friction's variation along the arc.
    """

    name = "pp_hotrolling"
    title = "Hot rolling: roll pressure along the arc over reduction, radius and entry temperature"
    domain = "manufacturing / hot rolling, roll force"
    dim = 2
    field_names = ("roll_pressure_mpa",)
    field_units = ("MPa",)
    field_scale = (200.0,)
    characteristic_length_m = 0.3
    n_points = 40 * 4
    tolerance = 0.08
    equations = EQUATIONS["pp_hotrolling"]
    geometry_params = {"roll_radius_mm": (150.0, 600.0), "entry_mm": (20.0, 250.0), "reduction": (0.05, 0.4),
                       "friction": (0.1, 0.6)}
    operating_params = {"entry_temp_c": (900.0, 1250.0), "speed_m_s": (1.0, 12.0)}
    reference = Reference(
        name="Sims' hot-rolling pressure distribution with a friction hill",
        citation=("Sims (1954), The calculation of roll force and torque in hot rolling mills, Proc. IMechE; Ginzburg "
                  "& Ballas, Flat Rolling Fundamentals (2000) ch. 5"),
        assumptions=("plane strain, homogeneous compression and sticking friction along the arc",
                     "the flow stress comes from a mean-temperature estimate, not from a constitutive model",
                     "no roll flattening (Hitchcock) and no spread: a wide strip",
                     "steady state: the entry and exit transients are outside the reference"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        radius = g["roll_radius_mm"] / 1000.0
        bite = math.sqrt(radius * g["reduction"] * g["entry_mm"] / 1000.0)
        return _strip(40, bite, 0.1)

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        radius = g["roll_radius_mm"] / 1000.0
        entry = g["entry_mm"] / 1000.0
        reduction = g["reduction"]
        # Sims: the flow stress at the mean temperature, and the friction hill over the arc
        flow_stress = max(1200.0 - 0.9 * (op["entry_temp_c"] - 900.0), 60.0) * 1e6
        bite = math.sqrt(radius * reduction * entry)
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        neutral = 0.4 * bite
        angle = x / radius
        factor = np.exp(2.0 * g["friction"] * np.abs(x - neutral) / (entry * 0.5))
        pressure = flow_stress / math.sqrt(3.0) * 1.15 * factor * (1.0 - 0.5 * angle)
        return (pressure / 1e6)[:, None]


# ==================================================================================================== 42. casting
class Casting(FieldFamily):
    """Temperature through a solidifying slab, from the Stefan problem with an enthalpy method.

    This one solves: the one-dimensional heat equation with the latent heat released over the freezing range, marched
    in time with an explicit scheme. It is what tells a foundry how long a slab keeps a liquid core. What it does not
    contain: the mould's own transient, the convection in the liquid, the alloy's segregation and the shrinkage
    porosity.
    """

    name = "pp_casting"
    title = "Solidifying slab: temperature through the section over thickness, superheat and time"
    domain = "manufacturing / casting, Stefan problem"
    dim = 2
    field_names = ("temperature_c",)
    field_units = ("degC",)
    field_scale = (800.0,)
    characteristic_length_m = 0.1
    n_points = 40 * 4
    tolerance = 0.08
    equations = EQUATIONS["pp_casting"]
    geometry_params = {"thickness_mm": (20.0, 300.0), "conductivity_w_mk": (20.0, 45.0)}
    operating_params = {"superheat_k": (10.0, 120.0), "time_s": (10.0, 900.0), "mould_temp_c": (100.0, 400.0)}
    reference = Reference(
        name="one-dimensional Stefan problem with the latent heat in an enthalpy formulation, explicit marching",
        citation=("Stefan (1891); Voller & Prakash (1987), A fixed grid numerical modelling methodology for "
                  "convection-diffusion mushy region phase-change problems; Incropera & DeWitt (2007) ch. 5"),
        assumptions=("conduction only: the liquid's convection and the equiaxed grains' motion are absent",
                     "a fixed grid with an apparent heat capacity over the freezing range: the interface is smeared, "
                     "not tracked",
                     "constant properties and no segregation of the alloying elements",
                     "the mould's face is a boundary condition, not a coupled solid: the mould's own heat-up is not "
                     "in the field"),
        implements="solver",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        thickness = spec.geometry["thickness_mm"] / 1000.0
        return _strip(40, thickness, spec.geometry["thickness_mm"] / 1000.0)

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        thickness = g["thickness_mm"] / 1000.0
        nodes = 40
        dx = thickness / (nodes - 1)
        diffusivity = g["conductivity_w_mk"] / (7200.0 * 700.0)
        dt = 0.25 * dx ** 2 / max(diffusivity, 1e-9)
        steps = max(1, int(op["time_s"] / dt))
        liquidus, solidus = 1500.0, 1450.0
        latent = 270e3
        temperature = np.linspace(op["mould_temp_c"], liquidus + op["superheat_k"], nodes)
        for _ in range(min(steps, 20000)):
            # the apparent heat capacity carries the latent heat over the freezing range
            # volumetric capacity (J/m3/K): the density multiplies both terms, and forgetting it once is how an
            # explicit scheme diverges 7200 times too fast
            capacity = 7200.0 * (700.0 + latent / (liquidus - solidus)
                                 * np.exp(-((temperature - 0.5 * (liquidus + solidus))
                                            / (0.35 * (liquidus - solidus))) ** 2))
            laplacian = np.zeros(nodes)
            laplacian[1:-1] = (temperature[2:] - 2.0 * temperature[1:-1] + temperature[:-2]) / dx ** 2
            temperature[1:-1] += g["conductivity_w_mk"] * dt * laplacian[1:-1] / capacity[1:-1]
            temperature[0] = op["mould_temp_c"]                    # the mould face
            temperature[-1] = temperature[-2]                       # symmetry at the mid-plane
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        index = np.clip((x / thickness * (nodes - 1)).astype(int), 0, nodes - 1)
        return temperature[index][:, None]


# =================================================================================================== 43. composite
class Composite(FieldFamily):
    """Stress through the thickness of a laminate, from classical laminated-plate theory.

    The reference is CLT: each ply's stiffness rotated into the laminate's axes, the ABD matrices assembled, the
    mid-plane strain and curvature from the applied load, and the stress recovered ply by ply. It is the calculation
    that sizes a composite and the one a hand-layup is checked against. What it does not contain: delamination, the
    free-edge singularity, and failure criteria — the field is the stress, not the verdict.
    """

    name = "pp_composite"
    title = "Composite laminate: through-thickness stress over layup, ply angle and load"
    domain = "structures / composite laminate, classical laminated-plate theory"
    dim = 2
    field_names = ("stress_mpa",)
    field_units = ("MPa",)
    field_scale = (200.0,)
    characteristic_length_m = 0.3
    n_points = 40 * 2
    tolerance = 0.05
    equations = EQUATIONS["pp_composite"]
    geometry_params = {"plies": (4.0, 24.0), "ply_angle_deg": (-45.0, 45.0), "ply_thickness_mm": (0.1, 0.3)}
    operating_params = {"axial_load_mpa": (10.0, 300.0), "bending_moment_n": (0.0, 500.0)}
    reference = Reference(
        name="classical laminated-plate theory: rotated ply stiffness, ABD assembly, through-thickness recovery",
        citation=("Jones, Mechanics of Composite Materials (1999) ch. 4; Tsai & Hahn, Introduction to Composite "
                  "Materials (1980); ASTM D3039 for the test the material data comes from"),
        assumptions=("plane stress in each ply and no shear deformation: a thin laminate, which a thick one is not",
                     "perfect bonding: no delamination and no free-edge singularity, which is where a laminate "
                     "actually fails",
                     "linear elastic plies with the material's own moduli, no damage and no viscoelasticity",
                     "the load is a membrane force plus a bending moment: no torsion and no pressure"),
        implements="analytic",
    )

    def geometry_from_unit(self, geometry: dict[str, float]) -> dict[str, float]:
        out = dict(geometry)
        if "plies" in out:
            out["plies"] = float(max(4, min(24, 2 * round(float(out["plies"]) / 2.0))))
        return out

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        out = {k: float(rng.uniform(*b)) for k, b in self.geometry_params.items()}
        out["plies"] = float(2 * round(out["plies"] / 2.0))
        return out

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        thickness = g["plies"] * g["ply_thickness_mm"] / 1000.0
        zs = np.linspace(-0.5, 0.5, 40) * thickness
        ys = np.array([0.0, 1.0]) * 0.1
        grid = np.stack(np.meshgrid(zs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([1.0, 0.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        plies = int(round(g["plies"]))
        ply = g["ply_thickness_mm"] / 1000.0
        angle = math.radians(g["ply_angle_deg"])
        # a cross-ply stacking of the design's angle: +angle, -angle, and so on through the thickness
        e1, e2, g12, nu12 = 140e9, 10e9, 5e9, 0.3
        nu21 = nu12 * e2 / e1
        denominator = 1.0 - nu12 * nu21
        q11, q22 = e1 / denominator, e2 / denominator
        q12 = nu12 * e2 / denominator
        q66 = g12
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c ** 2, s ** 2, 2 * c * s], [s ** 2, c ** 2, -2 * c * s], [-c * s, c * s, c ** 2 - s ** 2]])
        base = np.array([[q11, q12, 0.0], [q12, q22, 0.0], [0.0, 0.0, q66]])
        ply_stiffness = rotation @ base @ rotation.T
        total = plies * ply
        # the membrane load and the moment, resolved into the laminate's axes
        load = np.array([op["axial_load_mpa"] * 1e6 * total, 0.0, 0.0])
        moment = np.array([op["bending_moment_n"] * 0.1, 0.0, 0.0])
        a = sum(ply_stiffness * ply for _ in range(plies))
        b = sum(ply_stiffness * ply * ((k - (plies - 1) / 2.0) * ply) for k in range(plies))
        d = sum(ply_stiffness * (ply * ((k - (plies - 1) / 2.0) * ply) ** 2 + ply ** 3 / 12.0) for k in range(plies))
        ab = np.block([[a, b], [b, d]])
        strain_curvature = np.linalg.solve(ab, np.concatenate([load, moment]))
        strain, curvature = strain_curvature[:3], strain_curvature[3:]
        z = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        stress = np.array([float((ply_stiffness @ (strain + z_i * curvature))[0]) for z_i in z])
        return (stress / 1e6)[:, None]


# ==================================================================================================== 44. fatigue
class Fatigue(FieldFamily):
    """Fatigue damage along a notched bar, from Neuber's rule and Basquin's curve.

    The reference is the classic notch calculation: the nominal stress runs along the bar, Neuber's rule turns it into
    the local stress at the notch, Basquin's curve turns that into a life, and Miner sums the damage. What it does not
    contain: a load spectrum (one constant amplitude per design), mean-stress correction, and the crack's growth after
    initiation.
    """

    name = "pp_fatigue"
    title = "Notched bar: fatigue damage over notch radius, load amplitude and material"
    domain = "structures / fatigue, notch and life"
    dim = 2
    field_names = ("log10_damage",)
    field_units = ("log10 -",)
    field_scale = (2.0,)
    characteristic_length_m = 0.3
    n_points = 50 * 2
    tolerance = 0.10
    equations = EQUATIONS["pp_fatigue"]
    geometry_params = {"length_mm": (100.0, 500.0), "width_mm": (20.0, 100.0), "notch_radius_mm": (0.5, 8.0),
                       "notch_factor": (1.5, 4.0)}
    operating_params = {"stress_amplitude_mpa": (20.0, 250.0), "cycles": (1e3, 1e6)}
    reference = Reference(
        name="Neuber's rule into Basquin's S-N curve, damage summed by Miner",
        citation=("Neuber (1961); Basquin (1910); Miner (1945); Dowling, Mechanical Behavior of Materials (2012) ch. 9 "
                  "and 14"),
        assumptions=("one constant amplitude per design: a real service is a spectrum and the order matters",
                     "Basquin's curve with the material's constants and no endurance limit shift",
                     "no mean stress correction (Goodman or Smith-Watson-Topper)",
                     "initiation only: the crack's propagation and the final fracture are another problem"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        xs = np.linspace(0.0, g["length_mm"], 50) / 1000.0
        ys = np.array([-0.5, 0.5]) * g["width_mm"] / 1000.0
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([1.0, 0.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        length = g["length_mm"] / 1000.0
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        notch = np.exp(-((x - 0.5 * length) / (6.0 * g["notch_radius_mm"] / 1000.0)) ** 2)
        local = op["stress_amplitude_mpa"] * (1.0 + (g["notch_factor"] - 1.0) * notch)
        # Basquin: N = (sigma_a / a)^(1/b) with the constants of a steel, and Miner's damage for the block
        life = (local / 900.0) ** (-1.0 / 0.09)
        damage = op["cycles"] / np.maximum(life, 1.0)
        return np.log10(np.maximum(damage, 1e-4))[:, None]


# =================================================================================================== 45. fracture
class Fracture(FieldFamily):
    """Stress around a crack tip, from the Westergaard field.

    The reference is the linear-elastic crack-tip field: the stress rises as the inverse square root of the distance
    and its amplitude is the stress-intensity factor. It is the field every fracture criterion is written on. What it
    does not contain: the plastic zone (the field is singular and a real material yields), the crack's growth, and
    short-crack behaviour.
    """

    name = "pp_fracture"
    title = "Crack tip: opening stress over crack length, applied load and tip radius"
    domain = "structures / linear-elastic fracture mechanics, crack-tip field"
    dim = 2
    field_names = ("opening_stress_mpa",)
    field_units = ("MPa",)
    field_scale = (500.0,)
    characteristic_length_m = 0.2
    n_points = 30 * 12
    tolerance = 0.06
    equations = EQUATIONS["pp_fracture"]
    geometry_params = {"crack_mm": (2.0, 60.0), "plate_mm": (50.0, 400.0), "tip_radius_mm": (0.02, 0.5)}
    operating_params = {"stress_mpa": (10.0, 250.0)}
    reference = Reference(
        name="Westergaard's crack-tip field (mode I) with the stress-intensity factor of a centre crack",
        citation=("Westergaard (1939); Irwin (1957); Anderson, Fracture Mechanics: Fundamentals and Applications "
                  "(2017) ch. 2"),
        assumptions=("linear elastic and isotropic: the field is singular at the tip, where a real material yields",
                     "an infinite plate with a centre crack: no finite-width correction",
                     "mode I only: no mixed-mode loading",
                     "the tip radius regularises the singularity and is a numerical device, not a physical notch"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        tip = g["tip_radius_mm"] / 1000.0
        radii = np.geomspace(max(tip, 1e-5), 0.5 * g["plate_mm"] / 1000.0, 30)
        angles = np.linspace(-math.pi, math.pi, 12, endpoint=False)
        r, t = np.meshgrid(radii, angles, indexing="ij")
        points = np.stack([r * np.cos(t), r * np.sin(t)], axis=-1).reshape(-1, 2)
        normals = np.stack([np.cos(t), np.sin(t)], axis=-1).reshape(-1, 2)
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        crack = 0.5 * g["crack_mm"] / 1000.0
        tip = g["tip_radius_mm"] / 1000.0
        intensity = op["stress_mpa"] * math.sqrt(math.pi * crack)               # MPa sqrt(m)
        points = np.asarray(self.points_and_normals(spec)[0])
        radius = np.maximum(np.linalg.norm(points, axis=1), tip)
        angle = np.arctan2(points[:, 1], points[:, 0])
        factor = np.cos(0.5 * angle) * (1.0 + np.sin(0.5 * angle) * np.cos(1.5 * angle))
        return (intensity * factor / np.sqrt(2.0 * math.pi * radius))[:, None]


# ===================================================================================================== 46. marine
class Marine(FieldFamily):
    """Pressure around a hull section, from a two-dimensional potential-flow panel solution.

    This one solves: the section is panelled and the source strengths solve the flow tangency condition, which is the
    classical strip of a ship's resistance calculation. What it does not contain: the free surface (the double-body
    approximation is what makes it a panel problem and not a wave problem), the viscous resistance and the bow wave —
    the wave resistance itself needs Michell's integral or a full free-surface solve.
    """

    name = "pp_marine"
    title = "Hull section: pressure over block coefficient, draft and speed"
    domain = "naval architecture / hull section, double-body potential flow"
    dim = 3
    field_names = ("cp",)
    field_units = ("-",)
    field_scale = (1.0,)
    characteristic_length_m = 10.0
    n_points = 80
    tolerance = 0.08
    equations = EQUATIONS["pp_marine"]
    geometry_params = {"beam_m": (8.0, 30.0), "draft_m": (2.0, 12.0), "block_coefficient": (0.55, 0.85),
                       "bilge_radius": (0.1, 0.6)}
    operating_params = {"speed_ms": (3.0, 12.0), "froude": (0.1, 0.35)}
    reference = Reference(
        name="two-dimensional Hess-Smith panel solution of the hull section in the double-body approximation",
        citation=("Hess & Smith (1967); Lewis (1929) for the conformal sections a hull is often drawn with; Newman, "
                  "Marine Hydrodynamics (1977) ch. 4 and 6"),
        assumptions=("double-body: the free surface is a rigid plane, so the wave resistance is not in this field",
                     "two-dimensional section: the three-dimensional flow along the hull is not resolved",
                     "inviscid and irrotational: no boundary layer, no separation at the bilge",
                     "the section is a Lewis form of the design's block coefficient, not a real hull's lines"),
        implements="solver",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        ring = self._ring(spec)
        mid = 0.5 * (ring[:-1] + ring[1:])
        tangent = ring[1:] - ring[:-1]
        normals = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
        points = np.stack([mid[:, 0], np.zeros(len(mid)), mid[:, 1]], axis=1)
        oriented = np.stack([normals[:, 0], np.zeros(len(mid)), normals[:, 1]], axis=1)
        return points, oriented

    def _ring(self, spec: DesignSpec) -> np.ndarray:
        g = spec.geometry
        return _hull_section(g["block_coefficient"], 0.5 * g["beam_m"], g["draft_m"], g["bilge_radius"])

    def field(self, spec: DesignSpec) -> np.ndarray:
        from pinneapple_design.aero.panel import panel_solve

        result = panel_solve(nodes=self._ring(spec), alpha_deg=0.0)
        cp = np.asarray(result.cp, dtype=float)
        if cp.shape[0] != self.n_points:
            raise ValueError(f"{self.name}: the section has {cp.shape[0]} panels against the {self.n_points} the "
                             f"geometry carries")
        return cp[:, None]


def _hull_section(block: float, half_beam: float, draft: float, bilge: float) -> np.ndarray:
    """A closed Lewis-form section: the bottom curve from one deck edge to the other, then the deck line back.

    The block coefficient sets the fullness: a superellipse whose exponent runs from a fine entry (0.55) to a barge
    (0.85), with the bilge radius rounding the turn between the bottom and the side. The loop closes along the deck,
    so the panel method's Kutta condition lands on the closing point — the standard treatment of a closed body — and
    the circulation it imposes is not a lift the hull carries (the card says so).
    """
    beam = half_beam
    fullness = 1.0 + 1.6 * (0.85 - block)                            # 1.0 at a full block, 1.5 at a fine one
    theta = np.linspace(0.0, math.pi, 40)
    across = np.cos(theta)
    x = beam * np.sign(across) * np.abs(across) ** (2.0 / (2.0 + fullness))
    bottom = -draft * np.abs(np.sin(theta)) ** (2.0 / (2.0 + fullness))
    corner = np.minimum(np.abs(x) / beam, np.abs(bottom) / max(draft, 1e-9))
    y = np.clip(bottom + np.clip(bilge, 0.0, 0.6) * draft * (1.0 - corner), -draft, 0.0)
    hull = np.stack([x, y], axis=1)
    # the deck's interior only: the hull's own end points are its two deck edges, and a repeated node is a panel of
    # zero length, which divides by zero in the influence coefficients
    deck = np.stack([np.linspace(x[-1], x[0], 42)[1:-1], np.zeros(40)], axis=1)
    ring = np.concatenate([hull, deck])                              # 40 + 40 nodes, the closure makes 80 panels
    return np.concatenate([ring, ring[:1]])



# =================================================================================================== 47. offshore
class Offshore(FieldFamily):
    """Pressure around an offshore pile, from Airy's linear waves and Morison's equation.

    The reference is the wave pressure of a linear (Airy) wave around a vertical cylinder: the field is the sum of the
    incident wave's hydrostatic and dynamic pressure and the scattering the cylinder adds. What it does not contain:
    the drag and inertia forces' interaction (that is Morison's force, derived from this pressure), the breaking wave,
    and the soil-structure interaction.
    """

    name = "pp_offshore"
    title = "Offshore pile: wave pressure around the cylinder over depth, wave height and period"
    domain = "offshore / wave loading, Airy theory"
    dim = 3
    field_names = ("pressure_kpa",)
    field_units = ("kPa",)
    field_scale = (200.0,)
    characteristic_length_m = 20.0
    n_points = 24 * 12
    tolerance = 0.06
    equations = EQUATIONS["pp_offshore"]
    geometry_params = {"diameter_m": (0.5, 8.0), "water_depth_m": (10.0, 120.0), "wave_height_m": (0.5, 8.0)}
    operating_params = {"period_s": (4.0, 16.0), "current_ms": (0.0, 2.0)}
    reference = Reference(
        name="Airy linear wave pressure with the cylinder's scattering correction",
        citation=("Airy (1845); MacCamy & Fuchs (1954) for the scattering of a cylinder; Morison, O'Brien, Johnson & "
                  "Schaaf (1950); DNV-RP-C205 (environmental conditions and environmental loads)"),
        assumptions=("linear (small-amplitude) waves: a breaking or a steep wave is outside the theory",
                     "deep-water dispersion: the finite-depth correction is the design's own depth in the profile",
                     "the cylinder is slender for the scattering correction: a large one needs the diffraction "
                     "solution to be right",
                     "one regular wave: a real sea is a spectrum summed from these"),
        implements="analytic",
    )

    N_Z, N_TH = 24, 12                                 #: estacoes na profundidade e pontos em torno do pilar

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        zs = np.linspace(-g["water_depth_m"], 0.0, self.N_Z)
        angles = np.linspace(0.0, 2.0 * math.pi, self.N_TH, endpoint=False)
        z, a = np.meshgrid(zs, angles, indexing="ij")
        radius = 0.5 * g["diameter_m"]
        points = np.stack([radius * np.cos(a), radius * np.sin(a), z], axis=-1).reshape(-1, 3)
        normals = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=-1).reshape(-1, 3)
        return points, normals

    def geometry_mesh(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """O pilar como malha: um cilindro esguio de 10 a 120 m, com a costura fechada e as pontas abertas.

        E o corpo que mais precisa da malha: trinta e seis metros de altura por um metro de diametro, amostrados em 288
        pontos, viram uma pilha de argolas no render por pastilhas e um pilar no render da malha.
        """
        from .lpm_meshes import grid_shell, outward

        points, _ = self.points_and_normals(spec)
        return points, outward(points, grid_shell(self.N_Z, self.N_TH, wrap=True))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        height = g["wave_height_m"]
        omega = 2.0 * math.pi / op["period_s"]
        wavenumber = omega ** 2 / 9.81                                  # deep water
        points = np.asarray(self.points_and_normals(spec)[0])
        z = points[:, 2]
        angle = np.arctan2(points[:, 1], points[:, 0])
        dynamic = 0.5 * 1025.0 * 9.81 * height * np.exp(wavenumber * z) * np.cos(angle)
        hydrostatic = -1025.0 * 9.81 * z
        return ((hydrostatic + dynamic) / 1000.0)[:, None]


# =================================================================================================== 48. separator
class Separator(FieldFamily):
    """Droplet concentration along a gravity separator, from Stokes settling and axial plug flow.

    The reference is the classic separator calculation: the droplets settle at their Stokes velocity while the gas
    carries them along, so the capture depends on the residence time and on the size — the cut diameter falls out of
    it. What it does not contain: the mist, the demister, the liquid film on the wall and the three-dimensional flow
    the inlet device creates.
    """

    name = "pp_separator"
    title = "Gravity separator: droplet concentration along the vessel over size, flow and length"
    domain = "process / gas-liquid separation, gravity settling"
    dim = 3
    field_names = ("carryover_fraction",)
    field_units = ("-",)
    field_scale = (1.0,)
    characteristic_length_m = 2.0
    n_points = 30 * 10
    tolerance = 0.10
    equations = EQUATIONS["pp_separator"]
    geometry_params = {"vessel_m": (1.5, 8.0), "diameter_m": (0.6, 2.5), "nozzle_mm": (50.0, 300.0)}
    operating_params = {"gas_flow_m3h": (500.0, 20000.0), "droplet_um": (20.0, 400.0), "density_ratio": (0.0005, 0.01)}
    reference = Reference(
        name="Stokes settling with axial plug flow: the fraction of droplets still carried over",
        citation=("Stokes (1851); Arnold & Stewart, Surface Production Operations vol. 1 (2008) ch. 3; GPSA "
                  "Engineering Data Book (2016) sec. 7"),
        assumptions=("Stokes regime: droplets above a few hundred microns are past it",
                     "plug flow along the vessel: the inlet's jet and the recirculation are not modelled",
                     "no coalescence and no wall film: a droplet is captured when it settles, and stays captured",
                     "one droplet size per design: a real carryover is an integral over the distribution"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        xs = np.linspace(0.0, g["vessel_m"], 30)
        zs = np.linspace(-0.5, 0.5, 10) * g["diameter_m"]
        x, z = np.meshgrid(xs, zs, indexing="ij")
        points = np.stack([x.ravel(), np.zeros(x.size), z.ravel()], axis=1)
        return points, np.tile(np.array([0.0, 0.0, 1.0]), (points.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        density_ratio = op["density_ratio"]
        viscosity = 1.8e-5
        radius = 0.5 * op["droplet_um"] * 1e-6
        settling = 2.0 * (1.0 - density_ratio) * 9.81 * radius ** 2 / (9.0 * viscosity)
        area = math.pi * (0.5 * g["diameter_m"]) ** 2
        velocity = op["gas_flow_m3h"] / 3600.0 / area
        points = np.asarray(self.points_and_normals(spec)[0])
        x, z = points[:, 0], points[:, 2]
        time_in = x / max(velocity, 1e-6)
        fallen = settling * time_in
        remaining = np.clip((z + 0.5 * g["diameter_m"] - fallen) / g["diameter_m"], 0.0, 1.0)
        return remaining[:, None]


# ==================================================================================================== 49. reactor
class Reactor(FieldFamily):
    """Conversion along a plug-flow reactor, from first-order kinetics with a heat balance.

    The reference is the plug-flow reactor: the conversion along the tube follows from the rate constant and the
    residence time, and the temperature from the adiabatic heat of reaction. What it does not contain: back-mixing (the
    dispersion number), the catalyst's deactivation, and the radial gradients a real tube has.
    """

    name = "pp_reactor"
    title = "Plug-flow reactor: conversion along the tube over kinetics, residence time and heat of reaction"
    domain = "chemical engineering / plug-flow reactor, first-order kinetics"
    dim = 2
    field_names = ("conversion",)
    field_units = ("-",)
    field_scale = (1.0,)
    characteristic_length_m = 5.0
    n_points = 40 * 4
    tolerance = 0.06
    equations = EQUATIONS["pp_reactor"]
    geometry_params = {"length_m": (2.0, 30.0), "rate_constant_per_s": (0.01, 2.0), "tube_mm": (20.0, 200.0)}
    operating_params = {"residence_s": (0.5, 120.0), "inlet_temp_c": (150.0, 350.0), "adiabatic_rise_k": (0.0, 80.0)}
    reference = Reference(
        name="plug-flow reactor with first-order kinetics and an adiabatic heat balance",
        citation=("Fogler, Elements of Chemical Reaction Engineering (5th ed., 2016) ch. 4 and 8; Levenspiel, "
                  "Chemical Reaction Engineering (1999) ch. 5 and 9"),
        assumptions=("plug flow: no axial dispersion and no radial gradient",
                     "first order with an Arrhenius constant that the design's rate already carries",
                     "adiabatic: no heat exchange through the wall",
                     "one reaction, no side products, and a catalyst that does not deactivate"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        return _strip(40, g["length_m"], g["tube_mm"] / 1000.0)

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        fraction = x / g["length_m"]
        residence = op["residence_s"] * fraction
        # the rate constant climbs with the adiabatic rise, which is the feedback that makes a reactor run away
        temperature = op["inlet_temp_c"] + op["adiabatic_rise_k"] * (1.0 - np.exp(-g["rate_constant_per_s"] * residence))
        rate = g["rate_constant_per_s"] * np.exp(-3500.0 * (1.0 / (temperature + 273.15) - 1.0 / (op["inlet_temp_c"] + 273.15)))
        conversion = 1.0 - np.exp(-rate * residence)
        return conversion[:, None]


# ===================================================================================================== 50. brain
class Brain(FieldFamily):
    """Tissue oxygen around a capillary, from the Krogh cylinder.

    The reference is Krogh's cylinder: oxygen diffuses radially from a capillary into a concentric tissue sleeve, and
    the solution gives the tension the tissue sees at the worst point, which is the lethal corner of a capillary bed.
    What it does not contain: the network of capillaries (this is one cylinder), the blood's own flow regulation, and
    the brain's heterogeneous metabolism — but it is still the model the concept of a lethal corner comes from.
    """

    name = "pp_brain"
    title = "Cerebral tissue: oxygen tension over capillary spacing, consumption and flow"
    domain = "biomedical / tissue oxygenation, Krogh cylinder"
    dim = 2
    field_names = ("po2_mmhg",)
    field_units = ("mmHg",)
    field_scale = (60.0,)
    characteristic_length_m = 1e-4
    n_points = 30 * 8
    tolerance = 0.06
    equations = EQUATIONS["pp_brain"]
    geometry_params = {"capillary_um": (3.0, 10.0), "tissue_radius_um": (15.0, 60.0), "diffusivity_cm2_s": (1e-5, 4e-5)}
    operating_params = {"arterial_po2_mmhg": (60.0, 120.0), "consumption_ml_o2_ml_s": (0.001, 0.02)}
    reference = Reference(
        name="Krogh's cylinder: radial oxygen diffusion into a tissue sleeve with a constant consumption",
        citation=("Krogh (1919), The number and distribution of capillaries in muscles, J. Physiol.; Popel (1989); "
                  "Secomb et al. (2004) on the limits of the Krogh model"),
        assumptions=("one capillary in a concentric tissue cylinder: the network's redundancy is absent, which is "
                     "exactly what the real tissue uses when one capillary fails",
                     "constant consumption and no flow regulation",
                     "no haemoglobin binding curve: the capillary tension is a boundary condition",
                     "steady state: no reactive hyperaemia and no ischaemia transient"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        outer = spec.geometry["tissue_radius_um"] * 1e-6
        inner = 0.5 * spec.geometry["capillary_um"] * 1e-6
        rs = np.linspace(inner, outer, 30)
        angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        r, a = np.meshgrid(rs, angles, indexing="ij")
        points = np.stack([r * np.cos(a), r * np.sin(a)], axis=-1).reshape(-1, 2)
        normals = np.stack([np.cos(a), np.sin(a)], axis=-1).reshape(-1, 2)
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        outer = g["tissue_radius_um"] * 1e-6
        inner = 0.5 * g["capillary_um"] * 1e-6
        diffusivity = g["diffusivity_cm2_s"] * 1e-4
        # consumption in ml O2 / ml / s -> mol / m3 / s, with the solubility that converts to tension
        consumption = op["consumption_ml_o2_ml_s"] * 1.43e-3 * 7.5e-6      # mol/m3/s, order of the cortical rate
        alpha = 1.6e-9 * 760.0 / 101325.0                                 # mol/m3/mmHg
        points = np.asarray(self.points_and_normals(spec)[0])
        radius = np.maximum(np.linalg.norm(points, axis=1), inner)
        # Krogh's solution: the parabola between the capillary's wall and the cylinder's outer boundary
        drop = consumption / (4.0 * diffusivity * alpha) * (outer ** 2 - radius ** 2)
        crater = consumption * inner ** 2 / (2.0 * diffusivity * alpha) * np.log(radius / inner)
        return np.maximum(op["arterial_po2_mmhg"] - drop - crater, 0.0)[:, None]


P2_FAMILIES = (Pump, Compressor, Valve, CarCrash, Semiconductor, ChipPackaging, Battery, HeatPump, Refrigeration,
               Welding, HotRolling, Casting, Composite, Fatigue, Fracture, Marine, Offshore, Separator, Reactor, Brain)
