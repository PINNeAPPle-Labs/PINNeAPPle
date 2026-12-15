"""The industrial design spaces: the five families the catalogue adds after the first eleven.

The first eleven spaces (:mod:`pinneapple_neural.lpm_families`, :mod:`~.lpm_families_3d` and the published campaign
of :mod:`~.lpm_real_data`) answer the five textbook problems in two and three dimensions. This module answers five more
that a customer actually asks for, and each one is built the same way: a design space, a reference that produces the
field, and a card that says what the reference does **not** contain.

The rules of the pipeline hold here too, and they are the reason these families are usable rather than merely runnable:

* the points are the geometry the model sees, in metres, normalised by one declared ``characteristic_length_m``;
* ``operating`` carries the operating point only — current density, flow rate, wind speed — never the geometry;
* every field carries a ``field_scale`` so a family whose numbers are orders of magnitude apart trains on all of them;
* the reference is named, cited and bounded by its assumptions, and the card repeats them beside the measured error.

What none of these five does, and each says so in its own docstring: resolve a field it has not modelled. The motor's
field is the air-gap flux density of a one-dimensional magnetic circuit, not a finite-element solution; the cold plate's
is a thermal resistance network, not a conjugate CFD run; the turbine's is a blade-element momentum solution paired with
a panel section; the car's is a published OpenFOAM campaign read off disk, and the aircraft's is a vortex lattice. A
surrogate is only as honest as the reference it was fitted to, and the card is where that sentence is enforced.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from pinneapple_core._repo_paths import checkout_root
from pinneapple_design.aero.airframe import Airframe
from pinneapple_design.aero.panel import airfoil_nodes, panel_solve

from .lpm_equations import EQUATIONS
from .lpm_families_3d import N_PER_SIDE, Wing3D, _beta
from .lpm_pipeline import DesignSpec, FieldFamily, Reference

__all__ = ["AhmedBody", "Aircraft", "ColdPlate", "MagnetMotor", "WindTurbine"]

MU0 = 4.0e-7 * math.pi


def _even_poles(value: float) -> float:
    """A magnet rotor has poles in pairs: the drawn count snapped to an even number inside the declared range."""
    return float(max(4, min(12, 2 * round(float(value) / 2.0))))


# --------------------------------------------------------------------------------------------------------------------
# shared with the 3-D wing: a section solve that carries a prescribed lift, and the surface it produces
# --------------------------------------------------------------------------------------------------------------------
def _ring(shape: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Panel mid-points, outward normals and panel lengths of a closed section, in chord units."""
    nodes = airfoil_nodes(shape, N_PER_SIDE, close_te=True)
    ring = nodes[:-1] if np.allclose(nodes[0], nodes[-1]) else nodes
    following = np.roll(ring, -1, axis=0)
    mid = 0.5 * (ring + following)
    tangent = following - ring
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    area = 0.5 * np.sum(ring[:, 0] * following[:, 1] - following[:, 0] * ring[:, 1])
    if area < 0.0:
        normal = -normal
    return mid, normal, np.linalg.norm(tangent, axis=1)


def _section_cp(shape: np.ndarray, target_cl: float) -> np.ndarray:
    """The section's Cp at the incidence that carries ``target_cl``.

    Two incompressible panel solves give the slope; the secant is then corrected with the ``cl`` the section actually
    returned, so the integral of the Cp matches the load the lattice (or the blade-element solve) asked for — the
    identity the tests check, and the reason the field is a field and not a scaling of one shape.
    """
    lo = panel_solve(shape, 0.0, n_per_side=N_PER_SIDE, close_te=True)
    hi = panel_solve(shape, 2.0, n_per_side=N_PER_SIDE, close_te=True)
    slope = (hi.cl_pressure - lo.cl_pressure) / 2.0
    if abs(slope) < 1e-6:
        raise ValueError("the section has no lift slope")
    alpha = (target_cl - lo.cl_pressure) / slope
    result = lo if abs(alpha) < 1e-9 else panel_solve(shape, alpha, n_per_side=N_PER_SIDE, close_te=True)
    for _ in range(2):
        gap = target_cl - result.cl_pressure
        if abs(gap) < 1e-6:
            break
        alpha += gap / slope
        result = panel_solve(shape, alpha, n_per_side=N_PER_SIDE, close_te=True)
    return result.cp


def _strip(mid: np.ndarray, normal: np.ndarray, *, chord: float, angle: float, origin: np.ndarray) -> tuple:
    """One section rotated about its span axis and placed at ``origin``; every third axis is the span."""
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, 0.0, -sa], [0.0, 1.0, 0.0], [sa, 0.0, ca]])
    offset = np.stack([mid[:, 0] * chord, np.zeros_like(mid[:, 0]), mid[:, 1] * chord], axis=1)
    points = offset @ rot.T + origin
    normals = np.stack([normal[:, 0], np.zeros_like(normal[:, 0]), normal[:, 1]], axis=1) @ rot.T
    return points, normals


# ============================================================================================== 1. the electric motor
class MagnetMotor(FieldFamily):
    """Air-gap flux density of a surface-PM machine over the magnet design space.

    The reference is the **one-dimensional magnetic circuit** of a surface-permanent-magnet machine: the magnets' own
    magnetomotive force over the pole arcs, the armature reaction of a sinusoidal current sheet on the d-axis, and one
    permeance — the air gap in series with the magnet — shared by both. It is the model a motor designer sizes a magnet
    with, and it is exact within its own assumptions.

    The field is the normal flux density on the stator bore. Torque, iron loss and efficiency are **integrals of this
    field over the bore** (Maxwell stress, Steinmetz), so a surrogate that predicts the field predicts them by
    integration — which is why the field is what this family fits and not the four scalars.

    What it does not contain, and the card repeats: slotting (the stator is slotless, so the slot ripple a real machine
    shows is absent), fringing at the magnet edges (the pole transitions are sharp), leakage flux between adjacent
    magnets, and a finite-element field solution. Iron saturation enters only as a smooth ceiling at 2.05 T, which is
    the plateau a real lamination reaches and the only non-linearity the model has.
    """

    name = "pp_motor"
    title = "Surface-PM machine: air-gap flux density over magnet thickness, gap and pole coverage"
    domain = "electromagnetics / permanent-magnet synchronous machine, magnet design"
    dim = 2
    field_names = ("b_airgap_t",)
    field_units = ("T",)
    field_scale = (1.0,)
    characteristic_length_m = 0.05
    n_points = 180
    tolerance = 0.08
    equations = EQUATIONS["pp_motor"]
    geometry_params = {"rotor_radius_mm": (40.0, 80.0), "magnet_mm": (3.0, 8.0), "airgap_mm": (0.5, 2.0),
                       "magnet_frac": (0.60, 1.00)}
    geometry_features = {"poles": (4.0, 12.0)}
    operating_params = {"magnet_temp_c": (20.0, 120.0), "current_density_a_mm2": (0.0, 8.0)}
    reference = Reference(
        name="1-D magnetic circuit of a surface-PM machine: magnet MMF over the pole arcs plus a sinusoidal armature "
             "reaction, one permeance for both, and a smooth saturation ceiling",
        citation=("Hanselman, Brushless Permanent-Magnet Motor Design (1994) ch. 3 and 4 (magnet MMF, permeance "
                  "coefficient); Zhu, Howe & Mitchell (1993), on the air-gap field of surface-mounted magnets; "
                  "Pyrhönen, Jokinen & Hrabovcová, Design of Rotating Electrical Machines (2014) ch. 3 (armature "
                  "reaction and the MMF of a current sheet)"),
        assumptions=("slotless stator: the slot ripple and the Carter factor are not modelled",
                     "the magnets are radial and their edges are sharp: no fringing and no leakage between adjacent "
                     "poles",
                     "linear iron up to a smooth 2.05 T ceiling, which stands in for saturation; below it the circuit "
                     "is exact, and above it the ceiling is the model saying the design is over-driven",
                     "remanence falls linearly with temperature at -0.11 %/K from 1.30 T at 20 C (a sintered NdFeB "
                     "N42), and the armature current acts on the d-axis only",
                     "the field is the normal component on the bore: the tangential component, which carries the "
                     "torque, follows from the same current sheet and is not part of this field"),
        implements="analytic",
    )

    B_R_20C = 1.30            # T, a sintered NdFeB N42 at 20 C
    B_R_ALPHA = -0.0011       # 1/K, reversible loss of remanence with temperature
    MU_R = 1.05               # recoil permeability of a sintered magnet
    SATURATION_T = 2.05       # T, the plateau the tanh ceiling approaches
    SLOT_DEPTH_M = 0.012      # m, the winding depth the current density acts over
    COPPER_FILL = 0.40

    def geometry_from_unit(self, geometry: dict[str, float]) -> dict[str, float]:
        out = dict(geometry)
        if "poles" in out:
            out["poles"] = _even_poles(out["poles"])
        return out

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        """The magnet's box plus the pole count, which is a descriptor and not a length."""
        out = {k: float(rng.uniform(*b)) for k, b in self.geometry_params.items()}
        out["poles"] = _even_poles(float(rng.uniform(*self.geometry_features["poles"])))
        return out

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {"poles": spec.geometry["poles"]}

    def validate(self, spec: DesignSpec) -> str:
        poles = spec.geometry.get("poles")
        if poles is None or poles % 2:
            return f"the pole count {poles!r} is not an even number"
        if not 0.0 < spec.geometry["magnet_frac"] <= 1.0:
            return (f"the magnet covers {spec.geometry['magnet_frac']:.2f} of a pole pitch; it has to be inside "
                    f"(0, 1]")
        if spec.geometry["airgap_mm"] <= 0.0:
            return "the air gap has to be positive"
        return ""

    def _bore_radius(self, spec: DesignSpec) -> float:
        g = spec.geometry
        return (g["rotor_radius_mm"] + g["magnet_mm"] + g["airgap_mm"]) / 1000.0

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        theta = np.linspace(0.0, 2.0 * math.pi, self.n_points, endpoint=False)
        radius = self._bore_radius(spec)
        points = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
        normals = np.stack([np.cos(theta), np.sin(theta)], axis=1)          # outward, into the stator
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        g = spec.geometry
        poles = int(round(g["poles"]))
        theta = np.linspace(0.0, 2.0 * math.pi, self.n_points, endpoint=False)
        remanence = self.B_R_20C * (1.0 + self.B_R_ALPHA * (spec.operating["magnet_temp_c"] - 20.0))
        thickness = g["magnet_mm"] / 1000.0
        gap = g["airgap_mm"] / 1000.0 + thickness / self.MU_R
        # the magnet MMF over the pole arcs: +F over one pole, -F over the next, nothing in the inter-pole gap
        pole_pitch = 2.0 * math.pi / poles
        arc = g["magnet_frac"] * pole_pitch
        # the magnet arc is centred on a pole, and a pole is centred where the polarity is at its extreme
        phase = np.mod(theta + 0.5 * pole_pitch, pole_pitch) - 0.5 * pole_pitch
        polarity = np.sign(np.cos(poles * theta / 2.0))               # alternates every pole pitch
        inside = np.abs(phase) <= 0.5 * arc
        f_magnet = remanence * thickness / (MU0 * self.MU_R) * np.where(inside, polarity, 0.0)
        # the armature reaction: the fundamental of a sinusoidal current sheet, on the d-axis
        loading = spec.operating["current_density_a_mm2"] * 1e6 * self.COPPER_FILL * self.SLOT_DEPTH_M
        f_armature = loading * (0.5 * pole_pitch) / math.pi * np.cos(0.5 * poles * theta)
        linear = MU0 * (f_magnet + f_armature) / gap
        return (self.SATURATION_T * np.tanh(linear / self.SATURATION_T))[:, None]

    def ood_probes(self) -> list[tuple[str, DesignSpec]]:
        """A 2-pole machine with a third of the pole covered: outside the trained pole count and under-arc."""
        return [("a 2-pole machine with a third of the pole covered",
                 DesignSpec({"rotor_radius_mm": 35.0, "magnet_mm": 9.5, "airgap_mm": 2.6, "magnet_frac": 0.33,
                             "poles": 2.0}, {"magnet_temp_c": 140.0, "current_density_a_mm2": 16.0}, label="probe:2p"))]


# ================================================================================================= 2. the cold plate
class ColdPlate(FieldFamily):
    """Top-surface temperature of a cold plate with straight rectangular channels.

    The reference is a **thermal resistance network** with a 1-D energy balance along the flow and the classical
    conduction spread between two channels: the coolant warms along the plate, the wall-to-fluid film drops the
    channel wall by ``q/(h A)``, the base conducts that flux through its thickness, and the metal between two channels
    behaves as a thin fin whose tip is the hottest point of the plate. Every term is closed-form and the network is
    what a thermal engineer sizes a cold plate with before any CFD.

    What it does not contain: the flow field itself (the channels are taken as fully developed, uniform, one velocity
    per channel — no manifolds, no maldistribution, no recirculation), conjugate conduction in three dimensions (the
    spread is a 1-D fin solution across the pitch, not a Poisson solve), and any two-phase behaviour. The card says so
    beside the measured error.
    """

    name = "pp_coldplate"
    title = "Cold plate with straight channels: surface temperature rise over geometry, flow and power"
    domain = "thermal / liquid-cooled cold plate, conjugate heat transfer"
    dim = 3
    field_names = ("temperature_rise_c",)
    field_units = ("K",)
    field_scale = (20.0,)
    characteristic_length_m = 0.10
    n_points = 20 * 14
    tolerance = 0.06
    equations = EQUATIONS["pp_coldplate"]
    geometry_params = {"length_mm": (80.0, 160.0), "width_mm": (40.0, 100.0), "channel_width_mm": (2.0, 6.0),
                       "channel_height_mm": (3.0, 10.0), "base_mm": (2.0, 8.0)}
    geometry_features = {"n_channels": (5.0, 15.0)}
    operating_params = {"power_w": (50.0, 400.0), "flow_lpm": (0.5, 4.0), "t_inlet_c": (15.0, 45.0)}
    reference = Reference(
        name="1-D energy balance along the channel, film coefficient of a rectangular duct (Shah & London / "
             "Gnielinski), base conduction and the fin spread between two channels",
        citation=("Shah & London, Laminar Flow Forced Convection in Ducts (1978) table 42 (Nu of a rectangular duct); "
                  "Gnielinski (1976) for the turbulent branch; Incropera & DeWitt, Fundamentals of Heat and Mass "
                  "Transfer (2007) ch. 3 (fin of uniform cross-section and the thermal resistance network)"),
        assumptions=("fully developed, uniform flow in every channel: no manifold maldistribution and no "
                     "recirculation", "the channels are straight and rectangular with a constant section",
                     "one-dimensional conduction through the base: the spreading resistance is the fin solution "
                     "across the pitch, not a 2-D Poisson solve",
                     "water properties at 25 C and single phase throughout",
                     "the dissipated power is applied uniformly on the top surface"),
        implements="analytic",
    )

    K_AL = 205.0             # W/m/K
    RHO, CP, K_W, MU = 997.0, 4180.0, 0.60, 8.9e-4

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        out = {k: float(rng.uniform(*b)) for k, b in self.geometry_params.items()}
        out["n_channels"] = float(round(float(rng.uniform(*self.geometry_features["n_channels"]))))
        return out

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {"n_channels": spec.geometry["n_channels"]}

    def validate(self, spec: DesignSpec) -> str:
        g = spec.geometry
        channels = int(round(g["n_channels"]))
        if channels * g["channel_width_mm"] >= g["width_mm"]:
            return (f"{channels} channels of {g['channel_width_mm']:.1f} mm do not fit a {g['width_mm']:.0f} mm "
                    f"plate")
        if spec.operating["flow_lpm"] <= 0.0:
            return "the flow rate has to be positive"
        return ""

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        length, width = g["length_mm"] / 1000.0, g["width_mm"] / 1000.0
        xs = np.linspace(0.0, length, 20)
        ys = np.linspace(0.0, width, 14)
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        points = np.concatenate([grid, np.full((grid.shape[0], 1), g["base_mm"] / 1000.0)], axis=1)
        normals = np.tile(np.array([0.0, 0.0, 1.0]), (grid.shape[0], 1))
        return points, normals

    def _film(self, spec: DesignSpec) -> tuple[float, float]:
        """Film coefficient (W/m2/K) and the free-stream bulk rise per metre (K/m)."""
        g, op = spec.geometry, spec.operating
        width = g["channel_width_mm"] / 1000.0
        height = g["channel_height_mm"] / 1000.0
        channels = int(round(g["n_channels"]))
        flow = op["flow_lpm"] / 60000.0
        velocity = flow / (channels * width * height)
        hydraulic = 2.0 * width * height / (width + height)
        reynolds = self.RHO * velocity * hydraulic / self.MU
        prandtl = self.MU * self.CP / self.K_W
        if reynolds < 2300.0:
            nusselt = 8.235                      # parallel plates, constant flux: the laminar floor of a duct
        else:
            friction = (0.79 * math.log(reynolds) - 1.64) ** -2
            nusselt = (friction / 8.0) * (reynolds - 1000.0) * prandtl / (
                1.0 + 12.7 * math.sqrt(friction / 8.0) * (prandtl ** (2.0 / 3.0) - 1.0))
        film = nusselt * self.K_W / hydraulic
        mass_flow = self.RHO * flow
        rise_per_m = op["power_w"] / (mass_flow * self.CP * (g["length_mm"] / 1000.0))
        return film, rise_per_m

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        length, width = g["length_mm"] / 1000.0, g["width_mm"] / 1000.0
        thickness = g["base_mm"] / 1000.0
        channels = int(round(g["n_channels"]))
        channel_width = g["channel_width_mm"] / 1000.0
        pitch = width / channels
        film, rise_per_m = self._film(spec)
        flux = op["power_w"] / (length * width)
        wall = op["power_w"] / (channels * length * channel_width * film)
        base = flux * thickness / self.K_AL
        half_rib = 0.5 * (pitch - channel_width)
        points, _ = self.points_and_normals(spec)
        x, y = points[:, 0], points[:, 1]
        # distance to the nearest channel wall, which is where the fin spread starts: the metal runs from one channel
        # edge to the next, so the phase inside a pitch is what decides it
        phase = np.mod(y, pitch)
        distance = np.minimum(np.abs(phase - 0.5 * channel_width),
                              np.abs(phase - (pitch - 0.5 * channel_width)))
        spread = np.maximum(flux * (half_rib ** 2 - np.minimum(distance, half_rib) ** 2) / (2.0 * self.K_AL
                                                                                           * thickness), 0.0)
        # the field is the rise over the inlet and not the absolute temperature: with 3 K of spread over a 60 C
        # plate, a model that predicts the mean would score 5 % and learn nothing, which is the trap the whole
        # campaign is built to avoid
        return (rise_per_m * x + wall + base + spread)[:, None]

    def ood_probes(self) -> list[tuple[str, DesignSpec]]:
        """A 40-channel micro-plate at 5 lpm: outside the channel count and the flow the family trains on."""
        return [("a 40-channel micro-plate at 5 lpm",
                 DesignSpec({"length_mm": 200.0, "width_mm": 120.0, "channel_width_mm": 1.2, "channel_height_mm": 1.0,
                             "base_mm": 1.0, "n_channels": 40.0},
                            {"power_w": 800.0, "flow_lpm": 5.0, "t_inlet_c": 60.0}, label="probe:micro"))]


# ================================================================================================== 3. the turbine
class WindTurbine(FieldFamily):
    """Surface Cp on the blade of a horizontal-axis wind turbine, from blade-element momentum theory.

    The reference is **BEM with the Prandtl tip loss**: annular momentum balances the blade-element load station by
    station, which gives the induction factors and therefore the local inflow angle; the blade's own section is then
    solved by a panel method at the incidence that angle produces, and the resulting Cp is carried out to the blade
    surface. It is the model the industry sizes a rotor with, and — much more than VLM on a wing — it is what the
    turbine design space actually is: chord, twist and pitch decide the inflow angle, and the inflow angle decides the
    pressure.

    What it does not contain: a measured polar (the lift and drag are a thin-section estimate with a stall cap, not a
    wind-tunnel curve), tower shadow, yaw misalignment, tip vortices beyond the Prandtl factor, unsteady inflow and
    aeroelastic deflection. The card says so beside the measured error.
    """

    name = "pp_turbine"
    title = "HAWT blade at a design tip-speed ratio: surface Cp over radius, chord, twist and pitch"
    domain = "wind energy / horizontal-axis turbine rotor, blade-element momentum"
    dim = 3
    field_names = ("cp",)
    field_units = ("-",)
    field_scale = (1.0,)
    characteristic_length_m = 50.0
    n_points = 6 * 2 * N_PER_SIDE
    tolerance = 0.12
    equations = EQUATIONS["pp_turbine"]
    geometry_params = {"radius_m": (30.0, 80.0), "root_chord_m": (2.0, 5.0), "tip_chord_m": (0.3, 1.2),
                       "twist_root_deg": (10.0, 25.0), "pitch_deg": (-2.0, 6.0)}
    geometry_features = {"blades": (2.0, 4.0)}
    operating_params = {"wind_speed_ms": (6.0, 12.0), "tsr": (5.0, 9.0)}
    reference = Reference(
        name="blade-element momentum with the Prandtl tip loss, section solved by a Hess-Smith panel method",
        citation=("Glauert (1935), Airplane Propellers, div. L (blade-element momentum); Prandtl's tip-loss factor as "
                  "given in Burton et al., Wind Energy Handbook (2011) ch. 3; Hess & Smith (1967) for the section"),
        assumptions=("steady, uniform, axial inflow: no yaw, no shear, no tower shadow",
                     "the lift and drag are a thin-section estimate with a stall cap at 12 deg and a flat-plate drag "
                     "polar, not a measured curve, so the post-stall blade is the weakest part of the answer",
                     "Prandtl's factor is the only three-dimensional correction: the tip vortex is not resolved",
                     "the blade is rigid: no deflection, no coning",
                     "the sections are the family's NACA 0015 scaled by chord, so a cambered or a thick root section is "
                     "outside the space",
                     "the section incidence is clamped at 12 deg: past stall the panel solution is not a separated "
                     "flow and the post-stall blade is outside what this reference can say"),
        implements="solver",
    )

    def geometry_from_unit(self, geometry: dict[str, float]) -> dict[str, float]:
        out = dict(geometry)
        if "blades" in out:
            out["blades"] = float(max(2, min(4, round(float(out["blades"])))))
        return out

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        out = {k: float(rng.uniform(*b)) for k, b in self.geometry_params.items()}
        out["blades"] = float(round(float(rng.uniform(*self.geometry_features["blades"]))))
        return out

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {"blades": spec.geometry["blades"]}

    def validate(self, spec: DesignSpec) -> str:
        if spec.geometry["tip_chord_m"] >= spec.geometry["root_chord_m"]:
            return "the tip chord is larger than the root chord: that is not a rotor"
        if spec.operating["tsr"] <= 0.0:
            return "the tip-speed ratio has to be positive"
        return ""

    # -- the stations along the blade -------------------------------------------------------------------------------
    @staticmethod
    def _stations() -> np.ndarray:
        """Six stations from 20 % to 100 % of the radius: the root is inside the hub and carries no load."""
        return 0.5 * (np.linspace(0.20, 1.0, 7)[:-1] + np.linspace(0.20, 1.0, 7)[1:])

    def _chord(self, spec: DesignSpec, frac: float) -> float:
        g = spec.geometry
        return g["root_chord_m"] + (g["tip_chord_m"] - g["root_chord_m"]) * (frac - 0.20) / 0.80

    def _twist(self, spec: DesignSpec, frac: float) -> float:
        """The classical 1/r twist, anchored at the first station so the root angle is the geometry's own."""
        return spec.geometry["twist_root_deg"] * 0.20 / max(frac, 1e-6)

    def _bem(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """Induction factors and inflow angles at the stations, from the annular momentum balance."""
        op, g = spec.operating, spec.geometry
        blades = int(round(g["blades"]))
        radius = g["radius_m"]
        wind = op["wind_speed_ms"]
        omega = op["tsr"] * wind / radius
        a = np.full(self._stations().shape, 1.0 / 3.0)
        a_prime = np.zeros_like(a)
        phi = np.zeros_like(a)
        for _ in range(200):
            for index, frac in enumerate(self._stations()):
                r = frac * radius
                chord = self._chord(spec, frac)
                sigma = blades * chord / (2.0 * math.pi * r)
                phi[index] = math.atan2(wind * (1.0 - a[index]), omega * r * (1.0 + a_prime[index]))
                alpha = phi[index] - math.radians(self._twist(spec, frac) + g["pitch_deg"])
                # thin-section polar with a stall cap: the honest weak spot of a BEM answer
                lift = 2.0 * math.pi * alpha if abs(alpha) < math.radians(12.0) else \
                    math.copysign(2.0 * math.pi * math.radians(12.0), alpha) * 0.55
                drag = 0.012 + 0.01 * (math.degrees(alpha) - 4.0) ** 2 / 100.0
                normal = lift * math.cos(phi[index]) + drag * math.sin(phi[index])
                tangential = lift * math.sin(phi[index]) - drag * math.cos(phi[index])
                tip = (blades / 2.0) * (1.0 - frac) / max(frac * math.sin(phi[index]), 1e-6)
                loss = (2.0 / math.pi) * math.acos(min(max(math.exp(-tip), 1e-9), 1.0))
                sin2 = math.sin(phi[index]) ** 2
                axial = 1.0 / (4.0 * loss * sin2 / max(sigma * normal, 1e-9) + 1.0)
                tangential_new = 1.0 / (4.0 * loss * math.sin(phi[index]) * math.cos(phi[index])
                                        / max(sigma * tangential, 1e-9) - 1.0)
                a[index] += 0.35 * (min(axial, 0.95) - a[index])
                a_prime[index] += 0.35 * (min(max(tangential_new, -0.5), 0.5) - a_prime[index])
        return a, phi

    # -- the surface -------------------------------------------------------------------------------------------------
    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        shape = np.round(_turbine_section(), 6)
        mid, normal, _ = _ring(shape)
        points, normals = [], []
        for frac in self._stations():
            chord = self._chord(spec, frac)
            angle = math.radians(self._twist(spec, frac) + g["pitch_deg"])
            origin = np.array([0.0, frac * g["radius_m"], 0.0])
            p, n = _strip(mid, normal, chord=chord, angle=angle, origin=origin)
            points.append(p)
            normals.append(n)
        return np.concatenate(points), np.concatenate(normals)

    def surface_measure(self, spec: DesignSpec) -> np.ndarray:
        _, _, panel = _ring(np.round(_turbine_section(), 6))
        return np.concatenate([panel * self._chord(spec, frac) for frac in self._stations()])

    def field(self, spec: DesignSpec) -> np.ndarray:
        g = spec.geometry
        shape = np.round(_turbine_section(), 6)
        _, phi = self._bem(spec)
        blocks = []
        for index, frac in enumerate(self._stations()):
            alpha_deg = math.degrees(phi[index]) - self._twist(spec, frac) - g["pitch_deg"]
            # the panel method answers attached flow; past 12 deg the section has separated and its Cp is a
            # potential-flow artefact, so the incidence is clamped where the polar behind the BEM already is
            alpha_deg = max(-12.0, min(12.0, alpha_deg))
            result = panel_solve(shape, alpha_deg, n_per_side=N_PER_SIDE, close_te=True)
            blocks.append(result.cp)
        cp = np.concatenate(blocks)
        if cp.shape[0] != self.n_points:
            raise ValueError(f"{self.name}: the section solve returned {cp.shape[0]} points against {self.n_points}")
        return cp[:, None]

    def ood_probes(self) -> list[tuple[str, DesignSpec]]:
        """A 120 m, five-bladed rotor at TSR 12 with almost no taper: past the radius, the twist and the tip-speed ratio
        — and still a rotor the reference can represent, which a probe has to be to mean anything."""
        return [("a 120 m, five-bladed rotor at TSR 12",
                 DesignSpec({"radius_m": 120.0, "root_chord_m": 5.0, "tip_chord_m": 4.0, "twist_root_deg": 0.0,
                             "pitch_deg": 12.0, "blades": 5.0},
                            {"wind_speed_ms": 14.0, "tsr": 12.0}, label="probe:giant"))]


def _turbine_section() -> np.ndarray:
    """The blade's NACA 0015, the section a utility rotor actually carries near mid-span."""
    from pinneapple_design.aero.geometry import naca4

    return naca4("0015")


# ================================================================================================ 4. the Ahmed body
class AhmedBody(FieldFamily):
    """Surface Cp over a **published** OpenFOAM campaign of the Ahmed body.

    Nothing is generated here: the campaign in this repository ran 54 steady RANS cases of the Ahmed body — slant 0 to
    40 deg, ground clearance 30 to 80 mm, 20 to 60 m/s — and stored the surface Cp on 1751 points of one shared mesh.
    The family reads those runs exactly as they were recorded and hands back the split its authors defined, so the
    held-out number means here what it means in the campaign: the shapes were held out before anyone trained on them.

    The surface does not store its normals, and this family says how it gets them: every region of the body (front,
    roof, slant, base, side, underbody) is planar, so its normal is the plane's own — fitted by SVD and oriented by
    where the region sits on the body. That is a property of the geometry, not of the field, and it is the same for
    every run.
    """

    name = "pp_car"
    title = "Ahmed body at Re 7.7e4 to 2.3e5: surface Cp over a published OpenFOAM RANS campaign"
    domain = "aerodynamics / automotive, bluff-body wake (real RANS data)"
    dim = 3
    field_names = ("cp",)
    field_units = ("-",)
    field_scale = (1.0,)
    characteristic_length_m = 1.044                  # the body's length, which is the campaign's non-dimensional scale
    n_points = 1751
    tolerance = 0.14
    tolerance_note = ("decidido em 30/11/2026 sobre o que foi medido, não sobre o que se queria: **0,1335** nos 6 corpos "
                      "de teste dentro do envelope de operação do treino (20,8 a 59,7 m/s, inclinação 0,4 a 33,1°), "
                      "com o agregado ponderado que é a métrica desta família; 0,1304 ± 0,0028 nas três sementes, e "
                      "arredondado para cima em 0,14 para o padrão não ficar colado no valor medido. O padrão "
                      "anterior (0,17, medido em 0,166) descrevia um **defeito de representação**, não o acervo: os "
                      "54 casos da campanha compartilham uma malha, então a nuvem de pontos é idêntica em todos e a "
                      "única coisa que chegava ao modelo era a velocidade. Declarados `geometry_features` "
                      "(inclinação e folga), o erro caiu 35 % com o mesmo dado, a mesma receita e a mesma divisão, e "
                      "os 4 corpos a 60 m/s — que extrapolam e cujo erro é 0,1255 — deixaram de ser tratados como "
                      "corpos desconhecidos")
    equations = EQUATIONS["pp_car"]
    geometry_params = {"slant_deg": (0.0, 40.0), "clearance_mm": (30.0, 80.0)}
    operating_params = {"speed_ms": (20.0, 60.0)}
    # A campanha guardou **uma malha** para os 54 casos: a nuvem de pontos e as features locais são idênticas em todos
    # eles, e o campo é o único lugar onde o corpo diferente aparece. Sem estes dois descritores no condicionamento, o
    # modelo recebia o mesmo corpo 44 vezes e o único sinal que variava era a velocidade — foi o que ele fez com um
    # erro de 0,20 fora da amostra depois de decorar o treino (0,0096). A inclinação e a folga são o corpo, e é a
    # nuvem que não as carrega: :attr:`geometry_features` existe exatamente para isso (ver lpm_pipeline, ClassVar).
    geometry_features = {"slant_deg": (0.0, 40.0), "clearance_mm": (30.0, 80.0)}

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        """A inclinação e a folga do corpo — o que a malha compartilhada não carrega e o campo depende."""
        return {"slant_deg": float(spec.geometry["slant_deg"]), "clearance_mm": float(spec.geometry["clearance_mm"])}

    #: 12,21 h de parede e 84 casos no registro da própria campanha (``results/costs.json``): 523 s por caso, que é o
    #: número que o ponto de equilíbrio tem de usar. ``field()`` aqui lê o campo guardado em disco — 1,5 ms — e essa
    #: leitura não é um solve.
    reference_case_seconds = 523.1
    reference = Reference(
        name="steady 3-D RANS, OpenFOAM simpleFoam with k-omega SST on the Ahmed body half model",
        citation=("Ahmed, Ramm & Faltin (1984), Some salient features of the time-averaged ground vehicle wake, SAE "
                  "840300 (the body and its slant-angle drag curve); PINNeAPPle campaign ahmed_body_e2e in this "
                  "repository (54 runs, L1 mesh with five prism layers, 800 iterations, outputs averaged over 400-800)"),
        assumptions=("steady RANS with a fully turbulent closure: the unsteady wake of a real car is time-averaged, "
                     "not resolved",
                     "half model with a symmetry plane and a moving ground the campaign fixes; the ride height is the "
                     "clearance parameter",
                     "the field is the pressure coefficient on the stored surface; the campaign also reports the drag "
                     "breakdown, which is not part of this field",
                     "the mesh is L1: a grid study is part of the campaign's verification, not of this family"),
        implements="solver",
        provenance="examples/end_to_end/ahmed_body/results/dataset/ahmed_body.npz in this repository",
        licence="cc-by-4.0",
    )

    _CACHE: dict[str, object] = {}

    # -- the campaign ----------------------------------------------------------------------------------------------
    @classmethod
    def _dataset(cls) -> dict[str, object]:
        """The campaign as it was stored, with its own split read off the run groups.

        The stored ``splits`` block in ``ahmed_body.json`` leaves the extrapolation group as ``null``, while the run
        groups in the ``.npz`` carry all 54 cases: the groups are what is read here. The campaign's validation runs join
        the training set — they were never the reported held-out — and its **test** runs stay exactly as its authors
        defined them. The **extrapolation** runs (slant 34-40 deg, past the trained 1.5-33 deg) are not designs of this
        space at all: they are the out-of-distribution probes, and the family uses them as such.
        """
        if cls._CACHE:
            return cls._CACHE                                   # type: ignore[return-value]
        path = (checkout_root(__file__, 1) / "examples" / "end_to_end" / "ahmed_body" / "results"
                / "dataset" / "ahmed_body.npz")
        if not path.is_file():
            raise FileNotFoundError(f"{path} is not there: the Ahmed campaign is what this family is made of")
        stored = np.load(path, allow_pickle=False)
        ids = [str(value) for value in stored["ids"]]
        split_of: dict[str, str] = {}
        for group, split in (("train", "train"), ("val", "train"), ("test", "test")):
            for case in stored[f"{group}__id"]:
                split_of[str(case)] = split
        outside = [str(case) for case in stored["extrapolation__id"]]
        cls._CACHE = {"stored": stored, "ids": ids, "split_of": split_of, "outside": outside,
                      "points": stored["points"], "normals": cls._normals(stored)}
        return cls._CACHE

    def _spec(self, case: str) -> DesignSpec:
        stored = self._dataset()["stored"]
        row = [str(value) for value in stored["ids"]].index(case)
        x = np.asarray(stored["all__X"][row], dtype=float)
        return DesignSpec(geometry={"slant_deg": float(x[0]), "clearance_mm": float(x[1]) * 1000.0},
                          operating={"speed_ms": float(x[2])}, geometry_id=row, label=f"{self.name}:{case}")

    @staticmethod
    def _normals(stored) -> np.ndarray:
        """One outward normal per point, from the plane each region lies on and its place on the body."""
        points = np.asarray(stored["points"], dtype=float)
        normals = np.zeros_like(points)
        # the sign each region's normal has to point: upstream is -x, the base faces +x, the roof +z, the ground -z
        outward = {"front": (-1.0, 0.0, 0.0), "base": (1.0, 0.0, 0.0), "side": (0.0, 1.0, 0.0),
                   "underbody": (0.0, 0.0, -1.0), "roof": (0.0, 0.0, 1.0), "slant": (0.0, 0.0, 1.0)}
        for region, direction in outward.items():
            key = f"region__{region}"
            if key not in stored:
                continue
            mask = np.asarray(stored[key], dtype=bool)
            if not mask.any():
                continue
            block = points[mask]
            normal = np.linalg.svd(block - block.mean(axis=0), full_matrices=False)[2][-1]
            if float(np.dot(normal, direction)) < 0.0:
                normal = -normal
            normals[mask] = normal / np.linalg.norm(normal)
        return normals

    def specs(self) -> list[DesignSpec]:
        """One spec per stored run, with the campaign's own split marker — nothing is drawn here."""
        specs = []
        for case, split in sorted(self._dataset()["split_of"].items()):
            spec = self._spec(case)
            specs.append(DesignSpec(geometry=spec.geometry, operating=spec.operating,
                                    geometry_id=spec.geometry_id, label=spec.label, split=split))
        return specs

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        data = self._dataset()
        return np.asarray(data["points"], dtype=float), np.asarray(data["normals"], dtype=float)

    def field(self, spec: DesignSpec) -> np.ndarray:
        return np.asarray(self._dataset()["stored"]["all__field_cp"][spec.geometry_id], dtype=float)[:, None]

    def validate(self, spec: DesignSpec) -> str:
        cp = self.field(spec)[:, 0]
        if not np.all(np.isfinite(cp)):
            return "the stored surface pressure has non-finite values"
        if cp.min() < -6.0 or cp.max() > 1.5:
            return f"surface Cp spans [{cp.min():.2f}, {cp.max():.2f}], outside what this campaign can produce"
        return ""

    def ood_probes(self) -> list[tuple[str, DesignSpec]]:
        """The campaign's own extrapolation runs: real bodies at 34-40 deg of slant, past the trained range.

        They are the best probes this family could ask for — measured, not invented — and using them here is what
        keeps them out of the dataset instead of pretending they belong to the space.
        """
        return [(f"the campaign's extrapolation run {case}", self._spec(case))
                for case in self._dataset()["outside"]]


# ================================================================================================= 5. the aircraft
class Aircraft(Wing3D):
    """Surface Cp over wing **and tail** of a light aircraft, from the layout's own vortex lattice.

    The wing family (:class:`~pinneapple_neural.lpm_families_3d.Wing3D`) answers the wing alone; a light aircraft is
    asked about the whole layout, and the tail is not a detail — its volume and arm decide the pitching moment and the
    trim, and it flies in the wing's downwash. This family keeps the same reference extended to the tail: one lattice
    over both surfaces, the tail's normals carrying its own incidence, and each surface's section solved at the lift its
    own strips carry. The field is the Cp on the two of them, concatenated.

    What it does not contain: the fuselage (it carries the tail but it is not in the lattice, so its own lift and its
    interference are absent), the propeller slipstream, and compressibility beyond the Prandtl-Glauert rule the wing
    family already states — no shock.
    """

    name = "pp_aircraft"
    title = "Light aircraft layout: wing and tail surface Cp over planform, tail volume and arm"
    domain = "aerodynamics / complete aircraft layout, potential flow with a lifting tail"
    dim = 3
    field_names = ("cp",)
    field_units = ("-",)
    field_scale = (1.0,)
    characteristic_length_m = 1.0
    geometry_params = {"aspect_ratio": (6.0, 11.0), "taper": (0.25, 0.60), "sweep_le_deg": (10.0, 35.0),
                       "htail_volume": (0.50, 0.95), "tail_arm_frac": (0.80, 0.95)}
    operating_params = {"alpha_deg": (-2.0, 6.0), "mach": (0.15, 0.60)}
    tolerance = 0.10
    equations = EQUATIONS["pp_aircraft"]
    reference = Reference(
        name="3-D vortex lattice over wing and horizontal tail, each surface's sections solved by the 2-D Hess-Smith "
             "panel method, Prandtl-Glauert compressibility",
        citation=("Hess & Smith (1967); Katz & Plotkin, Low-Speed Aerodynamics (2001) ch. 12 (vortex lattice and the "
                  "tail's contribution); Prandtl (1927) / Glauert (1928) compressibility rule; Raymer, Aircraft "
                  "Design (1992) ch. 4 (tail volume coefficient)"),
        assumptions=("attached potential flow: no separation, no shock, no boundary layer",
                     "the fuselage is not in the lattice: it carries no lift and its interference on the tail is "
                     "absent", "the tail flies in the wing's downwash through the lattice only — no empirical "
                     "dynamic-pressure loss at the tail",
                     "Prandtl-Glauert is the linearised rule, so the transonic answer is the subsonic one stretched",
                     "rigid aircraft: no aeroelastic twist"),
        implements="solver",
    )

    N_WING = 8
    N_TAIL = 3
    n_points = (N_WING + N_TAIL) * 2 * N_PER_SIDE

    def _stations(self, count: int) -> np.ndarray:
        th = np.linspace(0.0, math.pi, 2 * count + 1)
        centre = 0.5 * (-np.cos(th)[:-1] + -np.cos(th)[1:])[count:]
        return np.abs(centre)

    def _aircraft(self, spec: DesignSpec) -> Airframe:
        g = spec.geometry
        shape = np.array([g[f"cst_{i}"] for i in range(len(_cst_bounds()))])
        return Airframe(wing_area=16.0, aspect_ratio=g["aspect_ratio"], taper=g["taper"], sweep_le=g["sweep_le_deg"],
                        dihedral=0.0, twist=-2.0, incidence=1.5, section=shape, gear=False,
                        htail_volume=g["htail_volume"], tail_arm_frac=g["tail_arm_frac"])

    def _tail_station(self, af: Airframe, frac: float) -> tuple[float, float, float]:
        tail = af.htail()
        chord = tail["root_chord"] * (1.0 - (1.0 - tail["taper"]) * frac)
        x_le = tail["x_qc"] - 0.25 * tail["root_chord"]
        return x_le, chord, 0.5 * af.height          # the tail sits on the fuselage centreline

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        af = self._aircraft(spec)
        shape = np.array([spec.geometry[f"cst_{i}"] for i in range(len(_cst_bounds()))])
        mid, normal, _ = _ring(shape)
        points, normals = [], []
        for frac in self._stations(self.N_WING):
            y = frac * af.span / 2.0
            chord = af.root_chord * (1.0 - (1.0 - af.taper) * frac)
            x_le = af.wing_x + y * math.tan(math.radians(af.sweep_le))
            angle = math.radians(af.incidence + af.twist * frac)
            p, n = _strip(mid, normal, chord=chord, angle=angle, origin=np.array([x_le, y, af.wing_z_root()]))
            points.append(p)
            normals.append(n)
        tail_shape = np.round(_tail_section(), 6)
        mid_t, normal_t, _ = _ring(tail_shape)
        for frac in self._stations(self.N_TAIL):
            y = frac * af.htail()["span"] / 2.0
            x_le, chord, z = self._tail_station(af, frac)
            p, n = _strip(mid_t, normal_t, chord=chord, angle=0.0, origin=np.array([x_le, y, z]))
            points.append(p)
            normals.append(n)
        return np.concatenate(points), np.concatenate(normals)

    def geometry_mesh(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """A pele da asa e a da empenagem, uma grade de estacoes por anel de secao em cada superficie.

        O aviao e duas superficies separadas — asa e empenagem — escritas uma depois da outra na mesma nuvem: cada uma
        e uma grade estacoes x anel, e a costura do perfil fecha dentro de cada bloco. Entre os dois blocos nao ha
        ligacao nenhuma, e nao deve haver: sao corpos distintos.
        """
        from .lpm_meshes import grid_shell, outward

        points, _ = self.points_and_normals(spec)
        ring = 2 * N_PER_SIDE
        blocks = np.concatenate([grid_shell(self.N_WING, ring, wrap=True),
                                 grid_shell(self.N_TAIL, ring, wrap=True, offset=self.N_WING * ring)], axis=0)
        return points, outward(points, blocks)

    def surface_measure(self, spec: DesignSpec) -> np.ndarray:
        af = self._aircraft(spec)
        shape = np.array([spec.geometry[f"cst_{i}"] for i in range(len(_cst_bounds()))])
        _, _, panel = _ring(shape)
        out = []
        for frac in self._stations(self.N_WING):
            out.append(panel * af.root_chord * (1.0 - (1.0 - af.taper) * frac))
        _, _, panel_t = _ring(np.round(_tail_section(), 6))
        for frac in self._stations(self.N_TAIL):
            out.append(panel_t * self._tail_station(af, frac)[1])
        return np.concatenate(out)

    def field(self, spec: DesignSpec) -> np.ndarray:
        from pinneapple_design.aero import vlm

        af = self._aircraft(spec)
        shape = np.array([spec.geometry[f"cst_{i}"] for i in range(len(_cst_bounds()))])
        alpha = math.radians(spec.operating["alpha_deg"])
        beta = _beta(spec.operating["mach"])
        solution = vlm.solve(af, x_ref=0.25 * af.root_chord, nc=4, ns_wing=self.N_WING, ns_tail=self.N_TAIL,
                             tail=True)
        gross = solution.strip_cl(alpha, 0.0)
        wing = [gross[self.N_WING + k] for k in range(self.N_WING)]                 # the right half of the wing
        tail_ = [gross[2 * self.N_WING + self.N_TAIL + k] for k in range(self.N_TAIL)]
        blocks = [_section_cp(shape, float(cl)) for cl in wing]
        blocks += [_section_cp(np.round(_tail_section(), 6), float(cl)) for cl in tail_]
        cp = np.concatenate(blocks) / beta                                          # Prandtl-Glauert, once
        if cp.shape[0] != self.n_points:
            raise ValueError(f"{self.name}: {cp.shape[0]} points against the {self.n_points} the geometry carries")
        return cp[:, None]

    def validate(self, spec: DesignSpec) -> str:
        if spec.operating["mach"] >= 1.0:
            return "Prandtl-Glauert has no meaning at or above M = 1"
        if spec.geometry["htail_volume"] <= 0.0 or spec.geometry["tail_arm_frac"] >= 1.0:
            return "the tail volume has to be positive and the arm inside the fuselage"
        return ""

    def ood_probes(self) -> list[tuple[str, DesignSpec]]:
        """A tailless 40 deg-swept delta at M 0.85: no tail to stabilise it and past the trained Mach."""
        shape = np.round(_tail_section(), 6)
        geometry = {"aspect_ratio": 2.4, "taper": 0.10, "sweep_le_deg": 40.0, "htail_volume": 0.10,
                    "tail_arm_frac": 0.99}
        return [("a tailless 40 deg delta at M 0.85",
                 DesignSpec({**geometry, **{f"cst_{i}": float(v) for i, v in enumerate(shape)}},
                            {"alpha_deg": 14.0, "mach": 0.85}, label="probe:delta"))]


def _cst_bounds():
    from pinneapple_design.aero.geometry import BOUNDS

    return BOUNDS


def _tail_section() -> np.ndarray:
    """The horizontal tail's symmetric NACA 0012."""
    from pinneapple_design.aero.geometry import naca4

    return naca4("0012")

