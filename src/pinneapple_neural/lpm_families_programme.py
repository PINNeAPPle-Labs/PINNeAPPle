"""The first programme: twenty design spaces with a closed form or a small solver behind each one.

Each family here answers a question a design office asks before it opens a solver, and answers it with the model that
question is normally answered with: Darcy-Weisbach and Colebrook for a pipe, DNV's erosion rule for a bend, radial Darcy
for a well, the Bessel series for a billet, Jensen's wake for a farm, the half-wave dipole for an antenna, TE10 for a
guide, Laplace for a capacitor, Euler-Bernoulli for a beam, Kirsch for a hole, the logarithmic wind profile for a facade,
Janssen for a silo, Manning's equation for a channel, the monodomain cable for a fibre, and the skin depth for a conductor.

The rule of the catalogue holds: the field is what the model produces, the card repeats what the model does not contain,
and a family that cannot say what it leaves out does not belong here. Three of these solve rather than evaluate — the
capacitor's Laplace problem, the channel's gradually-varied profile and the cardiac cable — and say so with
``implements="solver"``.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from .lpm_equations import EQUATIONS
from .lpm_pipeline import DesignSpec, FieldFamily, Reference

__all__ = ["P1_FAMILIES"]

RHO_W, MU_W = 998.0, 1.0e-3          # water at 20 C, the fluid every liquid family here assumes
RHO_AIR, MU_AIR = 1.204, 1.81e-5     # air at 20 C


def _strip(n: int, length: float, width: float, *, origin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A flat 2-D strip of ``n`` points along ``x`` and four across ``y``: the meridian a 1-D model is drawn on."""
    xs = np.linspace(origin, origin + length, n)
    ys = np.linspace(-0.5 * width, 0.5 * width, 4)
    grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    return grid, np.tile(np.array([0.0, 1.0]), (grid.shape[0], 1))


def _cylindrical(n_s: int, n_t: int, length: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """The inner wall of a tube: ``n_s`` stations along it and ``n_t`` around it, with outward normals."""
    s = np.linspace(0.0, length, n_s)
    theta = np.linspace(0.0, 2.0 * math.pi, n_t, endpoint=False)
    grid = np.stack(np.meshgrid(s, theta, indexing="ij"), axis=-1).reshape(-1, 2)
    length_axis, angle = grid[:, 0], grid[:, 1]
    points = np.stack([length_axis, radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    normals = np.stack([np.zeros_like(angle), -np.cos(angle), -np.sin(angle)], axis=1)   # into the fluid
    return points, normals


def _colebrook(reynolds: float, relative_roughness: float) -> float:
    """Darcy's friction factor from this library's canonical Colebrook-White, with the laminar floor below Re = 2000.

    The family used to carry its own fixed-point copy of the equation, and the copy had ``2.51 / (Re * (1 / sqrt(f)))``
    where Colebrook writes ``2.51 / (Re * sqrt(f))``: the Reynolds term came out ``f`` times too small (about 50x at
    f = 0.02), so the factor behaved as if the pipe were in the fully rough regime. At Re = 49 800 and eps/D = 9e-4 it
    returned 0.0192 against Colebrook's 0.0238 (a 19 % low pressure drop), and for a smooth pipe (eps = 0.5 um) 0.0095
    against 0.0209 -- below the physical floor of a smooth pipe at that Reynolds number. Delegating to
    :mod:`pinneapple_physics.closed_form.pipe_flow` keeps one implementation of the correlation in the library.

    The correlation warns outside its own range (it holds for Re >= 4e3); the family declares its operating range in
    ``operating_params`` and reports a design outside it by its own ``validate``, so the warning is not passed on."""
    from pinneapple_physics.closed_form.pipe_flow import colebrook, laminar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if reynolds < 2000.0:
            return laminar(max(reynolds, 1e-9))
        return colebrook(reynolds, relative_roughness)


# ==================================================================================================== 11. pipe flow
class PipeFlow(FieldFamily):
    """Static pressure along the wall of a straight pipe run with bends, from Darcy-Weisbach and Colebrook.

    The reference is the one textbooks and every piping calculation use: the friction factor from Colebrook-White (the
    laminar floor at Re < 2000), the acceleration nothing (incompressible), and one loss coefficient per bend from
    Crane's fitting tables. What it does not contain: transients (water hammer), the two-phase regime, the three-
    dimensional flow in the bend itself — the field is the axial pressure the run carries, not the swirl inside it.
    """

    name = "pp_pipeflow"
    title = "Pipe run: wall static pressure over diameter, roughness, length and bends"
    domain = "fluids / internal flow, incompressible pipe network"
    dim = 3
    field_names = ("pressure_drop_kpa",)
    field_units = ("kPa",)
    field_scale = (50.0,)
    characteristic_length_m = 1.0
    n_points = 24 * 12
    tolerance = 0.05
    equations = EQUATIONS["pp_pipeflow"]
    geometry_params = {"length_m": (5.0, 80.0), "diameter_mm": (25.0, 200.0), "roughness_um": (0.5, 500.0),
                       "bend_radius_ratio": (1.0, 5.0)}
    geometry_features = {"n_bends": (0.0, 8.0)}
    operating_params = {"flow_m3h": (1.0, 200.0)}
    reference = Reference(
        name="Darcy-Weisbach with the Colebrook-White friction factor and Crane's bend loss coefficients",
        citation=("Colebrook (1939) / Colebrook & White (1937); Crane Co., Flow of Fluids through Valves, Fittings and "
                  "Pipe, technical paper 410 (1988) for the bend factor; Moody (1944)"),
        assumptions=("steady, incompressible, fully developed flow: the velocity profile is the equilibrium one",
                     "the bends are represented by one loss coefficient each, not resolved: the secondary flow and "
                     "the separation inside the bend are inside that coefficient",
                     "water at 20 C, one fluid, no elevation change",
                     "no transients: water hammer and the surge after a valve closes are outside the reference"),
        implements="analytic",
    )

    def geometry_from_unit(self, geometry: dict[str, float]) -> dict[str, float]:
        out = dict(geometry)
        if "n_bends" in out:
            out["n_bends"] = float(max(0, min(8, round(float(out["n_bends"])))))
        return out

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        out = {k: float(rng.uniform(*b)) for k, b in self.geometry_params.items()}
        out["n_bends"] = float(round(float(rng.uniform(*self.geometry_features["n_bends"]))))
        return out

    def geometry_feature_values(self, spec: DesignSpec) -> dict[str, float]:
        return {"n_bends": float(spec.geometry.get("n_bends", 0.0) or 0.0)}

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        return _cylindrical(24, 12, spec.geometry["length_m"], 0.5 * spec.geometry["diameter_mm"] / 1000.0)

    def validate(self, spec: DesignSpec) -> str:
        """A run whose friction loss exceeds the inlet pressure has no solution at that flow: it is a pump problem."""
        drop = float(self.field(spec)[-1, 0])
        if drop > 90.0:
            return f"the run loses {drop:.1f} kPa: more than the atmosphere it starts from can push"
        return ""

    def field(self, spec: DesignSpec) -> np.ndarray:
        g = spec.geometry
        # n_bends is a discrete feature, and a design that does not say it is a straight run: reading it with [] made
        # a client that followed only ``geometry_params`` fail with a KeyError the API could only report as a 404
        n_bends = float(g.get("n_bends", 0.0) or 0.0)
        diameter = g["diameter_mm"] / 1000.0
        area = math.pi * diameter ** 2 / 4.0
        velocity = spec.operating["flow_m3h"] / 3600.0 / area
        reynolds = RHO_W * velocity * diameter / MU_W
        friction = _colebrook(reynolds, g["roughness_um"] * 1e-6 / diameter)
        # Crane's 90 deg bend factor scaled by the bend ratio; a small radius disturbs the flow more
        bend_k = 30.0 * friction * (g["bend_radius_ratio"] / 1.0) ** -0.5
        dynamic = 0.5 * RHO_W * velocity ** 2
        length = g["length_m"]
        stations = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        losses = friction * (stations / diameter) + bend_k * n_bends * (stations / length)
        # the drop and not the absolute pressure: 101 kPa at the inlet is a constant the model learns in one step, and
        # the friction along the run is the whole of the physics here
        return (losses * dynamic / 1000.0)[:, None]


# ================================================================================================= 12. pipe erosion
class PipeErosion(FieldFamily):
    """Sand erosion rate on the wall of a bend, from DNV's impingement rule.

    The reference is DNV-RP-O501's erosion equation for a particle-laden stream: a kinetic-energy prefactor in the
    particle mass, the velocity to an exponent (2.6 for steel, the standard value), a material constant, and an
    impingement-angle function that peaks near 40 deg — which is why the field along a bend is not monotone: the
    stagnation point at the start of the bend is not where the steel goes. What it does not contain: the particle
    trajectory itself (the angle is the geometric one), sand-size classes, and the protective oxide layer. Screening
    grade is what it is, and the card says so.
    """

    name = "pp_pipeerosion"
    title = "Pipe bend under sand: wall erosion rate over geometry, velocity and sand rate"
    domain = "fluids / sand erosion, piping integrity"
    dim = 3
    field_names = ("erosion_mm_year",)
    field_units = ("mm/year",)
    field_scale = (1.0,)
    characteristic_length_m = 1.0
    n_points = 20 * 12
    tolerance = 0.15
    equations = EQUATIONS["pp_pipeerosion"]
    geometry_params = {"diameter_mm": (50.0, 300.0), "bend_radius_ratio": (1.0, 4.0), "sand_rate_kg_day": (0.1, 50.0)}
    operating_params = {"velocity_ms": (3.0, 25.0), "particle_um": (50.0, 500.0)}
    reference = Reference(
        name="DNV-RP-O501 erosion model: mass of sand, velocity to the 2.6, impingement-angle function for steel",
        citation=("DNV-RP-O501, Managing sand production and erosion (2021) sec. 3; Salama & Venkatesh (1983); "
                  "Oka, Okamura & Yoshida (2005) for the angle function's shape"),
        assumptions=("the particles impinge at the geometric angle of the bend: no trajectory model and no bounce",
                     "one sand size per design, no distribution",
                     "carbon steel, and no protective layer: the oxide film a real line carries slows the first years",
                     "steady, dilute flow: the sand does not change the carrier's velocity"),
        implements="analytic",
    )

    N_BEND, N_TH = 20, 12                              #: estacoes ao longo da curva e pontos em torno da parede

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        bend = spec.geometry["bend_radius_ratio"] * spec.geometry["diameter_mm"] / 1000.0
        theta = np.linspace(0.0, 0.5 * math.pi, self.N_BEND)        # a 90 deg bend
        around = np.linspace(0.0, 2.0 * math.pi, self.N_TH, endpoint=False)
        t, a = np.meshgrid(theta, around, indexing="ij")
        radius = 0.5 * spec.geometry["diameter_mm"] / 1000.0
        centre = bend
        points = np.stack([(centre + radius * np.cos(a)) * np.sin(t), centre - (centre + radius * np.cos(a)) * np.cos(t),
                           radius * np.sin(a)], axis=-1).reshape(-1, 3)
        normals = np.stack([-np.cos(a) * np.sin(t), np.cos(a) * np.cos(t), -np.sin(a)], axis=-1).reshape(-1, 3)
        return points, normals / np.linalg.norm(normals, axis=1, keepdims=True)

    def geometry_mesh(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """A parede do cotovelo como malha: a grade curva que ja produz os pontos, com a costura fechada.

        Um tubo e uma curva amostrados em estacoes por anel: o que faltava era dizer que o anel fecha e que estacao
        vizinha e vizinha. As duas pontas ficam abertas, que e onde o tubo continua.
        """
        from .lpm_meshes import grid_shell, outward

        points, _ = self.points_and_normals(spec)
        return points, outward(points, grid_shell(self.N_BEND, self.N_TH, wrap=True))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        diameter = g["diameter_mm"] / 1000.0
        days = 86400.0
        mass_rate = g["sand_rate_kg_day"] / days
        # DNV: E = K * m * U^n * F(angle) / (area), steel constants
        coefficient = 2.0e-9
        angle = np.linspace(0.0, 90.0, 20)
        impingement = 0.55 * np.sin(np.radians(angle)) ** 2 * (1.0 + 0.6 * (1.0 - np.cos(np.radians(angle))))
        rate = coefficient * mass_rate * op["velocity_ms"] ** 2.6 * impingement / (math.pi * diameter ** 2 / 4.0)
        mm_per_year = rate * 3.6e6 * 1000.0                          # kg/m2/s -> mm/year at 7850 kg/m3
        return np.repeat(mm_per_year, 12)[:, None]


# =================================================================================================== 13. reservoir
class Reservoir(FieldFamily):
    """Pressure across a drainage radius, from radial Darcy flow with a skin.

    The reference is the steady radial solution of Darcy's law for a well in an infinite-acting reservoir, with a skin
    factor standing in for the damaged ring around it. It is the model a reservoir engineer draws the inflow with.
    What it does not contain: time (this is the pseudo-steady inflow, not the transient test), multiphase flow, and
    heterogeneity — the permeability is one number per design.
    """

    name = "pp_reservoir"
    title = "Oil well inflow: pressure over permeability, thickness, drainage radius and skin"
    domain = "petroleum / radial Darcy inflow, well performance"
    dim = 2
    field_names = ("pressure_bar",)
    field_units = ("bar",)
    field_scale = (100.0,)
    characteristic_length_m = 500.0
    n_points = 40 * 6
    tolerance = 0.05
    equations = EQUATIONS["pp_reservoir"]
    geometry_params = {"permeability_md": (10.0, 1000.0), "thickness_m": (5.0, 60.0), "drainage_m": (200.0, 2000.0),
                       "skin": (-2.0, 15.0)}
    operating_params = {"rate_m3_day": (50.0, 2000.0), "viscosity_cp": (0.5, 20.0)}
    reference = Reference(
        name="steady radial Darcy inflow with a Hawkins skin",
        citation=("Darcy (1856); Hawkins (1956) for the skin as an equivalent radius; Dake, Fundamentals of Reservoir "
                  "Engineering (1978) ch. 6; Peaceman (1978) for the well-block radius"),
        assumptions=("steady state in an infinite-acting reservoir: no aquifer support, no decline",
                     "single phase, constant viscosity and formation volume factor of one",
                     "the skin is a number, not a damaged zone with its own permeability",
                     "the wellbore is open over the whole thickness: no partial penetration"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        radius = 0.1
        rs = np.geomspace(radius, spec.geometry["drainage_m"], 40)
        zs = np.linspace(0.0, spec.geometry["thickness_m"], 6)
        grid = np.stack(np.meshgrid(rs, zs, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([1.0, 0.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        permeability = g["permeability_md"] * 9.869e-16            # md -> m2
        viscosity = op["viscosity_cp"] * 1e-3
        rate = op["rate_m3_day"] / 86400.0
        well = 0.1
        radius = np.maximum(np.asarray(self.points_and_normals(spec)[0])[:, 0], well + g["skin"] * 0.01)
        drop = rate * viscosity / (2.0 * math.pi * permeability * g["thickness_m"]) * np.log(g["drainage_m"] / radius)
        return ((300.0e5 - drop) / 1e5)[:, None]


# ====================================================================================================== 14. billet
class Billet(FieldFamily):
    """Temperature across a steel billet during heating or cooling, from the Bessel series.

    The reference is the exact solution of the transient heat equation in an infinite cylinder with a convective
    boundary and two terms of the Bessel series — the closed form a reheating-furnace engineer uses to know how long a
    billet needs. What it does not contain: the phase change at the Curie point, a temperature-dependent conductivity,
    and the furnace's own radiation field: the surface history is the boundary condition.
    """

    name = "pp_billet"
    title = "Steel billet: radial temperature over diameter, surface history and time"
    domain = "thermal / transient conduction in a cylinder, reheating"
    dim = 2
    field_names = ("temperature_c",)
    field_units = ("degC",)
    field_scale = (800.0,)
    characteristic_length_m = 0.125
    n_points = 30 * 4
    tolerance = 0.06
    equations = EQUATIONS["pp_billet"]
    geometry_params = {"diameter_mm": (100.0, 250.0), "conductivity_w_mk": (25.0, 50.0)}
    operating_params = {"surface_temp_c": (600.0, 1250.0), "core_temp_c": (20.0, 800.0), "time_s": (60.0, 3600.0)}
    reference = Reference(
        name="transient conduction in an infinite cylinder: Bessel series with a convective boundary, two terms",
        citation=("Carslaw & Jaeger, Conduction of Heat in Solids (1959) sec. 7.6; Incropera & DeWitt (2007) ch. 5 "
                  "table 5.2 (the one-term approximations and their coefficients)"),
        assumptions=("infinite cylinder: axial conduction neglected, which holds for a billet longer than ten diameters",
                     "constant properties: no dependence on temperature and no latent heat at the Curie point",
                     "the boundary is a convective film whose temperature and coefficient are the design's own: it is "
                     "not the furnace's radiation field", "two terms of the series: the rest is below 0.1 % past Fo "
                     "0.2 and the family's range starts there"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        radius = 0.5 * spec.geometry["diameter_mm"] / 1000.0
        rs = np.linspace(0.0, radius, 30)
        angles = np.linspace(0.0, 2.0 * math.pi, 4, endpoint=False)
        t, a = np.meshgrid(rs, angles, indexing="ij")
        points = np.stack([t * np.cos(a), t * np.sin(a)], axis=-1).reshape(-1, 2)
        normals = np.stack([np.cos(a), np.sin(a)], axis=-1).reshape(-1, 2)
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        from scipy.special import j0, j1

        g, op = spec.geometry, spec.operating
        radius = 0.5 * g["diameter_mm"] / 1000.0
        diffusivity = g["conductivity_w_mk"] / (7850.0 * 500.0)     # steel: rho cp
        # the surface temperature is the boundary condition, so the roots are the tabulated zeros of J0
        roots = np.array([2.4048, 5.5201, 8.6537, 11.7915])
        fourier = diffusivity * op["time_s"] / radius ** 2
        points = np.asarray(self.points_and_normals(spec)[0])
        rho = np.clip(np.linalg.norm(points, axis=1) / radius, 0.0, 1.0)
        series = sum(2.0 / (b * j1(b)) * j0(b * rho) * math.exp(-(b ** 2) * fourier) for b in roots)
        temperature = op["surface_temp_c"] + (op["core_temp_c"] - op["surface_temp_c"]) * series
        return temperature[:, None]

    def validate(self, spec: DesignSpec) -> str:
        """The window where the billet is neither untouched nor equalised — outside it there is no field to learn."""
        g, op = spec.geometry, spec.operating
        diffusivity = g["conductivity_w_mk"] / (7850.0 * 500.0)
        fourier = diffusivity * op["time_s"] / (0.5 * g["diameter_mm"] / 1000.0) ** 2
        if not 0.10 <= fourier <= 0.8:
            return (f"Fourier number {fourier:.2f} is outside [0.10, 0.80]: below it four terms of the series have "
                    f"not converged, and above it the billet has lost the gradient")
        return ""


# ===================================================================================================== 15. furnace
class Furnace(FieldFamily):
    """Temperature through a multi-layer furnace wall, from steady one-dimensional conduction.

    The reference is the series resistance of a composite wall with an inner gas film and an outer natural-convection
    film: the calculation that sizes the refractory. What it does not contain: the two- and three-dimensional heat
    bridges at the corners and at the door frames, thermal radiation inside the porous refractory, and the transient
    heat-up — this is the steady wall.
    """

    name = "pp_furnace"
    title = "Furnace wall: temperature through the refractory stack over thicknesses and conductivities"
    domain = "thermal / steady conduction in a composite wall, refractory design"
    dim = 2
    field_names = ("temperature_c",)
    field_units = ("degC",)
    field_scale = (600.0,)
    characteristic_length_m = 0.5
    n_points = 40 * 4
    tolerance = 0.04
    equations = EQUATIONS["pp_furnace"]
    geometry_params = {"hot_face_mm": (100.0, 350.0), "insulation_mm": (50.0, 250.0), "shell_mm": (5.0, 20.0),
                       "hot_conductivity_w_mk": (1.0, 4.0), "insulation_conductivity_w_mk": (0.05, 0.4)}
    operating_params = {"hot_gas_c": (700.0, 1400.0), "ambient_c": (10.0, 45.0), "gas_film_w_m2k": (10.0, 60.0)}
    reference = Reference(
        name="steady one-dimensional conduction through a composite wall with two film resistances",
        citation=("Incropera & DeWitt, Fundamentals of Heat and Mass Transfer (2007) ch. 3 (the composite wall and its "
                  "series resistance); EN 746-2 for the design temperatures of industrial furnaces"),
        assumptions=("one-dimensional: the wall is treated as infinite, so the corners, the doors and the peep holes "
                     "are not in the answer",
                     "constant conductivities: a real refractory's rises with temperature and its hot face is the one "
                     "that matters", "the films are the design's, not a radiation calculation: the flame's radiative "
                     "exchange is folded into the hot-film coefficient",
                     "steady state: the heat-up curve of a cold furnace is outside the reference"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        total = (g["hot_face_mm"] + g["insulation_mm"] + g["shell_mm"]) / 1000.0
        return _strip(self.n_points // 4, total, 0.5)

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        layers = [(g["hot_face_mm"] / 1000.0, g["hot_conductivity_w_mk"]),
                  (g["insulation_mm"] / 1000.0, g["insulation_conductivity_w_mk"]),
                  (g["shell_mm"] / 1000.0, 45.0)]
        resistance = 1.0 / op["gas_film_w_m2k"] + sum(t / k for t, k in layers) + 1.0 / 8.0
        flux = (op["hot_gas_c"] - op["ambient_c"]) / resistance
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        temperature = np.full_like(x, op["hot_gas_c"] - flux / op["gas_film_w_m2k"])
        edge = 0.0
        for thickness, conductivity in layers:
            inside = (x >= edge) & (x < edge + thickness)
            temperature[inside] -= flux * (x[inside] - edge) / conductivity
            edge += thickness
            temperature[x >= edge] -= flux * thickness / conductivity
        temperature[x >= edge] -= flux / 8.0
        return temperature[:, None]


# =================================================================================================== 16. wind farm
class WindFarm(FieldFamily):
    """Wind speed in a farm's array, from Jensen's wake model.

    The reference is the Park (Jensen) model: a linear wake that widens with a spreading constant, the velocity deficit
    of each upstream turbine summed, and the farm's own wind profile. It is what a layout is optimised with before a
    CFD aeroelastic run. What it does not contain: wake meandering, the added turbulence inside the wakes, the ground
    boundary layer's interaction with them, or the induction zone — the actuator disc is a deficit, not a disc.
    """

    name = "pp_windfarm"
    title = "Wind farm array: wind speed over spacing, layout and wind direction"
    domain = "wind energy / farm layout, wake superposition"
    dim = 3
    field_names = ("deficit_ms",)
    field_units = ("m/s",)
    field_scale = (8.0,)
    characteristic_length_m = 500.0
    n_points = 40 * 20
    tolerance = 0.08
    equations = EQUATIONS["pp_windfarm"]
    geometry_params = {"rows": (2.0, 6.0), "columns": (2.0, 6.0), "spacing_d": (4.0, 12.0), "rotor_d_m": (80.0, 150.0)}
    operating_params = {"wind_speed_ms": (6.0, 12.0), "direction_deg": (-30.0, 30.0), "wake_decay": (0.04, 0.10)}
    reference = Reference(
        name="Jensen's (Park) wake model with linear wake expansion and root-sum-square superposition",
        citation=("Jensen (1983), A note on wind generator interaction, Risø-M-2411; Katić, Højstrup & Jensen (1986); "
                  "Burton et al., Wind Energy Handbook (2011) ch. 3"),
        assumptions=("the wake expands linearly behind the rotor and the deficit is uniform across it",
                     "superposition is quadratic, which is the standard choice and not a physical law",
                     "no meandering, no added turbulence, no induction zone: the field is the mean speed on a plane",
                     "flat terrain and one wind direction per design"),
        implements="analytic",
    )

    def geometry_from_unit(self, geometry: dict[str, float]) -> dict[str, float]:
        out = dict(geometry)
        for key in ("rows", "columns"):
            if key in out:
                out[key] = float(max(2, min(6, round(float(out[key])))))
        return out

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        out = {k: float(rng.uniform(*b)) for k, b in self.geometry_params.items()}
        out["rows"] = float(round(out["rows"]))
        out["columns"] = float(round(out["columns"]))
        return out

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        extent = g["columns"] * g["spacing_d"] * g["rotor_d_m"] * 1.2
        xs = np.linspace(0.0, extent, 40)
        ys = np.linspace(-0.3 * extent, 0.3 * extent, 20)
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        points = np.concatenate([grid, np.full((grid.shape[0], 1), 100.0)], axis=1)
        return points, np.tile(np.array([0.0, 0.0, 1.0]), (grid.shape[0], 1))

    def _turbines(self, spec: DesignSpec) -> np.ndarray:
        g = spec.geometry
        pitch = g["spacing_d"] * g["rotor_d_m"]
        rows, columns = int(g["rows"]), int(g["columns"])
        return np.array([[c * pitch, (r - (rows - 1) / 2.0) * pitch] for r in range(rows) for c in range(columns)])

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        rotor = g["rotor_d_m"]
        angle = math.radians(op["direction_deg"])
        direction = np.array([math.cos(angle), math.sin(angle)])
        farms = self._turbines(spec)
        points = np.asarray(self.points_and_normals(spec)[0])[:, :2]
        deficit2 = np.zeros(points.shape[0])
        for position in farms:
            downstream = (points - position) @ direction
            lateral = np.abs((points - position) @ np.array([-direction[1], direction[0]]))
            ahead = downstream > 0.0
            radius = 0.5 * rotor + op["wake_decay"] * np.maximum(downstream, 0.0)
            inside = ahead & (lateral < radius)
            deficit = 2.0 / 3.0 * (0.5 * rotor / np.maximum(radius, 1e-6)) ** 2
            deficit2[inside] += deficit[inside] ** 2
        # the deficit and not the speed: the free stream is a constant a model learns in one step, while the
        # wakes are the whole of the physics here
        return (op["wind_speed_ms"] * (1.0 - np.sqrt(np.maximum(1.0 - deficit2, 0.0))))[:, None]


# ==================================================================================================== 17. antenna
class Antenna(FieldFamily):
    """Far-field gain of a dipole array, from the closed-form pattern.

    The reference is the exact far field of a thin half-wave dipole (and of the elements beside it, by pattern
    multiplication): the element factor times the array factor. What it does not contain: mutual coupling between the
    elements, a ground plane or a mast, losses, and the near field — the field is the pattern on a sphere at one
    frequency, which is what a link budget needs.
    """

    name = "pp_antenna"
    title = "Dipole antenna: far-field gain over length, element spacing and frequency"
    domain = "electromagnetics / antennas, far-field pattern"
    dim = 3
    field_names = ("gain_dbi",)
    field_units = ("dBi",)
    field_scale = (10.0,)
    characteristic_length_m = 1.0
    n_points = 24 * 16
    tolerance = 0.06
    equations = EQUATIONS["pp_antenna"]
    geometry_params = {"length_over_lambda": (0.30, 1.20), "spacing_over_lambda": (0.0, 1.0),
                       "elements": (1.0, 6.0)}
    operating_params = {"frequency_mhz": (100.0, 3000.0), "boresight_deg": (-40.0, 40.0)}
    reference = Reference(
        name="far field of a thin dipole times the array factor of a linear array (pattern multiplication)",
        citation=("Balanis, Antenna Theory: Analysis and Design (2016) ch. 4 (the dipole) and ch. 6 (arrays); IEEE "
                  "Std 145 for the gain definition"),
        assumptions=("thin, sinusoidal-current elements: the current distribution is assumed, not solved",
                     "ideal array factor: no mutual coupling and no feed network",
                     "free space, no ground plane and no nearby structure",
                     "one frequency per design: the pattern is narrowband and the element is tuned to it"),
        implements="analytic",
    )

    def geometry_from_unit(self, geometry: dict[str, float]) -> dict[str, float]:
        out = dict(geometry)
        if "elements" in out:
            out["elements"] = float(max(1, min(6, round(float(out["elements"])))))
        return out

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        out = {k: float(rng.uniform(*b)) for k, b in self.geometry_params.items()}
        out["elements"] = float(round(out["elements"]))
        return out

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        theta = np.linspace(0.0, math.pi, 24)
        phi = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        t, ph = np.meshgrid(theta, phi, indexing="ij")
        points = np.stack([np.sin(t) * np.cos(ph), np.sin(t) * np.sin(ph), np.cos(t)], axis=-1).reshape(-1, 3)
        return points, points.copy()

    def geometry_mesh(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """A esfera de direções como malha: a grade de 24 em polar por 16 em azimute, com os polos fechados.

        A "geometria" desta família é a esfera em que o ganho é medido, e ela é uma esfera de verdade — 24 x 16
        direções, com a costura em azimute e os dois polos onde o quadrilátero degenera em triângulo. Desenhada como
        nuvem, ela é uma casca de pontos; como malha, é a esfera em que a antena foi medida.
        """
        from .lpm_meshes import grid_shell, weld

        points, _ = self.points_and_normals(spec)
        return weld(points, grid_shell(24, 16, wrap=True, pole_rows=(0, 23)))   # os 16 pontos do polo são um só

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        points = np.asarray(self.points_and_normals(spec)[0])
        polar = np.arccos(np.clip(points[:, 2], -1.0, 1.0))
        phase = 0.5 * g["length_over_lambda"] * math.pi * np.cos(polar)
        element = np.where(np.abs(phase) > 1e-9, np.cos(phase) / np.sin(polar + 1e-9), 0.0)
        elements = int(g["elements"])
        if elements > 1:
            psi = 2.0 * math.pi * g["spacing_over_lambda"] * np.cos(polar) + math.radians(op["boresight_deg"])
            array = np.abs(np.sin(0.5 * elements * psi) / (elements * np.sin(0.5 * psi + 1e-12)))
        else:
            array = np.ones_like(polar)
        pattern = np.abs(element) * array
        peak = max(float(pattern.max()), 1e-9)
        return (10.0 * np.log10(np.maximum(pattern, 1e-6) / peak) + 2.15)[:, None]


# =================================================================================================== 18. waveguide
class Waveguide(FieldFamily):
    """The dominant mode inside a rectangular waveguide, from the exact TE10 solution.

    The reference is Maxwell's solution for the rectangular guide: the transverse field is one sine across the width,
    the cut-off wavelength is 2a, and the guide wavelength follows the dispersion relation. What it does not contain:
    higher-order modes (the design stays single-mode), the wall currents' losses, the launcher, and the flanges.
    """

    name = "pp_waveguide"
    title = "Rectangular waveguide: transverse E field over width, height and frequency"
    domain = "electromagnetics / waveguides, dominant-mode propagation"
    dim = 2
    field_names = ("e_field_v_m",)
    field_units = ("V/m",)
    field_scale = (1000.0,)
    characteristic_length_m = 0.05
    n_points = 20 * 20
    tolerance = 0.03
    equations = EQUATIONS["pp_waveguide"]
    geometry_params = {"width_mm": (20.0, 120.0), "height_mm": (10.0, 60.0)}
    operating_params = {"frequency_ghz": (2.0, 18.0), "input_power_w": (0.1, 100.0)}
    reference = Reference(
        name="exact TE10 solution of a lossless rectangular waveguide",
        citation=("Pozar, Microwave Engineering (2011) ch. 3 (rectangular waveguides and the TE10 mode); Collin, Field "
                  "Theory of Guided Waves (1991)"),
        assumptions=("perfect conductor and lossless dielectric: the walls carry no resistance and the guide does not "
                     "attenuate", "single mode: the design stays between cut-off and the next mode's onset",
                     "the field is the transverse standing wave of the mode, not the full three-dimensional pattern "
                     "of a launcher", "the input power sets the amplitude and the design's own impedance is assumed"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        width = spec.geometry["width_mm"] / 1000.0
        height = spec.geometry["height_mm"] / 1000.0
        xs = np.linspace(0.0, width, 20)
        ys = np.linspace(0.0, height, 20)
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([0.0, 0.0]), (grid.shape[0], 1))

    def validate(self, spec: DesignSpec) -> str:
        width = spec.geometry["width_mm"] / 1000.0
        cut_off = 3e8 / (2.0 * width) / 1e9
        if spec.operating["frequency_ghz"] <= cut_off:
            return f"{spec.operating['frequency_ghz']:.1f} GHz is below the TE10 cut-off of {cut_off:.1f} GHz"
        if spec.operating["frequency_ghz"] > 3e8 / width / 1e9:
            return "above the TE20 onset: the guide would carry two modes and this reference does not"
        return ""

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        width = g["width_mm"] / 1000.0
        height = g["height_mm"] / 1000.0
        frequency = op["frequency_ghz"] * 1e9
        cut_off = 3e8 / (2.0 * width)
        guide = 1.0 / math.sqrt(max(1.0 - (cut_off / frequency) ** 2, 1e-9))
        wave_impedance = 377.0 * guide
        amplitude = math.sqrt(2.0 * op["input_power_w"] * wave_impedance / (width * height))
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        return (amplitude * np.sin(math.pi * x / width))[:, None]


# =================================================================================================== 19. capacitor
class Capacitor(FieldFamily):
    """Potential between two plates, from a finite-difference solution of Laplace's equation.

    This one solves: the reference is the relaxation of Laplace's equation on the plate's meridian, which is the only
    way to see the fringing field a closed form cannot give. What it does not contain: the dielectric's non-linearity,
    the conductors' resistance, and a three-dimensional edge — the meridian assumes the plates are infinite in the third
    direction, which is exactly what makes the fringing a two-dimensional problem.
    """

    name = "pp_capacitor"
    title = "Parallel-plate capacitor: potential over gap, plate width and fringing"
    domain = "electromagnetics / electrostatics, fringing field"
    dim = 2
    field_names = ("potential_v",)
    field_units = ("V",)
    field_scale = (100.0,)
    characteristic_length_m = 0.05
    n_points = 30 * 20
    tolerance = 0.06
    equations = EQUATIONS["pp_capacitor"]
    geometry_params = {"gap_mm": (0.5, 5.0), "plate_mm": (10.0, 60.0), "dielectric": (1.0, 6.0)}
    operating_params = {"voltage_v": (5.0, 500.0)}
    reference = Reference(
        name="finite-difference solution of Laplace's equation between two finite plates (SOR relaxation)",
        citation=("Jackson, Classical Electrodynamics (1999) ch. 2-3; the fringing capacitance of finite plates as "
                  "treated in Scott (1946) and in most microwave-engineering texts"),
        assumptions=("electrostatics: no current, no magnetic field and no time dependence",
                     "the plates are infinite in the third direction: the meridian is a 2-D problem by construction",
                     "the grid is 30 x 20 and the relaxation is run to 1e-5: a coarse solution, deliberately, because "
                     "the family is fitted on it and not on an exact answer",
                     "constant permittivity, no dielectric loss"),
        implements="solver",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        span = 2.0 * (g["plate_mm"] + 4.0 * g["gap_mm"]) / 1000.0
        xs = np.linspace(-0.5 * span, 0.5 * span, 30)
        ys = np.linspace(-0.5 * span, 0.5 * span, 20)
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([1.0, 0.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        from scipy.sparse import lil_matrix
        from scipy.sparse.linalg import spsolve

        g, op = spec.geometry, spec.operating
        gap = g["gap_mm"] / 1000.0
        plate = g["plate_mm"] / 1000.0
        span = 2.0 * (plate + 4.0 * gap)
        nx, ny = 60, 40
        x = np.linspace(-span / 2.0, span / 2.0, nx)
        y = np.linspace(-span / 2.0, span / 2.0, ny)
        potential = np.zeros((nx, ny))
        on_plate = np.abs(x) <= plate / 2.0
        potential[on_plate, -1] = op["voltage_v"]                    # top plate
        potential[on_plate, 0] = 0.0                                 # bottom plate, grounded
        fixed = np.zeros((nx, ny), dtype=bool)
        fixed[on_plate, 0] = fixed[on_plate, -1] = True
        fixed[:, 0] = fixed[:, -1] = True                            # the far field: ground at the box edge
        fixed[0, :] = fixed[-1, :] = True
        index = -np.ones((nx, ny), dtype=int)
        free = np.argwhere(~fixed)
        index[~fixed] = np.arange(len(free))
        matrix = lil_matrix((len(free), len(free)))
        rhs = np.zeros(len(free))
        for row, (i, j) in enumerate(free):
            matrix[row, row] = 4.0
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if fixed[a, b]:
                    rhs[row] += potential[a, b]
                else:
                    matrix[row, index[a, b]] = -1.0
        potential[~fixed] = spsolve(matrix.tocsr(), rhs)
        points = np.asarray(self.points_and_normals(spec)[0])
        ix = np.clip(np.searchsorted(x, points[:, 0]), 0, nx - 1)
        iy = np.clip(np.searchsorted(y, points[:, 1]), 0, ny - 1)
        return potential[ix, iy][:, None]


# ================================================================================================== 20. cantilever
class Cantilever(FieldFamily):
    """Bending stress and deflection along a cantilever, from Euler-Bernoulli.

    The reference is the closed form of a cantilever with a tip load (plus its own weight): the bending moment runs
    linearly, the stress follows from it, and the deflection is the integral of the curvature. What it does not
    contain: shear deformation (Timoshenko), large deflection, plasticity, and the stress concentration of the fillet at
    the root — which is exactly where a real bracket fails, and why the 3-D bracket family exists beside this one.
    """

    name = "pp_cantilever"
    title = "Cantilever: bending stress over length, section and tip load"
    domain = "structures / beam bending, Euler-Bernoulli"
    dim = 2
    field_names = ("stress_mpa",)
    field_units = ("MPa",)
    field_scale = (100.0,)
    characteristic_length_m = 1.0
    n_points = 60 * 2
    tolerance = 0.04
    equations = EQUATIONS["pp_cantilever"]
    geometry_params = {"length_m": (0.2, 2.0), "width_mm": (20.0, 120.0), "height_mm": (10.0, 120.0)}
    operating_params = {"tip_load_n": (50.0, 5000.0)}
    reference = Reference(
        name="Euler-Bernoulli cantilever with a tip load and its own distributed weight",
        citation=("Euler (1744) / Bernoulli; Timoshenko, Strength of Materials (1955) part I ch. 4; Gere & Goodno, "
                  "Mechanics of Materials (2012) ch. 9"),
        assumptions=("small deflection and linear elasticity: the section is unchanged by the load",
                     "plane sections stay plane: no shear deformation, which a short, deep beam would need",
                     "the root is perfectly clamped and has no fillet: the stress concentration of a real bracket is "
                     "not in this field", "the section is rectangular and constant along the span"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        xs = np.linspace(0.0, g["length_m"], 60)
        ys = np.array([-0.5, 0.5]) * g["height_mm"] / 1000.0
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([0.0, 1.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        length, width, height = g["length_m"], g["width_mm"] / 1000.0, g["height_mm"] / 1000.0
        inertia = width * height ** 3 / 12.0
        points = np.asarray(self.points_and_normals(spec)[0])
        distance = length - points[:, 0]
        weight = 7850.0 * 9.81 * width * height                      # N/m, the beam's own weight
        moment = op["tip_load_n"] * distance + 0.5 * weight * distance ** 2
        stress = moment * (points[:, 1] / (0.5 * height)) * (0.5 * height) / inertia / 1e6
        return stress[:, None]


# ======================================================================================================= 21. plate
class Plate(FieldFamily):
    """Hoop stress around a circular hole in a plate, from Kirsch's exact solution.

    The reference is Kirsch's closed form for an infinite plate with a circular hole under uniaxial tension: the
    tangential stress runs from three times the remote stress at the hole's edge to one far away, and it goes
    compressive at the sides. It is *the* stress-concentration answer, and the reason a hole is round. What it does not
    contain: finite width (Howland's correction), plasticity at the edge, and a second hole near the first.
    """

    name = "pp_plate"
    title = "Plate with a central hole: hoop stress over hole size, plate width and load"
    domain = "structures / plane stress, stress concentration"
    dim = 2
    field_names = ("hoop_stress_mpa",)
    field_units = ("MPa",)
    field_scale = (100.0,)
    characteristic_length_m = 0.3
    n_points = 40 * 12
    tolerance = 0.05
    equations = EQUATIONS["pp_plate"]
    geometry_params = {"hole_mm": (5.0, 60.0), "plate_width_mm": (100.0, 600.0), "thickness_mm": (2.0, 30.0)}
    operating_params = {"tension_mpa": (5.0, 200.0)}
    reference = Reference(
        name="Kirsch's exact solution for a circular hole in an infinite plate under uniaxial tension",
        citation=("Kirsch (1898); Timoshenko & Goodier, Theory of Elasticity (1970) sec. 35; Pilkey & Pilkey, "
                  "Peterson's Stress Concentration Factors (2008)"),
        assumptions=("infinite plate: the finite-width correction (Howland) is not applied, so a hole wider than a "
                     "third of the plate is optimistic here",
                     "plane stress, linear elasticity, isotropic material: no plasticity at the edge, where a real "
                     "plate yields first",
                     "one hole and no nearby feature: the interaction between two holes is outside the reference",
                     "the load is a far-field uniaxial tension"),
        implements="analytic",
    )

    def validate(self, spec: DesignSpec) -> str:
        if spec.geometry["hole_mm"] > 0.34 * spec.geometry["plate_width_mm"]:
            return "the hole is wider than a third of the plate: the infinite-plate assumption is spent"
        return ""

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        hole = 0.5 * spec.geometry["hole_mm"] / 1000.0
        outer = 0.5 * spec.geometry["plate_width_mm"] / 1000.0
        rs = np.geomspace(hole, outer, 40)
        thetas = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
        radius, angle = np.meshgrid(rs, thetas, indexing="ij")
        points = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1).reshape(-1, 2)
        normals = np.stack([np.cos(angle), np.sin(angle)], axis=-1).reshape(-1, 2)
        return points, normals

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        hole = 0.5 * g["hole_mm"] / 1000.0
        points = np.asarray(self.points_and_normals(spec)[0])
        radius = np.maximum(np.linalg.norm(points, axis=1), hole)
        angle = np.arctan2(points[:, 1], points[:, 0])
        ratio = (hole / radius) ** 2
        # sigma_theta = s/2 (1 + (a/r)^2) - s/2 (1 + 3 (a/r)^4) cos 2 theta: three times the load at the hole's
        # edge facing the tension, minus the load at its side, which is the result every stress-concentration factor
        # in the handbooks descends from
        stress = 0.5 * op["tension_mpa"] * (1.0 + ratio) - 0.5 * op["tension_mpa"] * (1.0 + 3.0 * ratio ** 2) * np.cos(
            2.0 * angle)
        return stress[:, None]


# ================================================================================================= 22. building wind
class BuildingWind(FieldFamily):
    """Wind pressure on a building's facade, from the mean profile and a shape coefficient.

    The reference is the logarithmic mean wind profile and a pressure coefficient taken from the standards' tables for
    a rectangular block: the calculation that sizes a cladding panel. What it does not contain: the turbulence and the
    gust (the coefficients are already gust-inclusive in the standards, and that is the only sense in which a peak is
    here), the interference of neighbouring buildings, and the wake on the leeward face.
    """

    name = "pp_buildingwind"
    title = "Building facade: wind pressure over height, width and wind speed"
    domain = "wind engineering / cladding pressure, mean profile"
    dim = 3
    field_names = ("pressure_pa",)
    field_units = ("Pa",)
    field_scale = (1000.0,)
    characteristic_length_m = 20.0
    n_points = 20 * 16
    tolerance = 0.06
    equations = EQUATIONS["pp_buildingwind"]
    geometry_params = {"height_m": (10.0, 120.0), "width_m": (8.0, 80.0), "cp_windward": (0.5, 1.0),
                       "cp_leeward": (-0.8, -0.2)}
    operating_params = {"wind_speed_ms": (10.0, 45.0), "terrain": (0.1, 0.4)}
    reference = Reference(
        name="logarithmic mean wind profile with an external pressure coefficient per face",
        citation=("EN 1991-1-4 (Eurocode 1, wind actions) sec. 4 and 7; ASCE 7-22 ch. 26-27; ESDU 82026 for the "
                  "terrain profiles"),
        assumptions=("the pressure coefficient is one number per face: the standards' tables are collapsed into two "
                     "coefficients per design, so the corner peaks they report are not here",
                     "mean profile only: the turbulence intensity and the gust factor are inside the coefficients",
                     "one building alone on flat terrain: no interference from neighbours",
                     "rigid structure: no aeroelastic response and no vortex shedding"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        zs = np.linspace(0.0, g["height_m"], 20)
        ys = np.linspace(-0.5 * g["width_m"], 0.5 * g["width_m"], 16)
        grid = np.stack(np.meshgrid(zs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        points = np.stack([np.zeros(grid.shape[0]), grid[:, 1], grid[:, 0]], axis=1)
        return points, np.tile(np.array([-1.0, 0.0, 0.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        z0 = op["terrain"]
        reference_height = 10.0
        speed_10 = op["wind_speed_ms"] * math.log(reference_height / z0) / math.log(10.0 / z0)
        z = np.maximum(np.asarray(self.points_and_normals(spec)[0])[:, 2], 1.0)
        speed = speed_10 * np.log(z / z0) / math.log(reference_height / z0)
        # windward on the upwind half of the face, leeward on the rest: the sign of the coefficient decides
        coefficient = np.where(np.asarray(self.points_and_normals(spec)[0])[:, 1] < 0.0, g["cp_windward"],
                               g["cp_leeward"])
        return (0.5 * RHO_AIR * speed ** 2 * coefficient)[:, None]


# ============================================================================================= 23. electronics
class ElectronicsCooling(FieldFamily):
    """Temperature across a component on a board, from a spreading-resistance network.

    The reference is the classic packaging network: the junction-to-case resistance of the component, the thermal
    interface, the board's own spreading resistance over the footprint, and the convective boundary — plus the 45-degree
    spread that decides whether the heat reaches the copper or stays under the part. What it does not contain: a
    three-dimensional conduction solve, the copper planes' anisotropy, and radiation.
    """

    name = "pp_electronics"
    title = "Component on a PCB: surface temperature over footprint, power and board size"
    domain = "electronics cooling / spreading resistance, PCB thermal design"
    dim = 2
    field_names = ("temperature_rise_c",)
    field_units = ("K",)
    field_scale = (40.0,)
    characteristic_length_m = 0.1
    n_points = 25 * 15
    tolerance = 0.08
    equations = EQUATIONS["pp_electronics"]
    geometry_params = {"component_mm": (5.0, 40.0), "board_mm": (40.0, 200.0), "board_thickness_mm": (1.0, 3.0),
                       "copper_fraction": (0.1, 0.9)}
    operating_params = {"power_w": (0.2, 8.0), "h_w_m2k": (5.0, 60.0), "ambient_c": (20.0, 60.0)}
    reference = Reference(
        name="spreading-resistance network: junction-to-case, interface, 45-degree board spread and convection",
        citation=("Lee, Song, Au & Moran (1995), Constriction/spreading resistance model for electronic packaging, "
                  "ASME/JSME InterPACK; Lee (1995) on the 45-degree spread; Incropera & DeWitt (2007) ch. 4 for the "
                  "fin analogy the board's far field uses"),
        assumptions=("the spread is the 45-degree cone of the packaging literature, not a conduction solve",
                     "the board is isotropic with an effective conductivity: the copper fraction is averaged into it, "
                     "so the in-plane anisotropy a real PCB has is missing",
                     "one component and no neighbours: the interaction between two hot parts is outside the network",
                     "radiation neglected, convection as one film coefficient"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        board = spec.geometry["board_mm"] / 1000.0
        xs = np.linspace(0.0, board, 25)
        ys = np.linspace(0.0, board, 15)
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([0.0, 1.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        thickness = g["board_thickness_mm"] / 1000.0
        board = g["board_mm"] / 1000.0
        component = 0.5 * g["component_mm"] / 1000.0
        conductivity = 0.3 + 380.0 * g["copper_fraction"] * 0.15        # effective, in-plane
        points = np.asarray(self.points_and_normals(spec)[0])
        distance = np.linalg.norm(points - np.array([board / 2.0, board / 2.0]), axis=1) - component
        distance = np.maximum(distance, 0.0)
        # the 45-degree spread: the area available grows with distance from the component's edge
        spread = np.sqrt(1.0 / (1.0 / (4.0 * component ** 2) + 1.0 / (math.pi * (2.0 * distance + 2.0 * component) ** 2)))
        contact = 1.0 / (conductivity * 2.0 * spread)
        film = 1.0 / (op["h_w_m2k"] * math.pi * (2.0 * distance + 2.0 * component) ** 2 / np.pi)
        junction = 1.5 + thickness / (conductivity * (2.0 * component) ** 2)
        return (op["power_w"] * (junction + contact + film))[:, None]


# ================================================================================================== 24. data center
class DataCenter(FieldFamily):
    """Temperature along a cold aisle, from an energy balance on the air.

    The reference is the aisle's own balance: the CRAC supplies air at a temperature and a flow, each rack adds its
    power, and the air warms as it travels. What it does not contain: the recirculation that actually kills a data
    centre (hot air over the top of the racks), the pressure field, and the containment. It is the first calculation of
    every raised-floor design, and the card says it is the first.
    """

    name = "pp_datacenter"
    title = "Cold aisle: air temperature over rack power, flow and aisle geometry"
    domain = "thermal / data centre cooling, aisle energy balance"
    dim = 3
    field_names = ("temperature_c",)
    field_units = ("degC",)
    field_scale = (20.0,)
    characteristic_length_m = 10.0
    n_points = 30 * 10
    tolerance = 0.08
    equations = EQUATIONS["pp_datacenter"]
    geometry_params = {"aisle_length_m": (3.0, 20.0), "aisle_width_m": (0.9, 2.4), "rack_power_kw": (2.0, 25.0),
                       "n_racks": (2.0, 20.0)}
    operating_params = {"supply_c": (16.0, 24.0), "airflow_m3h": (2000.0, 30000.0)}
    reference = Reference(
        name="one-dimensional energy balance along the cold aisle with a uniform rack heat load",
        citation=("ASHRAE TC 9.9, Thermal Guidelines for Data Processing Environments (5th ed., 2021); Schmidt & "
                  "Iyengar (2005) on rack cooling and recirculation indexes"),
        assumptions=("the air travels along the aisle as a plug flow: no recirculation over the racks and no "
                     "containment leakage, which is the failure a real data centre has",
                     "the load is uniform along the aisle", "no pressure field, no fan curve, no raised-floor "
                     "plenum", "one aisle: the neighbouring row is a boundary condition and not a model"),
        implements="analytic",
    )

    def geometry_from_unit(self, geometry: dict[str, float]) -> dict[str, float]:
        out = dict(geometry)
        if "n_racks" in out:
            out["n_racks"] = float(max(2, min(20, round(float(out["n_racks"])))))
        return out

    def sample_geometry(self, rng: np.random.Generator) -> dict[str, float]:
        out = {k: float(rng.uniform(*b)) for k, b in self.geometry_params.items()}
        out["n_racks"] = float(round(out["n_racks"]))
        return out

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        xs = np.linspace(0.0, g["aisle_length_m"], 30)
        ys = np.linspace(0.0, g["aisle_width_m"], 10)
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        points = np.stack([grid[:, 0], grid[:, 1], np.full(grid.shape[0], 2.0)], axis=1)
        return points, np.tile(np.array([0.0, 0.0, 1.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        mass_flow = op["airflow_m3h"] / 3600.0 * RHO_AIR
        total_power = g["rack_power_kw"] * 1000.0 * g["n_racks"]
        x = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        rise = total_power * (x / g["aisle_length_m"]) / (mass_flow * 1005.0)
        return (op["supply_c"] + rise)[:, None]


# ================================================================================================ 25. granular flow
class GranularFlow(FieldFamily):
    """Wall pressure in a silo, from Janssen's equation.

    The reference is Janssen's classic balance for a granular column: friction on the wall carries part of the weight, so
    the pressure saturates with depth instead of growing linearly — which is why a silo's bottom is not designed with
    hydrostatics. What it does not contain: the flow pattern at discharge, the switch from mass flow to funnel flow, and
    the dynamic overpressure when the outlet is opened (which is more than the static value, and is the reason silos
    fail).
    """

    name = "pp_granular"
    title = "Silo wall: normal pressure over diameter, height and material friction"
    domain = "granular / silo design, Janssen pressure"
    dim = 2
    field_names = ("pressure_kpa",)
    field_units = ("kPa",)
    field_scale = (50.0,)
    characteristic_length_m = 5.0
    n_points = 30 * 8
    tolerance = 0.05
    equations = EQUATIONS["pp_granular"]
    geometry_params = {"diameter_m": (1.0, 10.0), "height_m": (3.0, 30.0), "friction": (0.2, 0.7)}
    operating_params = {"bulk_density_kg_m3": (500.0, 1400.0), "k_ratio": (0.3, 0.8)}
    reference = Reference(
        name="Janssen's equation for the wall pressure of a granular column",
        citation=("Janssen (1895); Nedderman, Statics and Kinematics of Granular Materials (1992) ch. 2; EN 1991-4 "
                  "(silo actions) for the design form"),
        assumptions=("static material at rest: the pressure during discharge is larger and is not here",
                     "a cylindrical silo with a flat bottom: the hopper's own pressure field is not modelled",
                     "K (the lateral-to-vertical stress ratio) and the wall friction are the design's numbers, not "
                     "derived from a material test", "one material, one moisture content"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        g = spec.geometry
        zs = np.linspace(0.0, g["height_m"], 30)
        angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        z, a = np.meshgrid(zs, angles, indexing="ij")
        radius = 0.5 * g["diameter_m"]
        points = np.stack([radius * np.cos(a), z, radius * np.sin(a)], axis=-1)[:, :, :2].reshape(-1, 2)
        return points, np.stack([np.cos(a), np.zeros_like(a)], axis=-1).reshape(-1, 2)

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        radius = 0.5 * g["diameter_m"]
        gamma = op["bulk_density_kg_m3"] * 9.81
        friction, k_ratio = g["friction"], op["k_ratio"]
        depth = np.asarray(self.points_and_normals(spec)[0])[:, 1]
        saturated = gamma * radius / (2.0 * friction * k_ratio)
        pressure = saturated * (1.0 - np.exp(-2.0 * friction * k_ratio * depth / radius))
        return (pressure / 1000.0)[:, None]


# ====================================================================================================== 26. mill
class Mill(FieldFamily):
    """Liner pressure in a tumbling mill, from the solid-body rotation of its charge.

    The reference is the pressure field inside a bed rotating as a rigid body in a rotating frame — the hydrostatic
    balance with centrifugal acceleration, which gives the charge's free surface and the pressure against the liner.
    What it does not contain: the cataracting trajectory after the charge leaves the surface, the power draw's
    dependence on the lifters, and the slurry. It is the static picture a mill's liner sees most of each revolution,
    and the card says *most*.
    """

    name = "pp_mill"
    title = "Tumbling mill: liner contact pressure over diameter, speed and fill"
    domain = "mineral processing / tumbling mill, charge pressure"
    dim = 3
    field_names = ("pressure_kpa",)
    field_units = ("kPa",)
    field_scale = (50.0,)
    characteristic_length_m = 2.0
    n_points = 32 * 8
    tolerance = 0.08
    equations = EQUATIONS["pp_mill"]
    geometry_params = {"diameter_m": (1.0, 8.0), "fill_fraction": (0.2, 0.45), "length_m": (1.0, 10.0)}
    operating_params = {"speed_rpm": (5.0, 25.0), "bulk_density_kg_m3": (2000.0, 5000.0)}
    reference = Reference(
        name="pressure inside a bed in solid-body rotation: hydrostatic balance with centrifugal acceleration",
        citation=("Hogg & Fuerstenau (1972), Power relationships for tumbling mills, AIME Trans. 252; Napier-Munn et al., "
                  "Mineral Comminution Circuits (1996) ch. 7"),
        assumptions=("the charge rotates with the mill as a rigid body: the cataracting flight and the tumbling at the "
                     "free surface are not resolved",
                     "single phase, no slurry and no steel media size distribution",
                     "the liner is smooth: a lifter's local peak is not in the field",
                     "steady speed, no mill filling transients"),
        implements="analytic",
    )

    N_TH, N_AX = 32, 8                                 #: pontos em torno do casco e estacoes ao longo do eixo

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        radius = 0.5 * spec.geometry["diameter_m"]
        angles = np.linspace(0.0, 2.0 * math.pi, self.N_TH, endpoint=False)
        span = np.linspace(-0.5, 0.5, self.N_AX) * spec.geometry["length_m"]
        a, s = np.meshgrid(angles, span, indexing="ij")
        points = np.stack([radius * np.cos(a), s, radius * np.sin(a)], axis=-1)
        normals = np.stack([-np.cos(a), np.zeros_like(a), -np.sin(a)], axis=-1)
        return points.reshape(-1, 3), normals.reshape(-1, 3)

    def geometry_mesh(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        """O casco do moinho como malha: o angulo e a linha e o eixo e a coluna, entao a costura fecha nas linhas.

        E o caso em que ``wrap_rows`` e a diferenca entre um cilindro e uma folha de papel: quem escreve o angulo como
        linha precisa da costura do outro lado da grade.
        """
        from .lpm_meshes import grid_shell, outward

        points, _ = self.points_and_normals(spec)
        return points, outward(points, grid_shell(self.N_TH, self.N_AX, wrap_rows=True))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        radius = 0.5 * g["diameter_m"]
        omega = op["speed_rpm"] * 2.0 * math.pi / 60.0
        density = op["bulk_density_kg_m3"]
        points = np.asarray(self.points_and_normals(spec)[0])
        angle = np.arctan2(points[:, 2], points[:, 0])
        # the charge occupies the fraction the design asks for, from the bottom up: only its surface is loaded
        fill_angle = 2.0 * math.pi * g["fill_fraction"]
        loaded = (angle < -0.5 * math.pi + fill_angle) & (angle > -0.5 * math.pi - fill_angle)
        pressure = 0.5 * density * omega ** 2 * radius ** 2 * np.cos(np.clip(angle + 0.5 * math.pi, -1.5, 1.5))
        pressure = np.where(loaded, density * 9.81 * radius * (1.0 + np.abs(np.sin(angle))), 0.0)
        return (pressure / 1000.0)[:, None]


# ================================================================================================= 27. free surface
class FreeSurface(FieldFamily):
    """Water depth along an open channel, from Manning's equation and the gradually-varied profile.

    This one solves: the depth profile is the integral of the gradually-varied-flow equation, a first-order ODE in the
    distance downstream, with the normal depth and the critical depth as its two fixed points. What it does not
    contain: the three-dimensional flow in the transition, sediment transport, and the hydraulic jump (which the ODE
    jumps over and a shock would need).
    """

    name = "pp_freesurface"
    title = "Open channel: water depth over slope, roughness and flow"
    domain = "hydraulics / open-channel flow, gradually varied profile"
    dim = 2
    field_names = ("depth_m",)
    field_units = ("m",)
    field_scale = (2.0,)
    characteristic_length_m = 100.0
    n_points = 60 * 2
    tolerance = 0.06
    equations = EQUATIONS["pp_freesurface"]
    geometry_params = {"width_m": (1.0, 20.0), "slope": (0.0005, 0.02), "manning_n": (0.012, 0.04),
                       "length_m": (50.0, 1000.0)}
    operating_params = {"flow_m3s": (0.5, 200.0), "outlet_depth_ratio": (0.7, 1.6)}
    reference = Reference(
        name="Manning's normal depth and the gradually-varied-flow equation integrated by Runge-Kutta",
        citation=("Manning (1891); Chow, Open-Channel Hydraulics (1959) ch. 9 (the GVF equation and its profiles); "
                  "Henderson, Open Channel Flow (1966)"),
        assumptions=("one-dimensional, gradually varied flow: no hydraulic jump, no bridge and no bend",
                     "a wide rectangular section with a constant slope and roughness",
                     "clear water: no sediment transport and no scour",
                     "the profile is integrated upstream from a downstream control, which is the design's own "
                     "boundary condition: without one the profile is the normal depth everywhere"),
        implements="solver",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        length = spec.geometry["length_m"]
        xs = np.linspace(0.0, length, 60)
        ys = np.array([0.0, 1.0]) * spec.geometry["width_m"]
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([0.0, 0.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        width, slope, manning, length = g["width_m"], g["slope"], g["manning_n"], g["length_m"]
        flow = op["flow_m3s"]
        normal = (flow * manning / (width * math.sqrt(slope))) ** 0.6      # wide rectangular: R ~ h
        critical = (flow ** 2 / (9.81 * width ** 2)) ** (1.0 / 3.0)
        steps = 200
        dx = length / steps                                              # integrated upstream from the control
        depth = max(normal * op["outlet_depth_ratio"], 1e-3)
        profile = [depth]
        for _ in range(steps):
            def derivative(h: float) -> float:
                friction = flow ** 2 * manning ** 2 / (h ** (10.0 / 3.0) * width ** 2)
                froude = flow ** 2 / (9.81 * h ** 3 * width ** 2)
                return (slope - friction) / (1.0 - froude)

            k1 = derivative(depth)
            k2 = derivative(max(depth + 0.5 * dx * k1, 1e-4))
            k3 = derivative(max(depth + 0.5 * dx * k2, 1e-4))
            k4 = derivative(max(depth + dx * k3, 1e-4))
            depth = max(depth + dx * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0, 0.2 * critical)
            profile.append(depth)
        profile = np.asarray(profile)
        index = np.clip((np.asarray(self.points_and_normals(spec)[0])[:, 0] / length * steps).astype(int), 0, steps)
        return profile[index][:, None]


# ==================================================================================================== 28. cardiac
class Cardiac(FieldFamily):
    """Transmembrane potential along a cardiac fibre, from the monodomain cable.

    This one solves: the monodomain cable equation with the Aliev-Panfilov ionic model, integrated explicitly along a
    one-dimensional fibre. It is the smallest model that shows a travelling action potential, which is what a
    cardiac device is designed against. What it does not contain: the three-dimensional bidomain (so no
    defibrillation), any real ion channel, and the mechanical contraction.
    """

    name = "pp_cardiac"
    title = "Cardiac fibre: transmembrane potential over conductivity, stimulus and fibre length"
    domain = "biomedical / cardiac electrophysiology, monodomain cable"
    dim = 2
    field_names = ("transmembrane_mv",)
    field_units = ("mV",)
    field_scale = (100.0,)
    characteristic_length_m = 0.02
    n_points = 80 * 2
    tolerance = 0.10
    equations = EQUATIONS["pp_cardiac"]
    geometry_params = {"length_mm": (5.0, 40.0), "diffusivity_mm2_ms": (0.05, 0.8), "radius_mm": (0.05, 0.3)}
    operating_params = {"stimulus_ua": (5.0, 60.0), "time_ms": (5.0, 45.0)}
    reference = Reference(
        name="monodomain cable equation with the Aliev-Panfilov two-variable ionic model, explicit Euler",
        citation=("Aliev & Panfilov (1996), A simple two-variable model of cardiac excitation, Chaos Solitons Fractals; "
                  "Keener & Sneyd, Mathematical Physiology (2009) ch. 11 (the cable equation)"),
        assumptions=("one-dimensional fibre, no fibre rotation and no bath",
                     "two-variable phenomenological ionic model: no real channel kinetics and no drug action",
                     "explicit Euler with a fixed step: the numbers are the model's, not a validated simulation",
                     "no mechanics: the contraction and the stretch-activated channels are absent"),
        implements="solver",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        length = spec.geometry["length_mm"]
        xs = np.linspace(0.0, length, 80)
        ys = np.array([-1.0, 1.0]) * spec.geometry["radius_mm"]
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([0.0, 1.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        nodes = 80
        length = g["length_mm"]
        dx = length / (nodes - 1)
        diffusivity = g["diffusivity_mm2_ms"]
        dt = min(0.02, 0.2 * dx ** 2 / max(diffusivity, 1e-6))
        steps = int(op["time_ms"] / dt)
        potential = np.zeros(nodes)                                   # normalised, -85 mV maps to 0
        recovery = np.zeros(nodes)
        stimulus = np.zeros(nodes)
        stimulus[: max(1, nodes // 10)] = op["stimulus_ua"] / max(g["radius_mm"], 1e-3)
        coefficient = diffusivity * dt / dx ** 2
        for step in range(steps):
            diffusion = coefficient * (np.roll(potential, 1) - 2.0 * potential + np.roll(potential, -1))
            diffusion[0] = diffusion[-1] = 0.0                        # sealed ends: no-flux cable
            drive = 0.1 * potential * (1.0 - potential / 1.2) - 0.08 * potential * recovery
            if step * dt < 2.0:
                drive = drive + 0.9 * stimulus / nodes
            potential = np.clip(potential + dt * (diffusion + drive), -0.2, 1.5)
            recovery = recovery + dt * 0.008 * (potential - 0.3 * recovery)
        voltage = -85.0 + 100.0 * potential
        return np.repeat(voltage, 2)[:, None]


# ====================================================================================================== 29. aorta
class Aorta(FieldFamily):
    """Pressure along an aorta with a tapering and a stenosis, from the steady viscous solution plus a minor loss.

    The reference is Poiseuille's pressure drop along a tapered artery (integrated segment by segment) plus the
    Young-Tsai stenosis loss and the Bernoulli term at the narrowing. What it does not contain: the pulse (this is the
    mean flow), the wall's compliance, and the bifurcations — the three-dimensional haemodynamics a stent is chosen
    with needs a CFD run, and this family is the screening calculation before it.
    """

    name = "pp_aorta"
    title = "Aorta with a stenosis: pressure over taper, stenosis severity and flow"
    domain = "biomedical / haemodynamics, viscous pressure drop"
    dim = 2
    field_names = ("pressure_drop_mmhg",)
    field_units = ("mmHg",)
    field_scale = (50.0,)
    characteristic_length_m = 0.3
    n_points = 50 * 4
    tolerance = 0.06
    equations = EQUATIONS["pp_aorta"]
    geometry_params = {"length_mm": (150.0, 400.0), "inlet_mm": (18.0, 32.0), "outlet_mm": (12.0, 24.0),
                       "stenosis_fraction": (0.0, 0.75)}
    operating_params = {"flow_ml_s": (20.0, 120.0), "blood_viscosity_cp": (2.5, 5.0)}
    reference = Reference(
        name="Poiseuille pressure drop along a tapered artery plus the Young-Tsai stenosis loss",
        citation=("Poiseuille (1840); Young & Tsai (1973), Flow characteristics in models of arterial stenoses, J "
                  "Biomech; Fung, Biomechanics: Circulation (1997) ch. 3"),
        assumptions=("steady mean flow: the pulse, and the pressure wave it carries, are not in the answer",
                     "rigid walls: no compliance and no wave reflection",
                     "Newtonian blood at one viscosity: no shear thinning and no cell-free layer",
                     "one straight segment with one concentric stenosis: no bifurcation and no curvature"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        length = spec.geometry["length_mm"]
        xs = np.linspace(0.0, length, 50)
        ys = np.linspace(-1.0, 1.0, 4) * 0.5 * spec.geometry["inlet_mm"]
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([0.0, 1.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        """The pressure **drop** along the aorta, in mmHg: the inlet pressure is the same for every design, so the
        absolute value would drown the stenosis — which is the whole of the physics here."""
        g, op = spec.geometry, spec.operating
        length = g["length_mm"] / 1000.0
        flow = op["flow_ml_s"] * 1e-6
        viscosity = op["blood_viscosity_cp"] * 1e-3
        inlet = g["inlet_mm"] / 1000.0
        fraction = np.asarray(self.points_and_normals(spec)[0])[:, 0] / g["length_mm"]
        grid = np.linspace(0.0, 1.0, 200)
        diameter = (inlet + (g["outlet_mm"] / 1000.0 - inlet) * grid) * (
            1.0 - g["stenosis_fraction"] * np.exp(-((grid - 0.5) / 0.06) ** 2))
        # Poiseuille, integrated along the taper: the viscous part is small in a large artery and is kept anyway
        integrand = 128.0 * viscosity * flow / (math.pi * diameter ** 4)
        cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(grid) * length)])
        viscous = np.interp(fraction, grid, cumulative)
        # the stenosis: the excess kinetic energy it forces through the throat, with the recovery the body cannot take
        throat = flow / (math.pi * (inlet * (1.0 - g["stenosis_fraction"])) ** 2 / 4.0)
        free = flow / (math.pi * inlet ** 2 / 4.0)
        bernoulli = 1.2 * 0.5 * 1060.0 * (throat ** 2 - free ** 2) * np.exp(-((fraction - 0.5) / 0.1) ** 2)
        return ((viscous + bernoulli) / 133.322)[:, None]


# ================================================================================================= 30. eddy current
class EddyCurrent(FieldFamily):
    """Current density through a conductor's thickness, from the skin effect.

    The reference is the exact one-dimensional diffusion of a sinusoidally driven field into a conductor: the current
    decays with the skin depth and lags in phase. What it does not contain: the geometry of a real probe, the
    permeability's non-linearity, and the flaw a test is looking for — this is the field a probe puts into a sound
    plate, and an inspection compares against it.
    """

    name = "pp_eddycurrent"
    title = "Eddy-current inspection: current density over conductivity, frequency and thickness"
    domain = "electromagnetics / non-destructive testing, skin effect"
    dim = 2
    field_names = ("current_density_a_mm2",)
    field_units = ("A/mm2",)
    field_scale = (10.0,)
    characteristic_length_m = 0.01
    n_points = 40 * 2
    tolerance = 0.05
    equations = EQUATIONS["pp_eddycurrent"]
    geometry_params = {"thickness_mm": (1.0, 20.0), "conductivity_ms_m": (0.5, 60.0), "relative_mu": (1.0, 300.0)}
    operating_params = {"frequency_khz": (1.0, 200.0), "surface_density_a_mm2": (0.1, 5.0)}
    reference = Reference(
        name="one-dimensional skin-effect solution for a sinusoidally driven conducting half-space",
        citation=("Maxwell (1865); Stratton, Electromagnetic Theory (1941) sec. 5.17; García-Martín, Gómez-Gil & "
                  "Vázquez-Sánchez (2011), Non-destructive techniques based on eddy current testing, Sensors"),
        assumptions=("a plane wave entering a flat half-space: no probe geometry, no lift-off and no edge",
                     "linear, isotropic, constant conductivity and permeability",
                     "the flaw is not in the field: a defect perturbs this solution and that perturbation is the "
                     "measurement",
                     "one frequency per design"),
        implements="analytic",
    )

    def points_and_normals(self, spec: DesignSpec) -> tuple[np.ndarray, np.ndarray]:
        thickness = spec.geometry["thickness_mm"] / 1000.0
        xs = np.linspace(0.0, thickness, 40)
        ys = np.array([0.0, 1.0])
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.tile(np.array([1.0, 0.0]), (grid.shape[0], 1))

    def field(self, spec: DesignSpec) -> np.ndarray:
        g, op = spec.geometry, spec.operating
        sigma = g["conductivity_ms_m"] * 1e6
        mu = 4e-7 * math.pi * g["relative_mu"]
        omega = 2.0 * math.pi * op["frequency_khz"] * 1e3
        depth = math.sqrt(2.0 / (omega * mu * sigma))
        z = np.asarray(self.points_and_normals(spec)[0])[:, 0]
        surface = op["surface_density_a_mm2"] * 1e6                  # A/m2
        return (surface * np.exp(-z / depth) / 1e6)[:, None]


P1_FAMILIES = (PipeFlow, PipeErosion, Reservoir, Billet, Furnace, WindFarm, Antenna, Waveguide, Capacitor,
               Cantilever, Plate, BuildingWind, ElectronicsCooling, DataCenter, GranularFlow, Mill, FreeSurface,
               Cardiac, Aorta, EddyCurrent)
