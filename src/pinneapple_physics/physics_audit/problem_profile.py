"""Model profiles read from the case instead of written by hand.

A :class:`~.assumptions.ModelProfile` needs four things: the equations a model solves, the assumptions those
equations rest on, the mechanisms the model represents and the envelope it was trained over. Almost all of it is
already a fact of the problem the model was built for, so it is read here rather than typed again:

=============================  ============================================================================
what                           read from
=============================  ============================================================================
equations                      the case's equation family: an explicit ``preset`` name, else the problem's own
                               name, else its PDE kind, looked up in :data:`CASE_EQUATIONS` -> a key of
                               :data:`~.knowledge.EQUATIONS`
assumptions                    that ``EQUATIONS`` entry (the library's own catalogue, with its thresholds), plus
                               the case-level assumptions its :class:`CaseEquation` declares
mechanisms                     the ``represents`` side of the same entry
envelope                       the parameter ranges of the training set (:meth:`~.assumptions.Envelope.from_samples`)
features (for the audit)       the problem's numeric parameters, plus the dimensionless numbers
                               :func:`~.regime.regime_features` derives from its velocity, length, material and
                               property scales
=============================  ============================================================================

Every derived number records the rule that produced it (``profile_features`` returns them with their provenance), so
the audit can say *why* ``Re`` is 6e4 here instead of guessing. Nothing is invented: a case whose equation family the
knowledge base does not cover gets no equations and a note saying so, never a plausible-looking guess.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .assumptions import Envelope, ModelProfile
from .knowledge import EQUATIONS

__all__ = ["CaseEquation", "CASE_EQUATIONS", "case_equation", "case_family", "profile_features", "profile_from_problem",
           "profile_from_run", "TRAINING_KNOBS", "PARAMETER_SCALES"]

#: Run parameters that are training knobs, not physics: they never enter a training envelope (a model is not
#: "valid for learning rates between 1e-4 and 1e-3"). Used by :func:`profile_from_run`.
TRAINING_KNOBS = ("seed", "epochs", "n_epochs", "steps", "n_steps", "lr", "learning_rate", "batch_size", "n_layers",
                  "hidden", "hidden_dim", "width", "n_col", "n_ic", "n_bc", "n_points", "iters", "max_iters",
                  "n_samples", "n_train", "n_test", "n_val", "device", "dtype", "n_jobs", "workers", "optimizer",
                  "scheduler", "patience", "log_every", "save_every", "n_modes", "n_iter")

#: Parameter names that stand for a physical scale, per kind of scale. A name is only read for the families where it
#: means what it says: ``nu`` is a kinematic viscosity in a fluid and a Poisson ratio in a solid, and ``k`` is a
#: conductivity in a heat case but a wavenumber in Helmholtz.
PARAMETER_SCALES: dict[str, tuple[str, ...]] = {
    "velocity": ("U", "u", "velocity", "u_mean", "U_mean", "umean", "U_inf", "u_inf", "V", "inlet_velocity", "v_inlet"),
    "length": ("L", "length", "D", "diameter", "H", "height", "chord", "R", "radius"),
    "nu": ("nu", "kinematic_viscosity"),
    "mu": ("mu", "dynamic_viscosity"),
    "rho": ("rho", "density"),
    "diffusivity": ("alpha", "alpha_T", "diffusivity"),
    "sound_speed": ("c", "sound_speed"),
    "temperature": ("T", "T_ref", "T_inf", "T_ambient"),
    "h_conv": ("h", "h_conv", "htc"),
    "conductivity": ("k", "k_thermal", "conductivity"),
    "mean_free_path": ("mean_free_path", "lmbda"),
    "beta": ("beta", "beta_T"),
    "dT": ("dT", "delta_T"),
}


@dataclass(frozen=True)
class CaseEquation:
    """The equation family of a kind of case, and where both the mapping and its assumptions come from.

    ``equation`` is a key of :data:`~.knowledge.EQUATIONS` (so its assumptions are that table's), or ``None`` when
    the knowledge base has no entry for the case -- never a stand-in that would look like knowledge.
    """
    equation: str | None
    source: str
    extra_assumptions: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if self.equation is not None and self.equation not in EQUATIONS:
            raise KeyError(f"{self.equation!r} is not an entry of EQUATIONS; known: {sorted(EQUATIONS)}")

    def describe(self) -> str:
        if self.equation is None:
            return f"no equation family in the knowledge base ({self.source})"
        return f"{self.equation} ({self.source})"


CASE_EQUATIONS: dict[str, CaseEquation] = {}


def _case(keys: Sequence[str], equation: str | None, source: str, extra: Sequence[str] = (),
          note: str = "") -> None:
    for k in keys:
        CASE_EQUATIONS[k] = CaseEquation(equation, source, tuple(extra), note)


# --------------------------------------------------------------------------------------- the mapping table
# Keys are a preset name, a problem name or a PDE kind (lower case). The source of every entry is the place in the
# library where the case's equation is defined -- no textbook is quoted for something a file already says.
_case(("burgers", "burgers_1d", "burgers_1d_default"), "advection-diffusion",
      "pinneapple_physics/pde_environment/presets/academics.py (burgers_1d): u_t + u u_x = nu u_xx, the 1-D "
      "advection-diffusion equation", ("advection_dominated",),
      "the advection-dominated assumption is declared because the preset's default nu = 0.01 over |u| <= 1 and "
      "x in [-1, 1] puts it at Pe ~ 200; raise nu and the audit reports the assumption violated instead")

_case(("heat_equation", "heat_equation_steady", "heat_equation_transient", "heat_equation_steady_anisotropic",
       "heat_equation_steady_multilayer", "steady_heat_conduction_3d", "transient_heat_3d", "heat_1d", "heat"),
      "heat equation (constant k)",
      "pinneapple_physics/pde_environment/presets (family heat_equation*): rho cp T_t = div(k grad T) with k a "
      "constant parameter (an anisotropic or multilayer preset gives k as a tensor/stack, still constant in T)",
      (), "a case with k(T) (the steam_pipe_insulation preset) is not mapped here: the constant-k entry would lie")

_case(("poisson", "poisson_2d", "laplace", "laplace_2d", "darcy", "darcy_pressure_only_3d"), "pure diffusion",
      "pinneapple_physics/pde_environment/presets/academics.py: -div(grad u) = f (Poisson) and div(grad u) = 0 "
      "(Laplace) are the steady diffusion equation of the library's catalogue")

_case(("navier_stokes_incompressible", "navier_stokes", "incompressible_navier_stokes_rotating_frame",
       "ns_incompressible_2d", "ns_incompressible_2d_default"), "incompressible Navier-Stokes",
      "pinneapple_physics/pde_environment/presets/cfd.py (ns_incompressible_2d): rho(u_t + u.grad u) = -grad p + "
      "mu lap u with div(u) = 0")

_case(("compressible_euler_axisymmetric",), "compressible Navier-Stokes / Euler",
      "pinneapple_physics/pde_environment/presets (compressible_euler_axisymmetric): the compressible Euler "
      "equations in axisymmetric form")

_case(("linear_elasticity", "linear_elasticity_plane_stress", "linear_elasticity_plane_strain",
       "linear_elasticity_3d", "linear_elasticity_3d_industry", "axisymmetric_linear_elasticity",
       "axisymmetric_linear_elasticity_torsion", "plane_stress_2d", "plane_strain_2d", "von_mises_2d",
       "thermoelasticity_2d", "thick_walled_cylinder_lame"), "linear elasticity",
      "pinneapple_physics/pde_environment/presets/solid_mechanics.py: div(sigma) + f = 0 with sigma = C:epsilon, "
      "the small-strain Hooke model the presets give E, nu, lambda and mu for")

_case(("reaction_diffusion", "reaction_diffusion_2d"), None,
      "pinneapple_physics/pde_environment/presets (reaction_diffusion_2d) is a two-field Gray-Scott system; the "
      "knowledge base's EQUATIONS table has no reaction-diffusion entry and inventing one here would be a guess")

_case(("helmholtz", "helmholtz_acoustics_3d", "wave_equation", "wave_ultrasound_3d", "maxwell_tm_frequency",
       "magnetostatics_az", "eddy_current_az"), None,
      "the electromagnetic and acoustic presets (pinneapple_physics/pde_environment/presets/electromagnetics.py, "
      "industry.py) are in no EQUATIONS entry: the knowledge base covers fluids, heat and solids only")

# -- industrial presets (pinneapple_presets): the equation each one says it solves ---------------------------------
_case(("water_distribution_network", "pipe_network"), "Colebrook-White correlation",
      "pinneapple_presets/cases/pipe_network.py: 'perda de carga Hazen-Williams ... ou Darcy-Weisbach com Colebrook'")
_case(("water_hammer_valve_closure", "water_hammer"), "Colebrook-White correlation",
      "pinneapple_presets/cases/water_hammer.py: 'f = colebrook(Re, e/D)' for the steady friction factor",
      note="the transient (Korteweg wave speed, method of characteristics) part of this preset is not an equation "
           "family in EQUATIONS: the profile describes its correlation only")
_case(("airfoil_section_re4e6", "airfoil"), "RANS with eddy viscosity",
      "pinneapple_presets/cases/airfoil.py: 'RANS k-omega SST (OpenFOAM) ... paineis de Hess-Smith (invisivido)'")
_case(("bolted_joint_preload", "contact"), "linear elasticity",
      "pinneapple_presets/cases/contact.py: a hexahedral CalculiX deck with the plates as linear elastic solids",
      note="the contact constraint itself is not in EQUATIONS: it is a mechanism the entry does not represent")
_case(("steam_pipe_insulation", "insulation"), None,
      "pinneapple_presets/cases/insulation.py states 'conducao radial com lambda(T)': the conductivity varies with "
      "temperature, so the catalogue's heat equation with constant k does not describe it and no entry is claimed")
_case(("pump_npsh_cavitation", "shell_tube_cooler", "plate_fin_heatsink_forced", "power_pcb_junction",
       "pressure_vessel_asme", "steel_footbridge_pedestrian", "spm_servo_motor", "ipm_traction_motor",
       "eddy_current_skin_inspection"), None,
      "these presets answer with engineering correlations or standards (ASME VIII, Kern/Gnielinski, Teertstra, "
      "machine standards) that EQUATIONS does not contain")


def _norm(name: Any) -> str:
    s = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    return s[:-8] if s.endswith("_default") else s


def case_equation(problem: Any = None, *, preset: str | None = None) -> CaseEquation | None:
    """The equation family of a case: an explicit ``preset`` first, then the problem's name, then its PDE kind.

    ``problem`` is duck-typed (``PhysicalProblem`` works as it is): ``name``, ``pde.kind``. Returns ``None`` when
    nothing in the library says which equation family the case belongs to -- callers report that, never fill it in.

    An ``EQUATIONS`` entry's own name is accepted as a key too (``case_equation(preset="linear elasticity")``), so a
    caller who knows the equation can name it directly and still gets that entry's assumptions.
    """
    keys: list[str] = []
    if preset:
        keys.append(_norm(preset))
    if problem is not None:
        keys.append(_norm(getattr(problem, "name", "")))
        pde = getattr(problem, "pde", None)
        keys.append(_norm(getattr(pde, "kind", "")))
    for k in keys:
        if k and k in CASE_EQUATIONS:
            return CASE_EQUATIONS[k]
    by_equation = {_norm(name): name for name in EQUATIONS}
    for k in keys:
        if k in by_equation:
            return CaseEquation(by_equation[k], f"named directly: the EQUATIONS entry {by_equation[k]!r}")
    return None


_FAMILIES = {
    "fluid": ("navier_stokes", "euler"),
    "solid": ("elasticity", "von_mises", "thermoelasticity", "lame"),
    "heat": ("heat", "thermal"),
    "scalar_transport": ("burgers", "advection"),
    "potential": ("poisson", "laplace", "darcy"),
}


def case_family(problem: Any = None, case: CaseEquation | None = None) -> str:
    """``"fluid"``, ``"solid"``, ``"heat"``, ``"scalar_transport"``, ``"potential"`` or ``""`` (unknown).

    The PDE kind decides first (it is what the solver compiles); the mapping is the fallback, for a problem that
    carries a preset name but no PDE.
    """
    kind = _norm(getattr(getattr(problem, "pde", None), "kind", ""))
    for family, words in _FAMILIES.items():
        if any(w in kind for w in words):
            return family
    eq = (case.equation or "") if case is not None else ""
    if eq in ("incompressible Navier-Stokes", "RANS with eddy viscosity", "compressible Navier-Stokes / Euler",
              "Boussinesq natural convection", "Hagen-Poiseuille / laminar correlations",
              "smooth-pipe friction correlations (Blasius, Prandtl-Karman)", "Colebrook-White correlation",
              "Stokes equations"):
        return "fluid"
    if eq in ("linear elasticity", "nonlinear elasticity / plasticity"):
        return "solid"
    if eq in ("heat equation (constant k)", "lumped thermal model"):
        return "heat"
    if eq in ("advection-diffusion", "pure diffusion"):
        return "scalar_transport"
    return ""


# --------------------------------------------------------------------------------------- features
def _parameters(problem: Any) -> dict[str, float]:
    """Numeric parameter values by name: the PDE's own parameters first, the problem's parameters over them (a
    parameter with a value is the authoritative one; a parameter without a value is not a scale)."""
    out: dict[str, float] = {}
    for name, v in (getattr(getattr(problem, "pde", None), "params", None) or {}).items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if math.isfinite(float(v)):
            out[str(name)] = float(v)
    for name, p in (getattr(problem, "parameters", None) or {}).items():
        v = getattr(p, "value", p)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if math.isfinite(float(v)):
            out[str(name)] = float(v)
    return out


def _named(parameters: Mapping[str, float], scale: str, family: str) -> tuple[float, str] | None:
    """The first named scale of ``scale`` kind that this family may use, with where it came from."""
    uses = {
        "nu": ("fluid", "scalar_transport"),
        "mu": ("fluid",),
        "rho": ("fluid",),
        "diffusivity": ("fluid", "heat", "scalar_transport"),
        "conductivity": ("heat",),
        "h_conv": ("heat",),
        "sound_speed": ("fluid",),
        "mean_free_path": ("fluid",),
        "beta": ("fluid", "heat"),
        "dT": ("fluid", "heat"),
    }.get(scale)
    if uses is not None and family not in uses:
        return None
    for n in PARAMETER_SCALES[scale]:
        if n in parameters:
            return float(parameters[n]), f"parameter {n}"
    return None


def _velocity(problem: Any, parameters: Mapping[str, float], family: str) -> tuple[float, str] | None:
    hit = _named(parameters, "velocity", family)
    if hit is not None:
        return hit
    if family == "scalar_transport":        # a scalar field whose advecting velocity is the field itself
        for f in ("u", "v", "U", "c"):
            rng = (getattr(problem, "field_ranges", None) or {}).get(f)
            if rng:
                return max(abs(float(rng[0])), abs(float(rng[1]))), (
                    f"max |{f}| of the field range {tuple(rng)}: the case gives no velocity parameter")
    return None


def _length(problem: Any, parameters: Mapping[str, float], family: str) -> tuple[float, str] | None:
    hit = _named(parameters, "length", family)
    if hit is not None:
        return hit
    for c, bounds in (getattr(problem, "domain_bounds", None) or {}).items():
        if _norm(c) in ("t", "time"):
            continue
        lo, hi = (float(x) for x in bounds)
        if hi > lo:
            return hi - lo, f"span of coordinate {c} in {tuple(bounds)}: the case gives no length parameter"
    return None


def profile_features(problem: Any, *, extra: Mapping[str, float] | None = None,
                     preset: str | None = None) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """The features the assumption audit reads for this case, and where each one came from.

    The problem's numeric parameters are features under their own names (so an envelope over training parameters is
    checked against the case's values), and the dimensionless numbers come from
    :func:`~.regime.regime_features` with the scales the case provides. Each derived number carries the rule that
    produced it, so "Re = 6e4" is always answerable with "because U = 2 m/s, D = 0.05 m, nu = 1.7e-6 m2/s".
    """
    from .regime import regime_features

    case = case_equation(problem, preset=preset)
    family = case_family(problem, case)
    params = _parameters(problem)

    vel = _velocity(problem, params, family) if family else None
    leng = _length(problem, params, family) if family else None
    nu = _named(params, "nu", family)
    mu, rho = _named(params, "mu", family), _named(params, "rho", family)
    diff = _named(params, "diffusivity", family)
    sound, temp = _named(params, "sound_speed", family), _named(params, "temperature", family)
    mfp = _named(params, "mean_free_path", family)
    beta, dT = _named(params, "beta", family), _named(params, "dT", family)
    h, k = _named(params, "h_conv", family), _named(params, "conductivity", family)

    #: what regime_features is given, with where each scale came from (its rule text is built from this)
    given: dict[str, tuple[float, str]] = {}
    if vel and leng:
        given["velocity"], given["length"] = vel, leng
    if family == "scalar_transport":
        if nu:                                         # in an advection-diffusion case nu is the diffusivity
            given["diffusivity"] = nu
    else:
        if nu:
            given["nu"] = nu
        if diff and family in ("fluid", "heat"):
            given["alpha"] = diff                      # regime_features reads Pe and Pr from alpha
    if sound and vel:
        given["sound_speed"] = sound
    if temp and vel:
        given["T"] = temp
    if beta and dT:
        given["beta"], given["dT"] = beta, dT
    if h and k and leng:
        given["h"], given["k"] = h, k
    if mfp and leng:
        given["mean_free_path"] = mfp
    inputs = {k2: v[0] for k2, v in given.items()}
    if "nu" not in inputs and mu and rho and vel and leng:
        inputs["nu"] = mu[0] / rho[0]                  # regime_features' reynolds() takes rho/mu only as nu
        given["nu"] = (inputs["nu"], f"{mu[1]} / {rho[1]}")
    computed = regime_features(**inputs) if inputs else {}
    if family == "scalar_transport":
        computed.pop("Fr", None)                       # a non-dimensional scalar problem has no gravity scale
    rule = "regime_features with " + (", ".join(f"{k2} from {v[1]}" for k2, v in given.items()) or "no scale")
    features: dict[str, float] = {}
    derived: dict[str, dict[str, Any]] = {}
    for name, value in computed.items():
        features[name] = float(value)
        derived[name] = {"value": float(value), "rule": rule}
    for name, value in params.items():             # an explicit parameter is a fact, a derivation is a rule
        if name in features and features[name] != value:
            derived[name] = {"value": value, "rule": f"parameter of the problem (it overrides the {features[name]:.4g} "
                                                    f"regime_features derived from the other parameters)"}
        else:
            derived.setdefault(name, {"value": value, "rule": "parameter of the problem"})
        features[name] = value
    for name, value in (extra or {}).items():
        features[name] = float(value)
        derived[name] = {"value": float(value), "rule": "given by the caller"}
    eps_d = params.get("eps_d", params.get("roughness_rel"))
    if eps_d and "Re" in features and "eps_plus" not in features:
        from .regime import roughness_reynolds
        features["eps_plus"] = value = roughness_reynolds(features["Re"], float(eps_d))
        derived["eps_plus"] = {"value": value, "rule": f"eps+ = Re (eps/D) sqrt(f/8) with eps/D = {float(eps_d):g} "
                                                       "and f from the Haaland estimate"}
    return features, derived


def _envelope(training_params: Any) -> Envelope | None:
    """The training envelope: :meth:`Envelope.from_samples` over the training parameters, or given ranges."""
    if not training_params:
        return None
    if isinstance(training_params, Mapping):         # {"nu": (0.005, 0.02)}: a sweep space
        ranges: dict[str, tuple[float, float]] = {}
        for k, v in training_params.items():
            if isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                ranges[str(k)] = (float(v[0]), float(v[1]))
            else:
                raise ValueError(f"training_params[{k!r}] must be a (lo, hi) pair, got {v!r}")
        return Envelope(ranges) if ranges else None
    rows = [dict(r) for r in training_params]
    keys: set[str] = set()
    for r in rows:
        keys |= set(r)
    for r in rows:                                   # Envelope.from_samples reads every feature in every sample
        missing = sorted(keys - set(r))
        if missing:
            raise ValueError(f"the training samples do not all carry {missing}: an envelope over features that some "
                             "samples do not have would compare the case against a made-up range")
    return Envelope.from_samples(rows)


def profile_from_problem(problem: Any, *, training_params: Any = None, preset: str | None = None,
                         family: str = "", name: str | None = None, cost: float | None = None,
                         envelope: Envelope | None = None, equations: Sequence[str] | None = None) -> ModelProfile:
    """The :class:`ModelProfile` of a model built for ``problem``, read from the problem itself.

    ``training_params`` is the training set -- a sequence of parameter dicts (one per case, as a sweep records them)
    or ``{"name": (lo, hi)}`` ranges -- and becomes the envelope through
    :meth:`~.assumptions.Envelope.from_samples`. ``preset`` names the case explicitly when the problem's own name and
    PDE kind do not identify it. ``equations`` overrides the mapped family for a model whose equations are known to
    differ from the case's (a surrogate predicting a coefficient, for instance).
    """
    case = case_equation(problem, preset=preset)
    eqs = tuple(equations) if equations is not None else ((case.equation,) if case and case.equation else ())
    assumptions: list[str] = []
    mechanisms: list[str] = []
    for eq in eqs:
        if eq not in EQUATIONS:
            raise KeyError(f"{eq!r} is not an entry of EQUATIONS; known: {sorted(EQUATIONS)}")
        for a in EQUATIONS[eq][0]:
            if a not in assumptions:
                assumptions.append(a)
        for m in EQUATIONS[eq][1]:
            if m not in mechanisms:
                mechanisms.append(m)
    if case is not None:
        for a in case.extra_assumptions:
            if a not in assumptions:
                assumptions.append(a)
    notes = []
    if case is not None:
        notes.append(case.describe())
        if case.note:
            notes.append(case.note)
    else:
        notes.append("no equation family could be mapped: pass preset= for a case the knowledge base knows")
    return ModelProfile(name=name or getattr(problem, "name", "") or "model", family=family, equations=eqs,
                        assumptions=tuple(assumptions), mechanisms=tuple(mechanisms),
                        envelope=envelope if envelope is not None else _envelope(training_params), cost=cost,
                        notes="; ".join(notes))


# --------------------------------------------------------------------------------------- from a lab run
def _physical_params(params: Mapping[str, Any]) -> dict[str, float]:
    """The run's parameters that describe the physics (not the training knobs, not strings, not NaN)."""
    out: dict[str, float] = {}
    for k, v in (params or {}).items():
        if str(k) in TRAINING_KNOBS or isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if math.isfinite(float(v)):
            out[str(k)] = float(v)
    return out


def _record(run: Any, store: Any) -> dict[str, Any]:
    if isinstance(run, Mapping):
        return dict(run)
    run_id = run if isinstance(run, str) else getattr(run, "run_id", None)
    if run_id is None:
        raise TypeError(f"cannot read a run from {type(run).__name__}: pass the run dict, a run id or a RunResult")
    if store is None:
        raise TypeError(f"run {run_id!r} was given by id: pass store= (a pinapple_lab.store.LabStore) to read it")
    return store.get(run_id)


def profile_from_run(run: Any, *, store: Any = None, training_params: Any = None, problem: Any = None,
                     preset: str | None = None, family: str | None = None, name: str | None = None,
                     cost: float | None = None) -> ModelProfile:
    """The :class:`ModelProfile` of a model trained in a lab run.

    ``run`` is a run record (:meth:`pinneapple_lab.store.LabStore.get`, or the dict inside ``run.json``), a run id
    with ``store=``, or a ``RunResult`` with ``store=``. The envelope is the physical parameter space the run and its
    siblings in the same experiment cover (``store.runs(experiment, status="completed")``): a model trained on a
    sweep is valid over the sweep, not over the parameters of its last run. Without a store, the run's own
    parameters are the envelope -- one point, which the audit then reports as narrow rather than wide.

    The model family is read from the run's ``architecture``/``model``/``model_type`` parameter when the experiment
    recorded one; ``problem`` or ``preset`` supplies the case, and without either the profile has no equations and
    says so.
    """
    rec = _record(run, store)
    params = dict(rec.get("params") or {})
    fam = family
    if fam is None:
        for k in ("architecture", "model", "model_type", "family"):
            if isinstance(params.get(k), str):
                fam = params[k]
                break
    if problem is None and preset is None:
        named = params.get("preset") or params.get("problem")
        preset = named if isinstance(named, str) else None
    if training_params is not None:
        rows = training_params
        envelope_from = "the training parameters given"
    elif store is not None:
        sibs = [r for r in store.runs(rec.get("experiment"), status="completed")] or [rec]
        rows = [_physical_params(r.get("params") or {}) for r in sibs]
        rows = [r for r in rows if r]
        envelope_from = f"the physical parameters of {len(rows)} completed run(s) of {rec.get('experiment')!r}"
    else:
        rows = [_physical_params(params)]
        envelope_from = "this run's own parameters (no store was given, so the sweep's other runs are unknown)"
    if isinstance(rows, list) and rows and isinstance(rows[0], Mapping) and not rows[0]:
        rows = None
    prof = profile_from_problem(problem if problem is not None else _Stub(params.get("description") or ""),
                                training_params=rows, preset=preset, family=fam or "",
                                name=name or f"{rec.get('experiment') or 'run'}/{rec.get('run_id') or '?'}",
                                cost=cost)
    if isinstance(rows, list):
        knobs = sorted(set(params) - set(_physical_params(params)))
        note = f"run {rec.get('run_id')}; envelope from {envelope_from}"
        if knobs:
            note += f"; left out of the envelope (training knobs or non-numeric): {', '.join(knobs)}"
        prof.notes = (prof.notes + "; " if prof.notes else "") + note
    return prof


class _Stub:
    """A bare problem for a run that names its preset instead of carrying a problem: name and nothing else."""

    def __init__(self, name: str = ""):
        self.name = name
        self.pde = None
        self.parameters = {}
        self.field_ranges = {}
        self.domain_bounds = {}
