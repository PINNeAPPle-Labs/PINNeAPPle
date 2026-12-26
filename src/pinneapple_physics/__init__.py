"""pinneapple_physics — Physics problem definition and PINN solving.

Sub-modules
-----------
pde_environment  (was pinneapple_environment)
    PDE problem specification: ProblemSpec, boundary/initial conditions,
    presets (NS, heat, wave, Burgers, elasticity …), RANS turbulence models
    (k-omega SST, Spalart-Allmaras) and LES subgrid closures (Smagorinsky,
    dynamic Smagorinsky, WALE), and PDE-family knowledge base.

pinn_solver      (was pinneapple_pinn)
    PINN compiler: translates a ProblemSpec into callable loss functions.
    Includes DoMINO domain-decomposition PINN.

symbolic_pde     (was pinneapple_symbolic)
    SymPy-to-autograd compiler: define PDE residuals as SymPy expressions,
    get a PyTorch-differentiable residual function. HardBC / SoftBC support.

closed_form
    Real, closed-form (non-PDE) engineering physics: fin-array
    conduction, cantilever bending/fatigue, membrane diffusion,
    Helmholtz resonance. Fast, dependency-free ground truth / training
    data for problems that don't need a full PDE solve.

Integration helpers
------------------
``define_problem(pde_type, ...)``   — quick ProblemSpec builder
``compile_physics(spec)``           — wraps pinn_solver.compile_problem
``solve_pde(spec, model, ...)``     — one-shot: compile → train
``identify(description)``           — wraps pde_environment.identify_pde

Usage
-----
>>> from pinneapple_physics import ProblemSpec, DirichletBC, compile_physics, identify
>>> spec = ProblemSpec(...)
>>> losses = compile_physics(spec)
>>> info = identify("Navier-Stokes incompressible 2D")
"""
from __future__ import annotations

# ── sub-modules (new descriptive names) ───────────────────────────────────────
from . import closed_form, mechanical, metrics, pde_environment, pinn_solver, symbolic_pde

# structural dynamics: the mass-spring-damper as a component, in one degree of freedom and in a chain
from .mechanical import (
    ChainSystem,
    Damage,
    MassSpringDamper,
    NodeCoupling,
    Response,
    forward_pinn,
    inverse_pinn,
)
from .physical_problem import (
    PARAMETER_ROLES,
    Constraint,  # noqa: F401 -- re-exported (pinneapple re-exports these)
    Fidelity,  # noqa: F401 -- re-exported (pinneapple re-exports these)
    Objective,  # noqa: F401 -- re-exported (pinneapple re-exports these)
    Parameter,
    PhysicalProblem,
    Quantity,
)

# backward-compat aliases (old names still work)
environment = pde_environment
pinn        = pinn_solver
symbolic    = symbolic_pde

# ── pde_environment re-exports ────────────────────────────────────────────────
from .pde_environment import (  # noqa: E402 -- staged re-export, after the aliases
    SST_CONSTS,
    ConditionSpec,
    DataConstraint,
    DirichletBC,
    DynamicSmagorinskyResiduals,
    InitialCondition,
    # RANS/LES turbulence
    KOmegaSSTResiduals,
    NeumannBC,
    # PDE knowledge base
    PDEFamily,
    PDETermSpec,
    ProblemBuilder,
    ProblemSpec,
    RobinBC,
    ScaleSpec,
    SmagorinskyResiduals,
    SpalartAllmarasResiduals,
    WALEResiduals,
    # Presets — academic
    burgers_1d_default,
    channel_flow_3d,
    darcy_pressure_only_3d_default,
    get_pde_family,
    # Preset registry
    get_preset,
    get_rans_preset,
    helmholtz_acoustics_3d_default,
    identify_pde,
    laplace_2d_default,
    lid_driven_cavity_3d,
    linear_elasticity_3d_default,
    list_pde_families,
    list_presets,
    # Presets — CFD
    ns_incompressible_2d_default,
    ns_incompressible_3d_default,
    pipe_flow_3d,
    poisson_2d_default,
    reaction_diffusion_2d_default,
    register_preset,
    # Presets — industry
    steady_heat_conduction_3d_default,
    suggest_problem_spec,
    transient_heat_3d_default,
    van_driest,
    wave_ultrasound_3d_default,
)

try:
    from .pde_environment import (
        drill_pipe_torsion_default,  # noqa: F401 -- re-exported when the preset is built
        linear_elasticity_3d,  # noqa: F401 -- re-exported when the preset is built
        plane_strain_2d_default,  # noqa: F401 -- re-exported when the preset is built
        plane_stress_2d_default,  # noqa: F401 -- re-exported when the preset is built
        thermoelasticity_2d_default,  # noqa: F401 -- re-exported when the preset is built
        von_mises_2d_default,  # noqa: F401 -- re-exported when the preset is built
    )
except ImportError:
    pass

# ── pinn_solver re-exports ────────────────────────────────────────────────────
from .pinn_solver import (  # noqa: E402 -- staged re-export, after the aliases
    OPENFOAM_SYMM_TENSOR_PAIRS,
    AdaptiveWeights,
    CorrelatedLatentField,
    DoMINO,
    LatentConditionedModel,
    LossWeights,
    Subdomain,
    SubdomainPINN,
    compile_problem,
    ensemble_forward,
    mean_covariance_loss,
    sample_latent,
)
from .symbolic_pde import (  # noqa: E402 -- staged re-export, after the aliases
    DirichletBC as SymbolicDirichletBC,
)

# ── symbolic_pde re-exports ───────────────────────────────────────────────────
from .symbolic_pde import (  # noqa: E402 -- staged re-export, after the aliases
    HardBC,
    MultiPeriodicBC,
    PeriodicBC,
    SymbolicPDE,
    auto_residual,
    pde_from_sympy,
)
from .symbolic_pde import (  # noqa: E402 -- staged re-export, after the aliases
    NeumannBC as SymbolicNeumannBC,
)

# ── Integration helpers ────────────────────────────────────────────────────────

BOX_BOUNDARY_TAG = "boundary"
_TIME_COORDS = {"t", "time", "tau"}


class TagConditionsUnresolved(ValueError):
    """Raised by :func:`solve_pde` when *spec* has one or more
    ``selector_type="tag"`` conditions that are not covered by explicit
    caller-supplied input (``x_bc``/``x_ic``/``x_data`` plus a matching
    ``mask_<condition_name>``).

    ``selector_type="tag"`` is not a bug or a placeholder -- it is a real
    contract: it means "these points come from real geometry" (an STL/mesh
    processed through
    ``pinneapple_design.geometry.builders.STLDomainBatchBuilder``, or an
    equivalent hand-built batch, e.g.
    ``examples/pde_environment/03_ns2d_channel_tags.py``). ``solve_pde``
    cannot invent an "inlet"/"outlet"/"wall"-shaped region from
    ``spec.domain_bounds`` alone without guessing at physical geometry it
    has no way to verify, so instead of silently dropping these conditions
    (which used to train the model with zero boundary conditions enforced
    for them -- a physically invalid result indistinguishable, by loss
    curve alone, from a correctly-constrained run) it fails loudly here,
    before spending any compute on training.
    """


def compile_physics(spec: ProblemSpec, **kwargs):
    """Compile a ProblemSpec into weighted PINN loss functions."""
    return compile_problem(spec, **kwargs)


def identify(description: str):
    """Identify PDE family from a natural-language description."""
    return identify_pde(description)


def define_problem(preset: str | None = None, **spec_kwargs) -> ProblemSpec:
    """Quick ProblemSpec builder.

    Parameters
    ----------
    preset : str, optional
        Named preset string (e.g. ``"ns_incompressible_2d"``).
    """
    if preset is not None:
        base = get_preset(preset)
        for k, v in spec_kwargs.items():
            setattr(base, k, v)
        return base
    return ProblemSpec(**spec_kwargs)


def solve_pde(
    spec: ProblemSpec,
    model,
    *,
    epochs: int = 5000,
    device: str = "cpu",
    lr: float = 1e-3,
    n_collocation: int = 2048,
    seed: int = 0,
    weights=None,
    x_bc=None, y_bc=None, n_bc=None,
    x_ic=None, y_ic=None,
    x_data=None, y_data=None,
    ctx=None,
    cache_derivatives: bool = False,
    x_col=None,
    scaling=None,
    callback=None,
    plateau=None,
    **cond_masks,
):
    """One-shot: compile physics losses and train *model* on a ProblemSpec.

    ``x_col`` (optional, ``(N, len(spec.coords))`` tensor or array): fixed collocation points used at every step
    instead of ``n_collocation`` fresh samples (a fixed training set, as in the original PINN formulation and in
    cross-framework comparisons that must train every library on the same points). Default ``None``: fresh
    samples every step, as before.

    Was previously broken in two ways at once: ``TrainConfig(n_epochs=...)``
    (the field is ``epochs``, not ``n_epochs``), and
    ``Trainer(model, losses, cfg)`` followed by ``trainer.train()`` (the
    constructor's second positional argument is ``loss_fn``, not a config
    -- the config belongs in ``.fit(train_loader, val_loader, cfg)``, and
    there is no ``.train()`` method at all). Both would have raised
    immediately on any actual call.

    Routing through ``Trainer.fit`` at all turned out not to make sense
    here either: it needs a ``DataLoader``, but a ``ProblemSpec`` is a
    *problem definition*, not a dataset -- there is nothing to load, only
    points to sample fresh from ``spec.domain_bounds`` -- and its
    validation pass runs inside ``torch.no_grad()``, which breaks any
    ``create_graph=True`` second-derivative residual ``compile_problem``'s
    own output commonly needs (any PDE with second-order terms, e.g.
    ``laplace``/``poisson``/``navier_stokes_incompressible``). So this is a
    small, self-contained Adam loop instead, calling ``compile_problem``'s
    ``loss_fn`` directly every step -- no ``Trainer`` involved.

    Collocation points are sampled fresh every step from
    ``spec.domain_bounds``. Boundary/initial/data condition points ARE
    sampled automatically too, for every condition whose
    ``selector_type`` is ``"all"`` or ``"callable"`` (both are
    self-describing -- ``cond.mask(X, ctx)`` alone decides which sampled
    points belong to it, e.g. "the left wall" via
    ``selector=lambda X, ctx: X[:, 0] <= bounds["x"][0] + eps``): each such
    condition draws its own domain-wide sample every step and keeps
    whatever ``cond.mask()`` selects.

    One tag is resolved here: ``{"tag": "boundary"}`` is the whole boundary of the spec's box
    (``spec.domain_bounds``), i.e. its spatial faces, sampled like a ``"callable"`` condition (unless
    ``x_bc``/``x_ic``/``x_data`` of its kind is passed explicitly). ``laplace_2d``, ``poisson_2d`` and the other
    box presets use it. Any other tag is not resolved:

    ``selector_type="tag"`` conditions are a different, deliberate
    contract, not a lesser version of ``"callable"``: a tag (``"inlet"``,
    ``"outlet"``, ``"wall"``, ``"fixed"``, ...) names a region of *real
    geometry* that only exists once an actual mesh has been sampled --
    there is no PDE-agnostic way to derive "the inlet plane" from
    ``spec.domain_bounds`` alone, so this function never guesses at one.
    Build tag masks from real geometry (typically via
    ``pinneapple_design.geometry.builders.STLDomainBatchBuilder``, or a
    hand-built batch like
    ``examples/pde_environment/03_ns2d_channel_tags.py``), then pass
    ``x_bc``/``y_bc``/``ctx`` (with ``ctx["tag_masks"]`` populated) and a
    matching ``mask_<condition_name>=...`` boolean tensor per tag
    condition via ``**cond_masks``. Any of ``x_bc``/``x_ic``/``x_data``
    passed in explicitly disables auto-sampling for that condition kind
    entirely (all-or-nothing per kind, to avoid silently mixing an
    auto-sampled batch with a hand-built one that used a different point
    layout).

    If *spec* has ``selector_type="tag"`` conditions that are NOT covered
    this way, this function raises :class:`TagConditionsUnresolved`
    immediately, before training starts, naming exactly which
    condition(s)/tag(s) are missing. It used to silently drop those
    conditions and train anyway -- with zero boundary condition enforced
    for them, a physically invalid result whose loss curve looks exactly
    like a correctly-constrained run. Use ``list_presets()`` plus
    ``get_preset(name).conditions`` (or see ``ROADMAP.md``) to check
    whether a given preset is tag-based (needs real geometry) or
    callable/all-based (works standalone from ``domain_bounds``) before
    calling ``solve_pde`` on it directly.

    Optional ``scaling=PhysicalScaling(...)`` maps internal coordinates/fields
    and weights complete residuals in physical units. ``callback(event)`` receives
    detached loss/LR metrics after each optimizer step; ``plateau=PlateauPolicy(...)``
    reduces LR on training-loss stagnation. Neither establishes physical validation.
    The returned model always accepts and produces physical-unit values.

    Returns ``{"model": model, "history": {"loss": [...]}}``.
    """
    import numpy as np
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    device_t = torch.device(device)
    model = model.to(device_t)
    # Everything this loop builds is a batch for the model, so it must be in the model's dtype.
    # Pinning float32 here meant a `.double()` model died inside the first nn.Linear with a message
    # that named neither solve_pde nor the dtype (#1885).
    try:
        dtype = next(model.parameters()).dtype
    except StopIteration:
        dtype = torch.float32
    if not dtype.is_floating_point:
        dtype = torch.float32
    coords = list(spec.coords)
    bounds = spec.domain_bounds
    n_fields = len(spec.fields)
    ctx = dict(ctx or {})
    kind_to_suffix = {"dirichlet": "bc", "neumann": "bc", "robin": "bc", "initial": "ic"}

    from .pinn_conditioning import PhysicalModel, PhysicalScaling, PlateauPolicy, training_event

    if scaling is not None and not isinstance(scaling, PhysicalScaling):
        raise TypeError("scaling must be a PhysicalScaling instance")
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable")
    if plateau is not None and not isinstance(plateau, PlateauPolicy):
        raise TypeError("plateau must be a PlateauPolicy instance")
    residual_scales, condition_scales = None, None
    if scaling is not None:
        report, residual_scales, condition_scales = scaling.resolve(spec)
        model = PhysicalModel(model, report, coords, spec.fields)
    loss_fn = compile_problem(spec, weights=weights, cache_derivatives=cache_derivatives,
                              residual_scales=residual_scales, condition_scales=condition_scales)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = plateau.scheduler(opt) if plateau is not None else None

    def _sample_domain_np(n: int) -> np.ndarray:
        return np.stack([np.random.uniform(*bounds[c], size=n) for c in coords], axis=1).astype(np.float64)

    def _sample_domain(n: int) -> torch.Tensor:
        return torch.as_tensor(_sample_domain_np(n), device=device_t, dtype=dtype)

    def _empty_xy():
        return (torch.zeros((0, len(coords)), device=device_t, dtype=dtype),
                torch.zeros((0, n_fields), device=device_t, dtype=dtype))

    explicit = {"bc": x_bc is not None, "ic": x_ic is not None, "data": x_data is not None}
    explicit_xy = {
        "bc": (x_bc.to(device_t, dtype), y_bc.to(device_t, dtype)) if x_bc is not None else None,
        "ic": (x_ic.to(device_t, dtype), y_ic.to(device_t, dtype)) if x_ic is not None else None,
        "data": (x_data.to(device_t, dtype), y_data.to(device_t, dtype)) if x_data is not None else None,
    }
    n_bc_t = n_bc.to(device_t) if n_bc is not None else None
    explicit_masks = {k: v.to(device_t) for k, v in cond_masks.items() if k.startswith("mask_")}

    # Fail loudly, before spending any compute, if this spec has
    # selector_type="tag" conditions that the caller hasn't actually
    # covered. "Covered" means: the relevant x_bc/x_ic/x_data was passed
    # explicitly (auto-sampling can't produce tag-shaped batches -- see
    # docstring) AND a matching mask_<name> boolean tensor was passed
    # alongside it. Anything else used to be silently dropped -- trained
    # with zero boundary condition enforced for that tag, indistinguishable
    # from a correctly-constrained run by loss curve alone.
    # One tag needs no geometry: "boundary" on a ProblemSpec, whose domain IS the box spec.domain_bounds, is the
    # whole boundary of that box -- its spatial faces (the faces of a time coordinate are the initial and final
    # instants, not boundary). Those points are sampled like a "callable" condition. Every other tag ("inlet",
    # "wall", ...) names part of a real geometry and still needs it.
    spatial_idx = [i for i, c in enumerate(coords) if c.lower() not in _TIME_COORDS]

    def _box_boundary(X):
        m = np.zeros(len(X), dtype=bool)
        for i in spatial_idx:
            lo, hi = bounds[coords[i]]
            eps = 1e-6 * max(abs(hi - lo), 1e-12)
            m |= (X[:, i] <= lo + eps) | (X[:, i] >= hi - eps)
        return m

    box_tagged = {
        c.name for c in spec.conditions
        if c.selector_type == "tag" and isinstance(c.selector, dict) and c.selector.get("tag") == BOX_BOUNDARY_TAG
        and spatial_idx and not explicit[kind_to_suffix.get(c.kind, "data")]
    }
    unresolved = []
    for cond in spec.conditions:
        if cond.selector_type != "tag" or cond.name in box_tagged:
            continue
        suffix = kind_to_suffix.get(cond.kind, "data")
        mask_key = f"mask_{cond.name}"
        if not explicit[suffix] or mask_key not in explicit_masks:
            tag = cond.selector.get("tag") if isinstance(cond.selector, dict) else None
            unresolved.append((cond.name, cond.kind, tag, suffix, mask_key))

    if unresolved:
        detail = "\n".join(
            f"  - condition {name!r} (kind={kind!r}, tag={tag!r}): "
            f"needs x_{suffix} passed explicitly AND {mask_key}=<bool tensor> passed via **cond_masks"
            for name, kind, tag, suffix, mask_key in unresolved
        )
        raise TagConditionsUnresolved(
            f"solve_pde(): ProblemSpec {spec.name!r} has {len(unresolved)} "
            f"selector_type='tag' condition(s) not covered by explicit input:\n"
            f"{detail}\n\n"
            "This preset needs REAL geometry, not just domain_bounds: tag "
            "selectors ('inlet'/'outlet'/'wall'/'fixed'/...) name regions of "
            "an actual mesh. Build them via "
            "pinneapple_design.geometry.builders.STLDomainBatchBuilder (or a "
            "hand-built batch, see "
            "examples/pde_environment/03_ns2d_channel_tags.py and "
            "examples/pde_environment/04_heat3d_stl_box.py), then call "
            "solve_pde(spec, model, x_bc=..., y_bc=..., ctx={'tag_masks': "
            "...}, mask_<condition_name>=..., ...) with all of the above "
            "supplied. Do not fabricate tag masks from domain_bounds alone -- "
            "that would silently produce a physically invalid boundary "
            "condition instead of an honest failure."
        )

    auto_conditions = [
        c for c in spec.conditions
        if (c.selector_type in ("all", "callable") and not explicit[kind_to_suffix.get(c.kind, "data")])
        or c.name in box_tagged
    ]

    import warnings

    from .pde_environment.condition_sampling import box_face_normals, sample_condition_points

    cond_rng = np.random.default_rng(seed)
    n_condition_points = max(64, n_collocation // 4)
    history = {"loss": []}
    track = scaling is not None or callback is not None or plateau is not None
    if track:
        history["steps"] = []
    x_col_fixed = None
    if x_col is not None:
        x_col_fixed = torch.as_tensor(np.asarray(x_col, dtype=np.float64) if not torch.is_tensor(x_col) else x_col,
                                      dtype=dtype, device=device_t)
        if x_col_fixed.ndim != 2 or x_col_fixed.shape[1] != len(coords):
            raise ValueError(f"x_col must have shape (N, {len(coords)}), got {tuple(x_col_fixed.shape)}")
    for _epoch in range(epochs):
        opt.zero_grad(set_to_none=True)
        if x_col_fixed is not None:
            x_col = x_col_fixed.detach().clone().requires_grad_(True)
        else:
            x_col = _sample_domain(n_collocation).requires_grad_(True)

        buckets = {"bc": ([], []), "ic": ([], []), "data": ([], [])}
        bc_normals = []                       # one row per auto-sampled bc point, aligned with buckets["bc"]
        # per-suffix list of (condition_name, n_points_this_condition), in
        # the same order points are appended to `buckets`, so the absolute
        # offsets to build each condition's boolean mask can be recovered
        # after concatenation without a second pass over spec.conditions.
        spans = {"bc": [], "ic": [], "data": []}
        for cond in auto_conditions:
            suffix = kind_to_suffix.get(cond.kind, "data")
            # Boundary/initial selectors pick a face (t == 0, x == x_min); interior-only sampling never hits it
            # and the condition was silently dropped. Candidates include every face of the box.
            select = _box_boundary if cond.name in box_tagged else (lambda X, _c=cond: _c.mask(X, ctx))
            x_sel = sample_condition_points(select, bounds, coords, n_condition_points, cond_rng)
            if x_sel.shape[0] == 0:
                if _epoch == 0:
                    raise ValueError(
                        f"solve_pde(): condition {cond.name!r} ({cond.kind}) selects no points on the box "
                        f"{dict(bounds)} or its faces; check its selector or pass x_{suffix} explicitly"
                    )
                continue
            if suffix == "bc":
                normals, on_face = box_face_normals(x_sel, bounds, coords)
                # A first-order Neumann/Robin condition needs the boundary normal (batch["n_bc"]). It is exact on the
                # faces of the box; on a curved boundary inside the box it cannot be known from a selector, so
                # those points are left out (with a warning) rather than trained against a wrong normal.
                needs_normal = cond.kind in ("neumann", "robin") and int(getattr(cond, "order", 1) or 1) <= 1
                if needs_normal and not on_face.all():
                    if _epoch == 0:
                        warnings.warn(
                            f"solve_pde(): condition {cond.name!r} ({cond.kind}) has "
                            f"{int((~on_face).sum())}/{len(on_face)} points off the faces of the box, where the "
                            "boundary normal is unknown; they are skipped. Pass x_bc/y_bc/n_bc to train them.",
                            stacklevel=2)
                    x_sel, normals = x_sel[on_face], normals[on_face]
                    if x_sel.shape[0] == 0:
                        continue
            y_np = (
                np.asarray(cond.value_fn(x_sel, ctx), dtype=np.float64)
                if cond.value_fn is not None
                else np.zeros((x_sel.shape[0], n_fields), dtype=np.float64)
            )
            if y_np.ndim == 1:
                y_np = y_np[:, None]
            if y_np.shape[1] != n_fields:
                # Conditions on different fields (or traction components) are stacked in one y array: lay every
                # condition out over all model fields, which the compiler slices back by cond.fields. Values of
                # names that are not model fields are recomputed by the compiler from cond.values.
                full = np.zeros((y_np.shape[0], n_fields), dtype=np.float64)
                cols = [list(spec.fields).index(f) for f in cond.fields if f in spec.fields]
                if len(cols) == len(cond.fields) == y_np.shape[1]:
                    full[:, cols] = y_np
                y_np = full
            spans[suffix].append((cond.name, x_sel.shape[0]))
            buckets[suffix][0].append(x_sel)
            buckets[suffix][1].append(y_np)
            if suffix == "bc":
                bc_normals.append(normals)

        auto_xy, mask_tensors = {}, {}
        for suffix in ("bc", "ic", "data"):
            xs, ys = buckets[suffix]
            if xs:
                x_cat = torch.as_tensor(np.concatenate(xs, axis=0), device=device_t, dtype=dtype)
                y_cat = torch.as_tensor(np.concatenate(ys, axis=0), device=device_t, dtype=dtype)
            else:
                x_cat, y_cat = _empty_xy()
            auto_xy[suffix] = (x_cat, y_cat)

            n_total = x_cat.shape[0]
            offset = 0
            for name, n_pts in spans[suffix]:
                m = torch.zeros(n_total, dtype=torch.bool, device=device_t)
                m[offset : offset + n_pts] = True
                mask_tensors[f"mask_{name}"] = m
                offset += n_pts
        mask_tensors.update(explicit_masks)

        x_bc_t, y_bc_t = explicit_xy["bc"] if explicit["bc"] else auto_xy["bc"]
        x_ic_t, y_ic_t = explicit_xy["ic"] if explicit["ic"] else auto_xy["ic"]
        x_data_t, y_data_t = explicit_xy["data"] if explicit["data"] else auto_xy["data"]

        if not explicit["bc"] and n_bc_t is None and bc_normals:
            n_bc_epoch = torch.as_tensor(np.concatenate(bc_normals, axis=0), device=device_t)
        else:
            n_bc_epoch = n_bc_t
        batch = {
            "x_col": x_col, "ctx": ctx,
            "x_bc": x_bc_t, "y_bc": y_bc_t, "n_bc": n_bc_epoch,
            "x_ic": x_ic_t, "y_ic": y_ic_t,
            "x_data": x_data_t, "y_data": y_data_t,
            **mask_tensors,
        }
        # compile_problem's loss evaluates the model on its own (gradient-tracking) copy of x_col and never reads
        # y_hat; computing model(x_col) here was a wasted forward pass every step.
        out = loss_fn(model, None, batch)
        loss = out["total"] if isinstance(out, dict) else out
        if track and not all(torch.isfinite(v).all() for v in out.values()):
            raise FloatingPointError(f"non-finite training loss at epoch {_epoch + 1}")
        current_lr = float(opt.param_groups[0]["lr"])
        loss.backward()
        opt.step()
        history["loss"].append(float(loss.item()))
        if scheduler is not None:
            scheduler.step(history["loss"][-1])
        if track:
            event = training_event(_epoch+1, out, current_lr, float(opt.param_groups[0]["lr"]))
            history["steps"].append(event)
            if callback is not None:
                # Detached copy: a UI observer cannot mutate the training history.
                callback({**event, "physical_mse": dict(event["physical_mse"])})
    if track:
        history["stop_reason"] = "epoch_budget"
        history["validation_status"] = "not_evaluated"

    return {"model": model, "history": history}


class PhysicsPipeline:
    """Result of :func:`pipeline` -- a trained model bound to the
    ``ProblemSpec`` it was trained on, with a ``.predict()`` convenience
    method. ``.model``/``.spec``/``.history`` are the same objects
    ``get_preset``/``solve_pde`` already produce -- this is a thin
    wrapper, not a new abstraction to learn."""

    def __init__(self, model, spec: ProblemSpec, history: dict):
        self.model = model
        self.spec = spec
        self.history = history

    def predict(self, x):
        """``x``: array-like (N, len(spec.coords)). Returns a numpy array
        (N, len(spec.fields))."""
        import numpy as np
        import torch

        self.model.eval()
        with torch.no_grad():
            # Same trap as solve_pde (#1885), one method away: a float32 batch and no device would kill
            # a model that was trained in double precision, or on a GPU, at the first layer.
            param = next(self.model.parameters(), None)
            dtype = param.dtype if param is not None and param.dtype.is_floating_point else torch.float32
            device = param.device if param is not None else torch.device("cpu")
            x_t = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=dtype, device=device)
            y = self.model(x_t)
            if hasattr(y, "y"):
                y = y.y
        return y.detach().cpu().numpy()


def pipeline(
    task: str,
    *,
    architecture: str = "modified_mlp",
    hidden_dim: int = 64,
    n_layers: int = 4,
    epochs: int = 2000,
    device: str = "cpu",
    lr: float = 1e-3,
    n_collocation: int = 2048,
    seed: int = 0,
    weights=None,
    **preset_kwargs,
) -> PhysicsPipeline:
    """One call, named-task physics AI pipeline: preset -> model -> trained
    solution -> ``.predict()``-ready object.

    ``task`` is any name registered via ``get_preset``/``@register_preset``
    (``list_presets()`` for the full list -- fluid, thermal, structural,
    aerospace, automotive, ... presets already ship with the package;
    register your own with ``@register_preset("my_task")`` and it becomes
    a valid ``task`` here immediately, no separate wiring needed).
    ``**preset_kwargs`` are forwarded to ``get_preset`` (e.g. ``Re=500``
    for a fluid preset, ``nu=0.01`` for ``burgers_1d``). Everything else
    is forwarded to :func:`solve_pde`.

    Examples
    --------
    >>> import pinneapple_physics as pp
    >>> pipe = pp.pipeline("burgers_1d", nu=0.01, epochs=3000)
    >>> pipe.predict([[0.0, 0.5]])   # u(x=0, t=0.5)
    array([[...]], dtype=float32)

    This is exactly ``get_preset(task, **preset_kwargs)`` +
    ``ModelRegistry.build(architecture, ...)`` + ``solve_pde(...)`` in one
    call -- nothing here that wasn't already directly usable, just the
    common path collapsed to one line the way a Hugging-Face-style
    ``pipeline()`` call does for a named task.
    """
    import pinneapple_neural.architectures  # noqa: F401  registers the model zoo
    from pinneapple_neural.architectures.registry import ModelRegistry

    spec = get_preset(task, **preset_kwargs)
    model = ModelRegistry.build(
        architecture,
        in_dim=len(spec.coords), out_dim=len(spec.fields),
        hidden_dim=hidden_dim, n_layers=n_layers,
    )
    result = solve_pde(
        spec, model, epochs=epochs, device=device, lr=lr,
        n_collocation=n_collocation, seed=seed, weights=weights,
    )
    return PhysicsPipeline(result["model"], spec, result["history"])


__all__ = [
    "metrics", "solve", "compare", "Solution", "Comparison", "MethodNotAvailable", "register_method",
    "list_methods", "Experiment", "ExperimentResult",
    # the active design behind Experiment(active=...) (#34, #153)
    "ActivePolicy", "ActiveRun", "active_design", "benchmark_active_design", "design_box", "probe", "source_rod",
    "PhysicalProblem", "Parameter", "Quantity", "PARAMETER_ROLES",
    # Sub-modules (new names)
    "pde_environment", "pinn_solver", "symbolic_pde", "closed_form",
    # Structural dynamics: the mass-spring-damper as a reusable component (#3344)
    "mechanical", "MassSpringDamper", "ChainSystem", "Damage", "NodeCoupling", "Response", "forward_pinn",
    "inverse_pinn",
    # Sub-modules (old aliases — backward compat)
    "environment", "pinn", "symbolic",
    # Integration helpers
    "compile_physics", "identify", "define_problem", "solve_pde",
    "pipeline", "PhysicsPipeline", "TagConditionsUnresolved",
    # pde_environment
    "ConditionSpec", "DirichletBC", "NeumannBC", "RobinBC",
    "InitialCondition", "DataConstraint",
    "PDETermSpec", "ProblemSpec", "ScaleSpec", "ProblemBuilder",
    "burgers_1d_default", "laplace_2d_default", "poisson_2d_default",
    "ns_incompressible_2d_default", "ns_incompressible_3d_default",
    "lid_driven_cavity_3d", "channel_flow_3d", "pipe_flow_3d",
    "steady_heat_conduction_3d_default", "transient_heat_3d_default",
    "linear_elasticity_3d_default", "darcy_pressure_only_3d_default",
    "helmholtz_acoustics_3d_default", "wave_ultrasound_3d_default",
    "reaction_diffusion_2d_default",
    "get_preset", "list_presets", "register_preset",
    "KOmegaSSTResiduals", "SpalartAllmarasResiduals", "WALEResiduals",
    "SmagorinskyResiduals", "DynamicSmagorinskyResiduals", "van_driest",
    "get_rans_preset", "SST_CONSTS",
    "PDEFamily", "list_pde_families", "get_pde_family", "identify_pde", "suggest_problem_spec",
    # pinn_solver
    "LossWeights", "AdaptiveWeights", "compile_problem", "Subdomain", "SubdomainPINN", "DoMINO",
    "LatentConditionedModel", "sample_latent", "CorrelatedLatentField", "ensemble_forward",
    "mean_covariance_loss", "OPENFOAM_SYMM_TENSOR_PAIRS",
    # symbolic_pde
    "SymbolicPDE", "pde_from_sympy", "auto_residual",
    "HardBC", "PeriodicBC", "MultiPeriodicBC", "SymbolicDirichletBC", "SymbolicNeumannBC",
]


# Entry points defined after solve_pde, which they use.
from .active_design import (  # noqa: E402
    ActivePolicy,
    ActiveRun,
    active_design,
    benchmark_active_design,
    design_box,
    probe,
    source_rod,
)
from .experiment import Experiment, ExperimentResult  # noqa: E402
from .solving import (  # noqa: E402
    Comparison,
    MethodNotAvailable,
    Solution,
    compare,
    list_methods,
    register_method,
    solve,
)
