"""pinneapple_neural — Neural network architectures, training, and inference.

Sub-modules
-----------
architectures  (was pinneapple_models)
    Neural network architectures and registry: SIREN, ModifiedMLP, HashGridMLP,
    AFNO, MeshGraphNet, ModelRegistry, ModelCatalog.

trainer        (was pinneapple_train)
    Full training infrastructure: Trainer, TwoPhaseTrainer, TimeMarchingTrainer,
    DDPPINNTrainer, CausalPINNTrainer, loss combiners, weight schedulers,
    normalizers, data splitters, HPC utilities (FSDP, SLURM, profiler).

predictor      (was pinneapple_inference)
    Post-training inference: batched_inference, grid evaluation (1-D / 2-D),
    FlowVisualizer, isosurface, streamlines, design-opt plots.

Integration helpers
-------------------
``build_model(name, **kwargs)``      — ModelRegistry.build shortcut
``train_model(model, losses, ...)``  — Trainer shortcut
``predict(model, x, ...)``           — batched_inference shortcut
``train_and_predict(...)``           — full pipeline in one call

Usage
-----
>>> from pinneapple_neural import build_model, train_model, predict
>>> model = build_model("siren", in_dim=2, out_dim=1, hidden_dim=64, n_layers=4)
>>> # loss_fn(model, y_hat, batch) -> Tensor | dict[str, Tensor] (with "total")
>>> # train_loader yields dict batches (or (x, y) tuples) per Trainer.fit
>>> result = train_model(model, loss_fn, train_loader, epochs=5000)
>>> pred = predict(model, x_test)
"""
from __future__ import annotations

# ── sub-modules (new descriptive names) ───────────────────────────────────────
from . import architectures, predictor, trainer

# ── the common interface over the families (issue #155) ──────────────────────
from .physics_model import (
    FAMILIES,
    ExportNotAvailable,
    FitReport,
    NotAPhysicsModel,
    PhysicsModel,
    Prediction,
    UncertaintyNotAvailable,
    as_physics_model,
    family_of,
)

# backward-compat aliases (old names still work)
models    = architectures
train     = trainer
inference = predictor

# ── architectures re-exports ──────────────────────────────────────────────────
from .architectures import (
    AFNO,
    SIREN,
    AFNOLayer,
    BaseModel,
    FourierFeatureEmbedding,
    GroupBCatalog,
    HashGridEncoding,
    HashGridMLP,
    InstantiateReport,
    MeshGraphNet,
    ModelCatalog,
    ModelOutput,
    ModelRegistry,
    ModelSpec,
    ModifiedMLP,
    SineLayer,
    select_adapter,
)

# ── predictor re-exports ──────────────────────────────────────────────────────
from .predictor import (
    FlowVisualizer,
    InferenceResult,
    batched_inference,
    compute_isosurface,
    compute_streamlines,
    infer,
    infer_on_grid_1d,
    infer_on_grid_2d,
    plot_centerline_velocity,
    plot_design_opt_convergence,
    plot_error_map_1d,
    plot_error_map_2d,
    plot_field_1d,
    plot_field_2d,
    plot_internal_flow_summary,
    plot_isosurface_3d,
    plot_loss_curve,
    plot_model_comparison_1d,
    plot_model_comparison_2d,
    plot_pareto_front_2d,
    plot_streamlines_2d,
    plot_streamlines_2d_from_model,
    plot_velocity_magnitude_slice,
    plot_velocity_slice,
    plot_volume_slice,
    plot_vorticity_slice,
    render_visualizations,
)

# ── trainer re-exports ────────────────────────────────────────────────────────
from .trainer import (
    AdaptedSequenceDataset,
    AdaptiveSweepConfig,
    AMPContext,
    AutoBatchSizeFinder,
    CausalPINNTrainer,
    CausalWeightScheduler,
    # Losses & weights
    CombinedLoss,
    CUDAGraphModule,
    CUDAPrefetcher,
    DataModule,
    DDPPINNTrainer,
    DDPTrainerConfig,
    EarlyStopping,
    FnAdapter,
    # HPC
    FSDPConfig,
    GradAccumConfig,
    GradAccumTrainer,
    GradNormBalancer,
    ItemAdapter,
    LossRatioBalancer,
    # Metrics & callbacks
    Metrics,
    MinMaxScaler,
    ModelCheckpoint,
    Normalizer,
    NTKWeightBalancer,
    PhysicsLossHook,
    PINNeAPPleProfiler,
    PreprocessPipeline,
    ProfilerConfig,
    RegressionMetrics,
    # Audit & parallelism
    RunLogger,
    SelfAdaptiveWeights,
    SLURMConfig,
    SolverFeatureStep,
    # Data utilities
    SplitSpec,
    StandardScaler,
    SupervisedLoss,
    SweepConfig,
    ThroughputMonitor,
    TimeMarchingTrainer,
    TorchRunConfig,
    TrainConfig,
    Trainer,
    # Trainers
    TwoPhaseConfig,
    TwoPhaseHistory,
    TwoPhaseTrainer,
    UnnormModel,
    WeightScheduler,
    WeightSchedulerConfig,
    best_device,
    build_metrics_from_cfg,
    build_slurm_script,
    build_torchrun_cmd,
    count_gpus,
    default_metrics,
    enable_gradient_checkpointing,
    get_rank,
    get_world_size,
    gpu_info,
    is_distributed,
    maybe_compile,
    register_powersgd_hook,
    register_topk_hook,
    run_adaptive_sweep,
    run_parallel_sweep,
    set_deterministic,
    set_seed,
    split_indices,
    unwrap_model,
    wrap_data_parallel,
    wrap_fsdp,
    wrap_zero_optimizer,
)
from .trainer import (
    batched_inference as train_batched_inference,
)

# ── Integration helpers ────────────────────────────────────────────────────────

def build_model(name: str, **kwargs):
    """Build a model from the registry by name."""
    return ModelRegistry.build(name, **kwargs)


def train_model(
    model,
    loss_fn,
    train_loader,
    val_loader=None,
    *,
    epochs: int = 5000,
    device: str = "cpu",
    **cfg_kwargs,
):
    """Train a model with the given loss function.

    This is a thin shortcut over :class:`~pinneapple_neural.trainer.Trainer`.

    Parameters
    ----------
    model : torch.nn.Module
    loss_fn : callable(model, y_hat, batch) -> Tensor | dict[str, Tensor]
        Matches ``Trainer.fit``'s ``loss_fn`` signature. A dict return value
        must include a ``"total"`` key.
    train_loader : iterable of batches (dict, or an ``(x, y)`` tuple) used
        for training, in the format ``Trainer`` expects (see
        ``Trainer._xy_batch``).
    val_loader : optional iterable of validation batches in the same format;
        defaults to ``train_loader`` when omitted.
    epochs, device, **cfg_kwargs : forwarded to ``TrainConfig``.

    Returns
    -------
    dict with ``best_val``, ``best_path``, and per-epoch ``history`` (see
    ``Trainer.fit``).
    """
    # readiness/review are the data gate (#1491): the shortcut must not be a way around it
    readiness = cfg_kwargs.pop("readiness", None)
    review = cfg_kwargs.pop("review", None)
    cfg = TrainConfig(epochs=epochs, device=device, **cfg_kwargs)
    t = Trainer(model, loss_fn, readiness=readiness, review=review)
    if val_loader is None:
        val_loader = train_loader
    return t.fit(train_loader, val_loader, cfg)


def predict(model, x, *, device: str = "cpu", batch_size: int = 4096):
    """Run batched inference on input ``x``."""
    import torch
    dev = torch.device(device)
    model = model.to(dev)
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=torch.float32)
    x = x.to(dev)
    return batched_inference(model, x, batch_size=batch_size)


def train_and_predict(model, loss_fn, train_loader, x_test, *, val_loader=None, epochs: int = 5000, device: str = "cpu"):
    """Convenience: train then evaluate on test points."""
    train_result = train_model(model, loss_fn, train_loader, val_loader, epochs=epochs, device=device)
    preds = predict(model, x_test, device=device)
    return {"train_result": train_result, "predictions": preds}


__all__ = [
    # Sub-modules (new names)
    "architectures", "trainer", "predictor",
    # Sub-modules (old aliases — backward compat)
    "models", "train", "inference",
    # Integration
    "build_model", "train_model", "predict", "train_and_predict",
    # The common interface over the families (#155)
    "FAMILIES", "PhysicsModel", "Prediction", "FitReport", "UncertaintyNotAvailable",
    "ExportNotAvailable", "NotAPhysicsModel", "as_physics_model", "family_of",
    # architectures
    "BaseModel", "ModelOutput", "ModelRegistry", "ModelSpec",
    "InstantiateReport", "ModelCatalog", "select_adapter",
    "SIREN", "SineLayer", "ModifiedMLP", "FourierFeatureEmbedding",
    "HashGridMLP", "HashGridEncoding", "MeshGraphNet",
    "AFNO", "AFNOLayer", "GroupBCatalog",
    # trainer
    "TwoPhaseConfig", "TwoPhaseHistory", "TwoPhaseTrainer", "UnnormModel",
    "TimeMarchingTrainer",
    "DDPTrainerConfig", "DDPPINNTrainer", "is_distributed", "get_rank", "get_world_size",
    "CausalWeightScheduler", "CausalPINNTrainer",
    "Trainer", "TrainConfig",
    "FSDPConfig", "wrap_fsdp", "wrap_zero_optimizer", "CUDAGraphModule",
    "register_powersgd_hook", "register_topk_hook",
    "TorchRunConfig", "SLURMConfig", "build_torchrun_cmd", "build_slurm_script",
    "ProfilerConfig", "PINNeAPPleProfiler", "AutoBatchSizeFinder",
    "SplitSpec", "split_indices",
    "Normalizer", "StandardScaler", "MinMaxScaler",
    "PreprocessPipeline", "SolverFeatureStep",
    "DataModule", "ItemAdapter", "FnAdapter", "AdaptedSequenceDataset",
    "CombinedLoss", "SupervisedLoss", "PhysicsLossHook",
    "WeightScheduler", "WeightSchedulerConfig",
    "SelfAdaptiveWeights", "GradNormBalancer", "LossRatioBalancer", "NTKWeightBalancer",
    "Metrics", "RegressionMetrics", "default_metrics", "build_metrics_from_cfg",
    "EarlyStopping", "ModelCheckpoint",
    "RunLogger", "set_seed", "set_deterministic",
    "best_device", "count_gpus", "gpu_info", "maybe_compile",
    "AMPContext", "wrap_data_parallel", "unwrap_model",
    "CUDAPrefetcher", "GradAccumConfig", "GradAccumTrainer",
    "SweepConfig", "run_parallel_sweep",
    "AdaptiveSweepConfig", "run_adaptive_sweep",
    "train_batched_inference", "enable_gradient_checkpointing", "ThroughputMonitor",
    # predictor
    "infer", "infer_on_grid_1d", "infer_on_grid_2d",
    "InferenceResult", "batched_inference",
    "plot_field_1d", "plot_field_2d", "plot_error_map_1d", "plot_error_map_2d",
    "plot_loss_curve", "plot_model_comparison_1d", "plot_model_comparison_2d",
    "render_visualizations",
    "plot_velocity_slice", "plot_velocity_magnitude_slice",
    "plot_streamlines_2d", "plot_centerline_velocity",
    "plot_vorticity_slice", "plot_internal_flow_summary",
    "plot_design_opt_convergence", "plot_pareto_front_2d",
    "compute_streamlines", "compute_isosurface",
    "plot_streamlines_2d_from_model", "plot_isosurface_3d", "plot_volume_slice",
    "FlowVisualizer",
]
