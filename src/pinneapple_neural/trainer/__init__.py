from .adaptive_sweep import AdaptiveSweepConfig, run_adaptive_sweep
from .advisor import DiagnosticReport, Suggestion, TrainingAdvisor
from .audit import RunLogger, set_deterministic, set_seed
from .callbacks import EarlyStopping, ModelCheckpoint
from .causal import CausalPINNTrainer, CausalWeightScheduler
from .collocation import (
    AdaptiveCollocationConfig,
    AdaptiveCollocationSampler,
    estimate_channel_scales,
    filter_nan_rows,
)
from .datamodule import AdaptedSequenceDataset, DataModule, FnAdapter, ItemAdapter
from .distributed import (
    DDPPINNTrainer,
    DDPTrainerConfig,
    get_rank,
    get_world_size,
    is_distributed,
)
from .hpc import (
    AutoBatchSizeFinder,
    CUDAGraphModule,
    FSDPConfig,
    PINNeAPPleProfiler,
    ProfilerConfig,
    SLURMConfig,
    TorchRunConfig,
    build_slurm_script,
    build_torchrun_cmd,
    register_powersgd_hook,
    register_topk_hook,
    wrap_fsdp,
    wrap_zero_optimizer,
)
from .lbfgs_finetune import LBFGSFinetuneResult, multi_round_lbfgs
from .loss_balancer import (
    AugmentedLagrangian,
    AutoBalancer,
    AutoBalancerConfig,
    AutoPDEWeightCalibrator,
    InverseDirichlet,
    JointAdaptiveWeights,
    LRAnnealing,
    PCGrad,
    ReLoBRaLo,
    SoftAdapt,
)
from .losses import CombinedLoss, PhysicsLossHook, SupervisedLoss
from .metrics import Metrics, RegressionMetrics, default_metrics
from .metrics_cfg import build_metrics_from_cfg
from .multiadam import MultiAdam
from .multistart import (
    MultiRestartConfig,
    MultiRestartResult,
    MultiRestartTrainer,
    RestartResult,
)
from .normalizers import MinMaxScaler, Normalizer, StandardScaler
from .parallel import (
    AMPContext,
    CUDAPrefetcher,
    GradAccumConfig,
    GradAccumTrainer,
    SweepConfig,
    ThroughputMonitor,
    batched_inference,
    best_device,
    count_gpus,
    enable_gradient_checkpointing,
    gpu_info,
    maybe_compile,
    run_parallel_sweep,
    unwrap_model,
    wrap_data_parallel,
)
from .preprocess import PreprocessPipeline, SolverFeatureStep
from .self_scaled_qn import SelfScaledQuasiNewton
from .splits import SplitSpec, split_indices
from .surrogate_fabric import (
    Candidate,
    ConformalInterval,
    FabricBundle,
    Selection,
    TargetMetrics,
    ValidityEnvelope,
    default_candidates,
    register_family,
)
from .time_marching import TimeMarchingTrainer
from .trainer import TrainConfig, Trainer
from .two_phase import TwoPhaseConfig, TwoPhaseHistory, TwoPhaseTrainer, UnnormModel
from .weight_scheduler import (
    GradNormBalancer,
    LossRatioBalancer,
    NTKWeightBalancer,
    SelfAdaptiveWeights,
    WeightScheduler,
    WeightSchedulerConfig,
)

__all__ = [
    # Self-scaled quasi-Newton (BFGS / SSBFGS / SSBroyden, Urban et al. JCP 2025)
    "SelfScaledQuasiNewton",
    # MultiAdam: per-loss-term Adam moments (Yao et al., ICML 2023)
    "MultiAdam",
    # Training advisor
    "TrainingAdvisor",
    "Suggestion",
    "DiagnosticReport",
    "TwoPhaseConfig", "TwoPhaseHistory", "TwoPhaseTrainer", "UnnormModel",
    # Time-marching
    "TimeMarchingTrainer",
    # Distributed / DDP
    "DDPTrainerConfig",
    "DDPPINNTrainer",
    "is_distributed",
    "get_rank",
    "get_world_size",
    # Causal training
    "CausalWeightScheduler",
    "CausalPINNTrainer",
    # HPC
    "FSDPConfig", "wrap_fsdp",
    "wrap_zero_optimizer",
    "CUDAGraphModule",
    "register_powersgd_hook", "register_topk_hook",
    "TorchRunConfig", "SLURMConfig",
    "build_torchrun_cmd", "build_slurm_script",
    "ProfilerConfig", "PINNeAPPleProfiler",
    "AutoBatchSizeFinder",
    "SplitSpec",
    "split_indices",
    # Surrogate fabric: compare trained families per target on one held-out split. Its entry point
    # stays in the module (`surrogate_fabric.fit`) rather than as a bare `fit` in this namespace.
    "Candidate",
    "ConformalInterval",
    "FabricBundle",
    "Selection",
    "TargetMetrics",
    "ValidityEnvelope",
    "default_candidates",
    "register_family",
    "Normalizer",
    "StandardScaler",
    "MinMaxScaler",
    "PreprocessPipeline",
    "SolverFeatureStep",
    "Metrics",
    "RegressionMetrics",
    "CombinedLoss",
    "SupervisedLoss",
    "PhysicsLossHook",
    "EarlyStopping",
    "ModelCheckpoint",
    "Trainer",
    "TrainConfig",
    "default_metrics",
    "DataModule",
    "ItemAdapter", 
    "FnAdapter", 
    "AdaptedSequenceDataset",
    "RunLogger",
    "set_seed",
    "set_deterministic",
    "build_metrics_from_cfg",
    # Weight scheduling
    "WeightScheduler",
    "WeightSchedulerConfig",
    "SelfAdaptiveWeights",
    "GradNormBalancer",
    "LossRatioBalancer",
    "NTKWeightBalancer",
    # Advanced loss balancers
    "ReLoBRaLo",
    "SoftAdapt",
    "AugmentedLagrangian",
    "InverseDirichlet",
    "LRAnnealing",
    "PCGrad",
    "JointAdaptiveWeights",
    "AutoBalancer",
    "AutoBalancerConfig",
    "AutoPDEWeightCalibrator",
    # Multi-restart training
    "MultiRestartTrainer",
    "MultiRestartConfig",
    "MultiRestartResult",
    "RestartResult",
    # Multi-round L-BFGS fine-tuning
    "LBFGSFinetuneResult",
    "multi_round_lbfgs",
    # Adaptive collocation & data utilities
    "AdaptiveCollocationSampler",
    "AdaptiveCollocationConfig",
    "estimate_channel_scales",
    "filter_nan_rows",
    # Parallel / GPU
    "best_device",
    "count_gpus",
    "gpu_info",
    "maybe_compile",
    "AMPContext",
    "wrap_data_parallel",
    "unwrap_model",
    "CUDAPrefetcher",
    "GradAccumConfig",
    "GradAccumTrainer",
    "SweepConfig",
    "run_parallel_sweep",
    "AdaptiveSweepConfig",
    "run_adaptive_sweep",
    "batched_inference",
    "enable_gradient_checkpointing",
    "ThroughputMonitor",
]
