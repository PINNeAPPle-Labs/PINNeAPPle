from .two_phase import TwoPhaseConfig, TwoPhaseHistory, TwoPhaseTrainer, UnnormModel
from .time_marching import TimeMarchingTrainer
from .distributed import (
    DDPTrainerConfig,
    DDPPINNTrainer,
    is_distributed,
    get_rank,
    get_world_size,
)
from .causal import CausalWeightScheduler, CausalPINNTrainer
from .hpc import (
    FSDPConfig, wrap_fsdp,
    wrap_zero_optimizer,
    CUDAGraphModule,
    register_powersgd_hook, register_topk_hook,
    TorchRunConfig, SLURMConfig,
    build_torchrun_cmd, build_slurm_script,
    ProfilerConfig, PINNeAPPleProfiler,
    AutoBatchSizeFinder,
)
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
from .normalizers import Normalizer, StandardScaler, MinMaxScaler
from .preprocess import PreprocessPipeline, SolverFeatureStep
from .metrics import Metrics, RegressionMetrics, default_metrics
from .losses import CombinedLoss, SupervisedLoss, PhysicsLossHook
from .callbacks import EarlyStopping, ModelCheckpoint
from .trainer import Trainer, TrainConfig
from .datamodule import DataModule, ItemAdapter, FnAdapter, AdaptedSequenceDataset
from .audit import RunLogger, set_seed, set_deterministic
from .advisor import TrainingAdvisor, Suggestion, DiagnosticReport
from .metrics_cfg import build_metrics_from_cfg
from .weight_scheduler import (
    WeightScheduler,
    WeightSchedulerConfig,
    SelfAdaptiveWeights,
    GradNormBalancer,
    LossRatioBalancer,
    NTKWeightBalancer,
)
from .loss_balancer import (
    ReLoBRaLo,
    SoftAdapt,
    AugmentedLagrangian,
    InverseDirichlet,
    LRAnnealing,
    PCGrad,
    JointAdaptiveWeights,
    AutoBalancer,
    AutoBalancerConfig,
    AutoPDEWeightCalibrator,
)
from .multistart import (
    MultiRestartTrainer,
    MultiRestartConfig,
    MultiRestartResult,
    RestartResult,
)
from .collocation import (
    AdaptiveCollocationSampler,
    AdaptiveCollocationConfig,
    estimate_channel_scales,
    filter_nan_rows,
)
from .parallel import (
    best_device,
    count_gpus,
    gpu_info,
    maybe_compile,
    AMPContext,
    wrap_data_parallel,
    unwrap_model,
    CUDAPrefetcher,
    GradAccumConfig,
    GradAccumTrainer,
    SweepConfig,
    run_parallel_sweep,
    batched_inference,
    enable_gradient_checkpointing,
    ThroughputMonitor,
)
from .adaptive_sweep import AdaptiveSweepConfig, run_adaptive_sweep
from .lbfgs_finetune import LBFGSFinetuneResult, multi_round_lbfgs
from .self_scaled_qn import SelfScaledQuasiNewton
from .multiadam import MultiAdam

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
