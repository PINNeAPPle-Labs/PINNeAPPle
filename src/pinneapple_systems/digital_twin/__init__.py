"""pinneapple_digital_twin — Digital twins built on top of pinneapple surrogate models.

Key capabilities
----------------
- Build a twin from an operating record: structure selection, calibration, out-of-sample validation, validity
  envelope and a portable ``twin.json`` that answers scenarios without the dataset (``builder``).
- Wrap any trained model (PINN, GNN, DeepONet, FNO, …) as a digital twin.
- Ingest real-time sensor data from MQTT, Kafka, REST APIs, files, or mocks.
- Fuse predictions with observations using Kalman-family filters (EKF, EnKF).
- Detect anomalies via threshold, z-score, and Mahalanobis distance checks.
- Maintain rolling history of state estimates.
- Callback hooks for custom monitoring / dashboards.

Quick start
-----------
>>> from pinneapple_systems.digital_twin import DigitalTwin, build_digital_twin
>>> from pinneapple_systems.digital_twin.io import MockStream
>>> import numpy as np

>>> model = ...  # your trained surrogate model
>>> dt = build_digital_twin(model, field_names=["u", "v", "p"])
>>> stream = MockStream(
...     "inlet", ["u", "v"],
...     lambda t: {"u": 1.0 + 0.1 * np.sin(t), "v": 0.0},
...     coords={"x": 0.0, "y": 0.5},
... )
>>> dt.add_stream(stream)
>>> x = np.linspace(0, 1, 200)
>>> y = np.linspace(0, 1, 200)
>>> xx, yy = np.meshgrid(x, y)
>>> dt.set_domain_coords({"x": xx.ravel(), "y": yy.ravel()})
>>> with dt:
...     import time; time.sleep(5)   # twin runs for 5 s
... print(dt.state.fields["u"].mean())
"""

from .api import VERBS, Twin, TwinIncomplete
from .assimilation import EnsembleKalmanFilter, ExtendedKalmanFilter
from .builder import (
    STRUCTURES,
    Structure,
    TwinPackage,
    TwinPrediction,
    ValidationMetrics,
    ValidityEnvelope,
    build_twin,
    load_twin,
)
from .conditioning import (
    PROFILES,
    ConditionedSample,
    SignalProfile,
    StreamingConditioner,
    TelemetryConditioner,
)
from .ingest import (
    Aligned,
    Capability,
    Drift,
    Grid,
    Reading,
    align,
    capabilities,
    correct_drift,
    detect_drift,
    ingest,
    summarise,
)
from .io import (
    BaseStream,
    FileWatchStream,
    HTTPPollStream,
    KafkaStream,
    MockStream,
    ModbusStream,
    MQTTStream,
    OPCUAStream,
    Sensor,
    SensorRegistry,
)
from .maintenance import (
    Alert,
    AuditTrail,
    Calibration,
    ChronologicalEvaluation,
    DegradationState,
    MaintenanceReport,
    MonitorConfig,
    MonitorStep,
    PumpConditionMonitor,
    PumpSpec,
    RULView,
    SensorRecord,
    WearTruth,
    calibrate,
    evaluate_chronological,
    example_pump,
    simulate_pump_wear,
)
from .monitoring import (
    AnomalyEvent,
    AnomalyMonitor,
    MahalanobisDetector,
    ThresholdDetector,
    ZScoreDetector,
)
from .prognostics import (
    HealthIndicatorHistory,
    RULEstimate,
    estimate_rul,
    estimate_rul_from_twin,
)
from .realtime_pipeline import (
    LatencyBudgetExceeded,
    LatencyStats,
    RealtimePipeline,
    RealtimePipelineConfig,
)
from .signal_reconstruction import (
    ReconstructionResult,
    SignalReconstructor,
    reconstruct_interpolate,
    reconstruct_model_based,
    reconstruct_spectral,
    reconstruct_ssa,
    reconstruct_wavelet,
)
from .state import Observation, SystemState
from .twin import DigitalTwin, DigitalTwinConfig, build_digital_twin

__all__ = [
    # causal telemetry conditioning
    "ConditionedSample", "PROFILES", "SignalProfile", "StreamingConditioner", "TelemetryConditioner",
    # the lifecycle on one object: create/update/predict/simulate/visualize/validate/save/load
    "Twin", "TwinIncomplete", "VERBS",
    # ingestion: grid alignment, provenance of every value, drift, protocol probe
    "Aligned", "Capability", "Drift", "Grid", "Reading",
    "align", "capabilities", "correct_drift", "detect_drift", "ingest", "summarise",
    # Core
    "DigitalTwin",
    "DigitalTwinConfig",
    "build_digital_twin",
    # Construction: structure, calibration, envelope, portable package
    "build_twin",
    "load_twin",
    "Structure",
    "STRUCTURES",
    "TwinPackage",
    "TwinPrediction",
    "ValidationMetrics",
    "ValidityEnvelope",
    # State
    "SystemState",
    "Observation",
    # I/O
    "Sensor",
    "SensorRegistry",
    "BaseStream",
    "FileWatchStream",
    "MQTTStream",
    "HTTPPollStream",
    "KafkaStream",
    "OPCUAStream",
    "ModbusStream",
    "MockStream",
    # Assimilation
    "ExtendedKalmanFilter",
    "EnsembleKalmanFilter",
    # Monitoring
    "AnomalyEvent",
    "AnomalyMonitor",
    "ThresholdDetector",
    "ZScoreDetector",
    "MahalanobisDetector",
    # Real-time pipeline
    "RealtimePipeline",
    "RealtimePipelineConfig",
    "LatencyStats",
    "LatencyBudgetExceeded",
    # Signal reconstruction
    "SignalReconstructor",
    "ReconstructionResult",
    "reconstruct_spectral",
    "reconstruct_ssa",
    "reconstruct_wavelet",
    "reconstruct_interpolate",
    "reconstruct_model_based",
    # Prognostics / predictive maintenance
    "HealthIndicatorHistory",
    "RULEstimate",
    "estimate_rul",
    "estimate_rul_from_twin",
    # Predictive maintenance / condition monitoring
    "Alert",
    "AuditTrail",
    "Calibration",
    "ChronologicalEvaluation",
    "DegradationState",
    "MaintenanceReport",
    "MonitorConfig",
    "MonitorStep",
    "PumpConditionMonitor",
    "PumpSpec",
    "RULView",
    "SensorRecord",
    "WearTruth",
    "calibrate",
    "evaluate_chronological",
    "example_pump",
    "simulate_pump_wear",
]
