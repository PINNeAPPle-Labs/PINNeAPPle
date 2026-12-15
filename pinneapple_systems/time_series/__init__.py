# --- Adaptive selection / combination of forecasters (online, no look-ahead) ---
from .adaptive import AdaptiveForecaster, LagRegressorExpert, default_experts
from .audit.report import AuditReport, AuditSection
from .audit.tests import TSAuditor
from .baselines.naive import DriftForecaster, NaiveForecaster, SeasonalNaiveForecaster

# --- Classical statistical forecasters (statsmodels / pmdarima wrappers) ---
from .classical_wrappers import AutoARIMAForecaster, StatsmodelsARIMAForecaster
from .datamodule import TSDataModule

# --- Signal Decomposition ---
from .decomposition import FFTForecaster, FFTNNForecaster, HHTNNForecaster

# --- EDA ---
from .eda import (
    changepoint_plot,
    cross_correlation,
    plot_acf_pacf,
    plot_trend,
    power_spectrum,
    rga_matrix,
    rolling_statistics,
    stationarity_report,
    step_response,
    track_setpoint,
)
from .features.engineering import TSFeatureEngineer, rate_of_change, window_features

# --- Models ---
from .models import (
    CatBoostForecaster,
    ForecastModel,
    GPRForecaster,
    GRUForecaster,
    LightGBMForecaster,
    LSTMForecaster,
    MLPForecaster,
    NBeats,
    NBeatsConfig,
    RandomForestForecaster,
    RecurrentConfig,
    TCNConfig,
    TCNForecaster,
    TFTConfig,
    TFTForecaster,
    XGBoostForecaster,
)

# --- Preparation pipeline ---
from .preparation.imputer import TimeSeriesImputer
from .preparation.outliers import OutlierDetector
from .preparation.resampler import TimeSeriesResampler
from .problem import ForecastProblemSpec
from .registry import TSModelCatalog
from .spec import TimeSeriesSpec
from .validation.backtest import BacktestConfig, BacktestResult, BacktestRunner
from .validation.splitters import ExpandingWindowSplitter, RollingWindowSplitter, Split

# --- Pretrained foundation-model forecasters (optional: chronos/timesfm) ---
try:
    from .foundation_models import ChronosForecaster  # optional — needs chronos-forecasting
except ImportError:
    pass
try:
    from .foundation_models import TimesFMForecaster  # optional — needs timesfm
except ImportError:
    pass

# --- Tuning ---
from .tuning import ClassicalTuner, NeuralTuner, temporal_split

# --- Forecast Visualization ---
from .viz import (
    animate_rolling_forecast,
    plot_backtest,
    plot_forecast_horizon,
    plot_parity,
    plot_residuals,
    plot_rolling_forecast,
)

__all__ = [
    # Core
    "TimeSeriesSpec", "ForecastProblemSpec", "TSDataModule", "TSModelCatalog",
    # Adaptive forecasting
    "AdaptiveForecaster", "LagRegressorExpert", "default_experts",
    # Validation
    "Split", "ExpandingWindowSplitter", "RollingWindowSplitter",
    "BacktestRunner", "BacktestConfig", "BacktestResult",
    # Audit
    "TSAuditor", "AuditReport", "AuditSection",
    # Features
    "TSFeatureEngineer", "rate_of_change", "window_features",
    # Baselines
    "NaiveForecaster", "SeasonalNaiveForecaster", "DriftForecaster",
    # Classical statistical forecasters (statsmodels / pmdarima)
    "StatsmodelsARIMAForecaster", "AutoARIMAForecaster",
    # Preparation
    "TimeSeriesImputer", "OutlierDetector", "TimeSeriesResampler",
    # EDA
    "plot_trend", "track_setpoint", "rolling_statistics", "step_response",
    "power_spectrum", "plot_acf_pacf", "stationarity_report",
    "changepoint_plot", "cross_correlation", "rga_matrix",
    # Models — classical
    "ForecastModel",
    "XGBoostForecaster", "LightGBMForecaster", "RandomForestForecaster",
    "CatBoostForecaster", "GPRForecaster", "MLPForecaster",
    # Models — neural
    "RecurrentConfig", "LSTMForecaster", "GRUForecaster",
    "NBeatsConfig", "NBeats",
    "TCNConfig", "TCNForecaster",
    "TFTConfig", "TFTForecaster",
    # Decomposition
    "FFTForecaster", "FFTNNForecaster", "HHTNNForecaster",
    # Tuning
    "ClassicalTuner", "NeuralTuner", "temporal_split",
    # Visualization
    "plot_rolling_forecast", "plot_forecast_horizon",
    "plot_parity", "plot_residuals", "plot_backtest",
    "animate_rolling_forecast",
]
