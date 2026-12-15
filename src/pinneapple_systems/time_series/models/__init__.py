from .classical import (
    CatBoostForecaster,
    ForecastModel,
    GPRForecaster,
    LightGBMForecaster,
    MLPForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
)
from .nbeats import NBeats, NBeatsConfig
from .recurrent import GRUForecaster, LSTMForecaster, RecurrentConfig
from .tcn import TCNConfig, TCNForecaster
from .tft import TFTConfig, TFTForecaster

try:
    from .fno_forecaster import FNOForecaster  # optional — needs neuralop
except ImportError:
    pass

__all__ = [
    "ForecastModel",
    "XGBoostForecaster", "LightGBMForecaster", "RandomForestForecaster",
    "CatBoostForecaster", "GPRForecaster", "MLPForecaster",
    "RecurrentConfig", "LSTMForecaster", "GRUForecaster",
    "NBeatsConfig", "NBeats",
    "TCNConfig", "TCNForecaster",
    "TFTConfig", "TFTForecaster",
]
