"""PyTorch EEG forecasting models and shared model registry."""

from src.models.cnn_bilstm import (
    CNNBiLSTMConfig,
    CNNBiLSTMEntropyModel,
    SamePadConv1d,
    TemporalInputDropout,
    compute_tf_same_pad_1d,
)
from src.models.registry import (
    BaseEEGForecastingModel,
    ModelForwardOutput,
    build_model_from_config,
    list_registered_models,
    register_model,
)

__all__ = [
    "BaseEEGForecastingModel",
    "CNNBiLSTMConfig",
    "CNNBiLSTMEntropyModel",
    "ModelForwardOutput",
    "SamePadConv1d",
    "TemporalInputDropout",
    "build_model_from_config",
    "compute_tf_same_pad_1d",
    "list_registered_models",
    "register_model",
]
