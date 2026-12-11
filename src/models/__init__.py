"""PyTorch EEG forecasting models and shared model registry (4 Branch A / B architectures)."""

from src.models.cnn_bilstm import (
    CNNBiLSTMConfig,
    CNNBiLSTMEntropyModel,
    SamePadConv1d,
    TemporalInputDropout,
    compute_tf_same_pad_1d,
)
from src.models.cnn_tcn import (
    DilatedSeparableResidualBlock,
    FlexiblePadConv1d,
    MultiScaleCNNTCNConfig,
    MultiScaleCNNTCNModel,
)
from src.models.cnn_transformer import (
    CNNTemporalTransformerConfig,
    CNNTemporalTransformerModel,
)
from src.models.eeg_vit import (
    LightweightEEGViTConfig,
    LightweightEEGViTModel,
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
    "CNNTemporalTransformerConfig",
    "CNNTemporalTransformerModel",
    "DilatedSeparableResidualBlock",
    "FlexiblePadConv1d",
    "LightweightEEGViTConfig",
    "LightweightEEGViTModel",
    "ModelForwardOutput",
    "MultiScaleCNNTCNConfig",
    "MultiScaleCNNTCNModel",
    "SamePadConv1d",
    "TemporalInputDropout",
    "build_model_from_config",
    "compute_tf_same_pad_1d",
    "list_registered_models",
    "register_model",
]
