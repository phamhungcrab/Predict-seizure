"""Model registry and shared base contract for Phase 03–06 PyTorch EEG forecasting architectures.

Defines:
  - `ModelForwardOutput`: structured dual output `(urgency, logits)` of shape `[B]`.
  - `BaseEEGForecastingModel`: abstract `nn.Module` contract with `model_id`, `forward()`,
    and `architecture_summary()`.
  - `register_model(model_id)` & `build_model_from_config(model_cfg)` supporting `"cnn_bilstm"`
    in Phase 03 and extensible to the remaining Branch A / Branch B architectures in Phases 05–06.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping, NamedTuple

import torch
import torch.nn as nn


class ModelForwardOutput(NamedTuple):
    """Canonical model forward contract separating bounded urgency from raw pre-sigmoid logits.

    Attributes:
        urgency: Continuous seizure urgency probability in `(0, 1)`, shape `[B]`, float32/autocast.
        logits: Raw pre-sigmoid logits, shape `[B]`, enabling numerically stable `from_logits=True`
            loss computation (including under AMP FP16/BF16) and downstream Platt/temperature scaling.
    """

    urgency: torch.Tensor
    logits: torch.Tensor


class BaseEEGForecastingModel(nn.Module, ABC):
    """Shared base interface for all Branch A and Branch B PyTorch EEG forecasting models."""

    model_id: str = "base_eeg_model"

    @abstractmethod
    def forward(self, x_temporal: torch.Tensor, x_entropy: torch.Tensor) -> ModelForwardOutput:
        """Compute bounded urgency probabilities and raw logits from temporal + entropy streams."""

    @abstractmethod
    def architecture_summary(
        self,
        time_steps: int,
        n_bands: int,
        n_channels: int,
    ) -> dict[str, Any]:
        """Return exact layer-by-layer shape, parameter count, and initialization audit summary."""


ModelBuilderFn = Callable[[Mapping[str, Any]], BaseEEGForecastingModel]
_MODEL_REGISTRY: dict[str, ModelBuilderFn] = {}


def register_model(model_id: str) -> Callable[[type[BaseEEGForecastingModel] | ModelBuilderFn], Any]:
    """Decorator registering a `BaseEEGForecastingModel` class or factory under `model_id`."""
    key = model_id.strip().lower()
    if not key:
        raise ValueError("model_id must be a non-empty string.")

    def _decorator(obj: type[BaseEEGForecastingModel] | ModelBuilderFn) -> Any:
        if isinstance(obj, type) and issubclass(obj, BaseEEGForecastingModel):
            obj.model_id = key
            if hasattr(obj, "from_config") and callable(getattr(obj, "from_config")):
                builder: ModelBuilderFn = getattr(obj, "from_config")
            else:
                def _default_builder(cfg: Mapping[str, Any], _cls: type[BaseEEGForecastingModel] = obj) -> BaseEEGForecastingModel:
                    kwargs = {k: v for k, v in cfg.items() if k != "model_id"}
                    return _cls(**kwargs)

                builder = _default_builder
        elif callable(obj):
            builder = obj
        else:
            raise TypeError(f"Registered object for '{key}' must be a BaseEEGForecastingModel subclass or callable.")

        _MODEL_REGISTRY[key] = builder
        return obj

    return _decorator


def list_registered_models() -> tuple[str, ...]:
    """Return sorted tuple of all registered model IDs."""
    return tuple(sorted(_MODEL_REGISTRY.keys()))


def build_model_from_config(model_cfg: Mapping[str, Any]) -> BaseEEGForecastingModel:
    """Instantiate a registered EEG forecasting model from a config mapping containing `model_id`."""
    if not isinstance(model_cfg, Mapping):
        raise TypeError(f"model_cfg must be a Mapping, got {type(model_cfg).__name__}.")
    raw_id = model_cfg.get("model_id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError("model_cfg must include a non-empty string 'model_id'.")
    key = raw_id.strip().lower()
    if key not in _MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model_id '{raw_id}'. Registered models: {list_registered_models()}."
        )
    model = _MODEL_REGISTRY[key](model_cfg)
    if not isinstance(model, BaseEEGForecastingModel):
        raise TypeError(
            f"Builder for '{key}' returned {type(model).__name__}, expected BaseEEGForecastingModel."
        )
    return model
