"""Phase 06 Branch B causal real-time streaming inference, past-only threshold adaptation & demo viz."""

from src.streaming.demo_viz import render_streaming_replay_demo
from src.streaming.engine import (
    CANONICAL_FIVE_BANDS_HZ,
    FORBIDDEN_ORACLE_FIELDS,
    STREAM_CHECKPOINT_SCHEMA_VERSION,
    CausalStreamingEngine,
    CausalStreamingEngineConfig,
    NoOracleViolationError,
    RawEEGStreamPacket,
    StreamCheckpointIntegrityError,
    StreamGenerationCheckpointManager,
    StreamingDecisionRecord,
    StreamingStageLatency,
    TrainedFoldContractError,
    assert_no_oracle_fields,
    run_streaming_benchmark,
    summarize_streaming_benchmark,
)
from src.streaming.online_threshold import (
    OnlineThresholdConfig,
    PastOnlyAdaptiveThresholdController,
    ThresholdUpdateReceipt,
)

__all__ = [
    "CANONICAL_FIVE_BANDS_HZ",
    "FORBIDDEN_ORACLE_FIELDS",
    "STREAM_CHECKPOINT_SCHEMA_VERSION",
    "CausalStreamingEngine",
    "CausalStreamingEngineConfig",
    "NoOracleViolationError",
    "OnlineThresholdConfig",
    "PastOnlyAdaptiveThresholdController",
    "RawEEGStreamPacket",
    "StreamCheckpointIntegrityError",
    "StreamGenerationCheckpointManager",
    "StreamingDecisionRecord",
    "StreamingStageLatency",
    "ThresholdUpdateReceipt",
    "TrainedFoldContractError",
    "assert_no_oracle_fields",
    "render_streaming_replay_demo",
    "run_streaming_benchmark",
    "summarize_streaming_benchmark",
]
