"""Core module -- shared types, constants, and configuration."""

from engine.core.config import EngineConfig
from engine.core.types import (
    AudioArray,
    AudioBuffer,
    Note,
    Pattern,
    FrequencyRange,
    SUB_RANGE,
    MID_BASS_RANGE,
    TOP_RANGE,
)

__all__ = [
    "EngineConfig",
    "AudioArray",
    "AudioBuffer",
    "Note",
    "Pattern",
    "FrequencyRange",
    "SUB_RANGE",
    "MID_BASS_RANGE",
    "TOP_RANGE",
]
