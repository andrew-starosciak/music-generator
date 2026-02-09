"""music-engine -- programmatic music composition, synthesis, effects, and mixing."""

__version__ = "0.1.0"

from engine.core.config import EngineConfig
from engine.core.types import AudioBuffer, Note, Pattern, FrequencyRange

__all__ = [
    "EngineConfig",
    "AudioBuffer",
    "Note",
    "Pattern",
    "FrequencyRange",
]
