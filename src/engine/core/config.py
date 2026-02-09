"""Engine-wide configuration and audio format constants."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class AudioFormat(StrEnum):
    """Supported audio file formats."""

    WAV = "wav"
    FLAC = "flac"
    OGG = "ogg"
    MP3 = "mp3"
    AIFF = "aiff"


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_SAMPLE_RATE: Final[int] = 44100
DEFAULT_BUFFER_SIZE: Final[int] = 512
DEFAULT_BIT_DEPTH: Final[int] = 24
DEFAULT_CHANNELS: Final[int] = 2

DEFAULT_BPM: Final[float] = 120.0
DEFAULT_TIME_SIGNATURE: Final[tuple[int, int]] = (4, 4)

DEFAULT_AUDIO_FORMAT: Final[AudioFormat] = AudioFormat.WAV


# ---------------------------------------------------------------------------
# Engine configuration
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class EngineConfig:
    """Central configuration for the music engine."""

    sample_rate: int = DEFAULT_SAMPLE_RATE
    buffer_size: int = DEFAULT_BUFFER_SIZE
    bit_depth: int = DEFAULT_BIT_DEPTH
    channels: int = DEFAULT_CHANNELS

    bpm: float = DEFAULT_BPM
    time_signature: tuple[int, int] = DEFAULT_TIME_SIGNATURE

    audio_format: AudioFormat = DEFAULT_AUDIO_FORMAT

    @property
    def samples_per_beat(self) -> float:
        """Number of samples in one beat at the current BPM."""
        return 60.0 / self.bpm * self.sample_rate

    @property
    def samples_per_bar(self) -> float:
        """Number of samples in one bar given the current time signature and BPM."""
        beats_per_bar, _ = self.time_signature
        return self.samples_per_beat * beats_per_bar
