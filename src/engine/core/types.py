"""Shared type definitions used across the engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Low-level type aliases
# ---------------------------------------------------------------------------

AudioArray = NDArray[np.float32]
"""A raw audio signal represented as a numpy float32 array.

Shape conventions:
    mono  -- (num_samples,)
    multi -- (channels, num_samples)
"""


# ---------------------------------------------------------------------------
# AudioBuffer -- array wrapper carrying sample-rate metadata
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class AudioBuffer:
    """An audio buffer that pairs sample data with its sample rate.

    Parameters
    ----------
    data:
        The underlying audio samples as a float32 numpy array.
    sample_rate:
        The sample rate in Hz (e.g. 44100).
    """

    data: AudioArray
    sample_rate: int

    # -- convenience properties ------------------------------------------------

    @property
    def num_samples(self) -> int:
        """Total number of samples (last axis)."""
        return int(self.data.shape[-1])

    @property
    def duration(self) -> float:
        """Duration of the buffer in seconds."""
        return self.num_samples / self.sample_rate

    @property
    def channels(self) -> int:
        """Number of channels (1 for mono)."""
        if self.data.ndim == 1:
            return 1
        return int(self.data.shape[0])

    # -- dunder helpers --------------------------------------------------------

    def __len__(self) -> int:
        return self.num_samples

    def __repr__(self) -> str:
        return (
            f"AudioBuffer(channels={self.channels}, "
            f"samples={self.num_samples}, "
            f"sr={self.sample_rate}, "
            f"duration={self.duration:.3f}s)"
        )


# ---------------------------------------------------------------------------
# Note / Pattern
# ---------------------------------------------------------------------------

@dataclass(slots=True, frozen=True)
class Note:
    """A single MIDI-style note event.

    Parameters
    ----------
    pitch:
        MIDI note number (0--127).
    velocity:
        Note velocity (0--127).
    start:
        Onset time in beats (float).
    duration:
        Duration in beats (float).
    channel:
        MIDI channel (0--15).
    """

    pitch: int
    velocity: int = 100
    start: float = 0.0
    duration: float = 1.0
    channel: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.pitch <= 127:
            raise ValueError(f"pitch must be 0--127, got {self.pitch}")
        if not 0 <= self.velocity <= 127:
            raise ValueError(f"velocity must be 0--127, got {self.velocity}")
        if self.duration <= 0:
            raise ValueError(f"duration must be positive, got {self.duration}")

    @property
    def end(self) -> float:
        """Beat position at which the note ends."""
        return self.start + self.duration


Pattern = Sequence[Note]
"""An ordered collection of notes (a musical phrase / pattern)."""


# ---------------------------------------------------------------------------
# Frequency ranges
# ---------------------------------------------------------------------------

class FrequencyRange(NamedTuple):
    """A frequency band defined by a low and high bound in Hz."""

    low: float
    high: float

    def __contains__(self, freq: object) -> bool:  # type: ignore[override]
        if not isinstance(freq, (int, float)):
            return NotImplemented
        return self.low <= freq <= self.high


# Standard band definitions
SUB_RANGE = FrequencyRange(low=30.0, high=80.0)
"""Sub-bass band: 30 -- 80 Hz."""

MID_BASS_RANGE = FrequencyRange(low=80.0, high=400.0)
"""Mid-bass band: 80 -- 400 Hz."""

TOP_RANGE = FrequencyRange(low=400.0, high=20000.0)
"""Top / mid-high band: 400 Hz +."""
