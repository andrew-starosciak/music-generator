"""ADSR envelope generator for note shaping.

Generates attack-decay-sustain-release amplitude envelopes and applies
them to audio buffers.  Includes presets tuned for common bass and
percussion sounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.core.types import AudioArray


# ---------------------------------------------------------------------------
# ADSREnvelope dataclass
# ---------------------------------------------------------------------------


@dataclass
class ADSREnvelope:
    """Parameters for an Attack-Decay-Sustain-Release envelope.

    All time values are in seconds; *sustain* is a level (0--1).

    Parameters
    ----------
    attack:
        Time to ramp from 0 to 1.0.
    decay:
        Time to ramp from 1.0 down to the *sustain* level.
    sustain:
        Steady-state amplitude level (0.0 -- 1.0).
    release:
        Time to ramp from *sustain* down to 0 after the note ends.
    """

    attack: float = 0.01
    decay: float = 0.1
    sustain: float = 0.7
    release: float = 0.2


# ---------------------------------------------------------------------------
# Envelope rendering
# ---------------------------------------------------------------------------


def _ramp(
    start: float,
    end: float,
    num_samples: int,
    curve: str,
) -> AudioArray:
    """Generate a ramp from *start* to *end* over *num_samples*.

    Parameters
    ----------
    start, end:
        Start and end amplitude values.
    num_samples:
        Length of the ramp in samples.
    curve:
        ``"linear"`` for a straight line, ``"exponential"`` for a
        ``1 - e^{-5t}`` style curve (fast initial movement that levels
        off naturally).
    """
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)

    t = np.linspace(0.0, 1.0, num_samples, endpoint=False, dtype=np.float64)

    if curve == "exponential":
        # Fast-rise / fast-fall shape: most of the travel happens in the
        # first ~40 % of the segment, then gently approaches the target.
        shape = 1.0 - np.exp(-5.0 * t)
        # Normalise so that shape spans exactly [0, 1] over the segment.
        shape /= shape[-1] if shape[-1] != 0 else 1.0
    else:
        # Linear ramp.
        shape = t

    ramp = start + (end - start) * shape
    return ramp.astype(np.float32)


def render_adsr(
    envelope: ADSREnvelope,
    note_duration: float,
    sample_rate: int = 44100,
    curve: str = "exponential",
) -> AudioArray:
    """Render an ADSR envelope to a sample-accurate float32 array.

    Parameters
    ----------
    envelope:
        ADSR parameter set.
    note_duration:
        How long the note is held (in seconds) before release begins.
        The total output length is ``note_duration + envelope.release``.
    sample_rate:
        Sample rate in Hz.
    curve:
        ``"linear"`` for straight ramps or ``"exponential"`` for
        natural-sounding ``1 - e^{-5t/duration}`` curves.

    Returns
    -------
    AudioArray
        Envelope curve with shape ``(total_samples,)`` and dtype
        ``float32``.
    """
    attack_samples = int(round(envelope.attack * sample_rate))
    decay_samples = int(round(envelope.decay * sample_rate))
    release_samples = int(round(envelope.release * sample_rate))
    total_note_samples = int(round(note_duration * sample_rate))

    # Sustain fills whatever is left of the note after attack + decay.
    sustain_samples = max(0, total_note_samples - attack_samples - decay_samples)

    # Build each segment.
    attack_seg = _ramp(0.0, 1.0, attack_samples, curve)
    decay_seg = _ramp(1.0, envelope.sustain, decay_samples, curve)
    sustain_seg = np.full(sustain_samples, envelope.sustain, dtype=np.float32)
    release_seg = _ramp(envelope.sustain, 0.0, release_samples, curve)

    return np.concatenate(
        [attack_seg, decay_seg, sustain_seg, release_seg]
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Envelope application
# ---------------------------------------------------------------------------


def apply_envelope(audio: AudioArray, envelope_data: AudioArray) -> AudioArray:
    """Multiply *audio* by *envelope_data*, handling length mismatches.

    If *audio* is longer than *envelope_data*, the envelope is zero-padded
    (silence after release).  If shorter, the envelope is truncated.

    Parameters
    ----------
    audio:
        Input signal.
    envelope_data:
        Amplitude envelope (same sample rate assumed).

    Returns
    -------
    AudioArray
        Shaped signal with the same length as *audio*.
    """
    audio_len = len(audio)
    env_len = len(envelope_data)

    if env_len < audio_len:
        envelope_data = np.pad(
            envelope_data, (0, audio_len - env_len), mode="constant"
        ).astype(np.float32)
    elif env_len > audio_len:
        envelope_data = envelope_data[:audio_len]

    return (audio * envelope_data).astype(np.float32)


# ---------------------------------------------------------------------------
# Bass presets
# ---------------------------------------------------------------------------

BASS_PLUCK = ADSREnvelope(attack=0.005, decay=0.15, sustain=0.4, release=0.3)
"""Punchy plucked bass -- fast attack, moderate decay to a mid sustain."""

BASS_PAD = ADSREnvelope(attack=0.1, decay=0.2, sustain=0.8, release=0.5)
"""Smooth, evolving bass pad with slow attack and long release."""

BASS_STAB = ADSREnvelope(attack=0.001, decay=0.08, sustain=0.0, release=0.05)
"""Short percussive stab -- instant attack, fast decay to silence."""

SUB_BASS = ADSREnvelope(attack=0.01, decay=0.05, sustain=1.0, release=0.1)
"""Clean sub-bass -- quick onset, full sustain, short release."""

KICK_ENV = ADSREnvelope(attack=0.001, decay=0.15, sustain=0.0, release=0.01)
"""Kick drum envelope -- near-instant attack and decay, no sustain."""

# ---------------------------------------------------------------------------
# Progressive house presets
# ---------------------------------------------------------------------------

PROG_PAD = ADSREnvelope(attack=0.200, decay=0.300, sustain=0.85, release=0.800)
"""Progressive house pad -- slow attack, high sustain, long release."""

PROG_PLUCK = ADSREnvelope(attack=0.001, decay=0.150, sustain=0.0, release=0.050)
"""Progressive house pluck -- instant attack, fast decay to silence."""

PROG_BASS = ADSREnvelope(attack=0.005, decay=0.050, sustain=0.9, release=0.100)
"""Progressive house bass -- fast onset, high sustain for driving bass lines."""
