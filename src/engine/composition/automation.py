"""Parameter automation curves and beat-synced sidechain pump for progressive electronic music."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from engine.core.types import AudioArray
from engine.synthesis.filters import MoogLadder


# ---------------------------------------------------------------------------
# 1. Automation curves
# ---------------------------------------------------------------------------


def linear_ramp(start: float, end: float, num_samples: int) -> AudioArray:
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)
    return np.linspace(start, end, num_samples, dtype=np.float32)


def exp_ramp(
    start: float, end: float, num_samples: int, curve: float = 2.0
) -> AudioArray:
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)
    t = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    shaped = np.power(t, curve)
    out = start + (end - start) * shaped
    return out.astype(np.float32)


def log_ramp(start: float, end: float, num_samples: int) -> AudioArray:
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)
    if start <= 0.0 or end <= 0.0:
        return linear_ramp(start, end, num_samples)
    log_start = math.log(start)
    log_end = math.log(end)
    t = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    out = np.exp(log_start + (log_end - log_start) * t)
    return out.astype(np.float32)


def lfo(
    rate_hz: float,
    depth: float,
    center: float,
    num_samples: int,
    sr: int,
    shape: str = "sine",
) -> AudioArray:
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)
    phase = np.linspace(0.0, rate_hz * num_samples / sr, num_samples, endpoint=False, dtype=np.float64)

    if shape == "sine":
        wave = np.sin(2.0 * np.pi * phase)
    elif shape == "tri":
        wave = 2.0 * np.abs(2.0 * (phase % 1.0) - 1.0) - 1.0
    elif shape == "saw":
        wave = 2.0 * (phase % 1.0) - 1.0
    else:
        raise ValueError(f"Unknown LFO shape {shape!r}. Must be 'sine', 'tri', or 'saw'.")

    out = center + depth * wave
    return out.astype(np.float32)


def s_curve(start: float, end: float, num_samples: int) -> AudioArray:
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)
    t = np.linspace(-6.0, 6.0, num_samples, dtype=np.float64)
    sigmoid = 1.0 / (1.0 + np.exp(-t))
    # Normalise to exactly [0, 1] (compensate for sigmoid never reaching 0/1).
    s_min = sigmoid[0]
    s_max = sigmoid[-1]
    normalised = (sigmoid - s_min) / (s_max - s_min)
    out = start + (end - start) * normalised
    return out.astype(np.float32)


def breakpoints(
    points: Sequence[tuple[float, float]], num_samples: int
) -> AudioArray:
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)
    if len(points) == 0:
        return np.zeros(num_samples, dtype=np.float32)
    if len(points) == 1:
        return np.full(num_samples, points[0][1], dtype=np.float32)

    sorted_pts = sorted(points, key=lambda p: p[0])
    positions = np.array([p[0] for p in sorted_pts], dtype=np.float64)
    values = np.array([p[1] for p in sorted_pts], dtype=np.float64)

    # Map positions (0-1) to sample indices.
    sample_positions = positions * (num_samples - 1)
    x = np.arange(num_samples, dtype=np.float64)
    out = np.interp(x, sample_positions, values)
    return out.astype(np.float32)


def concat(*curves: AudioArray) -> AudioArray:
    if len(curves) == 0:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(curves).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Sidechain pump
# ---------------------------------------------------------------------------


def sidechain_pump(
    bpm: float,
    num_samples: int,
    sr: int,
    beats_per_duck: float = 1.0,
    depth_db: float = -8.0,
    attack_frac: float = 0.01,
    release_frac: float = 0.7,
    shape: str = "exp",
) -> AudioArray:
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)

    samples_per_beat = 60.0 / bpm * sr
    duck_len = int(round(samples_per_beat * beats_per_duck))
    if duck_len <= 0:
        return np.ones(num_samples, dtype=np.float32)

    # Convert depth from dB to linear gain floor.
    floor = 10.0 ** (depth_db / 20.0)

    attack_samples = max(1, int(round(duck_len * attack_frac)))
    release_samples = max(1, int(round(duck_len * release_frac)))
    hold_samples = max(0, duck_len - attack_samples - release_samples)

    # Build one cycle of the pump envelope.
    # Attack: ramp from 1.0 down to floor.
    attack = np.linspace(1.0, floor, attack_samples, dtype=np.float64)

    # Release: ramp from floor back up to 1.0.
    t = np.linspace(0.0, 1.0, release_samples, dtype=np.float64)
    if shape == "exp":
        release = floor + (1.0 - floor) * (1.0 - np.exp(-4.0 * t)) / (1.0 - math.exp(-4.0))
    elif shape == "linear":
        release = floor + (1.0 - floor) * t
    elif shape == "half_sine":
        release = floor + (1.0 - floor) * np.sin(t * np.pi / 2.0)
    else:
        raise ValueError(f"Unknown sidechain shape {shape!r}. Must be 'exp', 'linear', or 'half_sine'.")

    # Hold at 1.0 for the remainder of the beat.
    hold = np.ones(hold_samples, dtype=np.float64)

    one_cycle = np.concatenate([attack, release, hold])

    # Tile to cover the full buffer.
    repeats = (num_samples + len(one_cycle) - 1) // len(one_cycle)
    envelope = np.tile(one_cycle, repeats)[:num_samples]

    return envelope.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. FilterSweep helper
# ---------------------------------------------------------------------------


def filter_sweep(
    audio: AudioArray,
    sr: int,
    start_hz: float,
    end_hz: float,
    num_samples: int,
    resonance: float = 0.3,
    curve: str = "log",
) -> AudioArray:
    if curve == "log":
        cutoff = log_ramp(start_hz, end_hz, num_samples)
    elif curve == "linear":
        cutoff = linear_ramp(start_hz, end_hz, num_samples)
    elif curve == "exp":
        cutoff = exp_ramp(start_hz, end_hz, num_samples)
    elif curve == "s":
        cutoff = s_curve(start_hz, end_hz, num_samples)
    else:
        raise ValueError(f"Unknown curve {curve!r}. Must be 'log', 'linear', 'exp', or 's'.")

    # Truncate or pad audio to num_samples.
    if len(audio) > num_samples:
        audio = audio[:num_samples]
    elif len(audio) < num_samples:
        audio = np.pad(audio, (0, num_samples - len(audio))).astype(np.float32)

    filt = MoogLadder(sample_rate=sr)
    return filt.process(audio, cutoff_hz=cutoff, resonance=resonance)
