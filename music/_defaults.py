"""Deep bass production defaults.

These are starting points, not constraints. Override anything per-track.
"""

from __future__ import annotations

import numpy as np

from engine.synthesis.trap808 import Bass808
from engine.effects.chain import EffectsChain

# -- Tempo & key --
DEFAULT_BPM = 125.0
DEFAULT_KEY = "F"
DEFAULT_SCALE = "minor"
DEFAULT_SAMPLE_RATE = 44100

# -- Mix levels (bass is king) --
MIX_LEVELS = {
    "bass": 0.95,
    "drums": 0.65,
    "pad": 0.25,
    "melody": 0.15,
    "fx": 0.20,
}

# -- F minor MIDI reference --
SCALE_NOTES = {
    "C1": 24, "Db1": 25, "Eb1": 27, "F1": 29, "G1": 31, "Ab1": 32, "Bb1": 34,
    "C2": 36, "Db2": 37, "Eb2": 39, "F2": 41, "G2": 43, "Ab2": 44, "Bb2": 46,
    "C3": 48, "Db3": 49, "Eb3": 51, "F3": 53, "G3": 55, "Ab3": 56, "Bb3": 58,
    "C4": 60, "Db4": 61, "Eb4": 63, "F4": 65, "G4": 67, "Ab4": 68, "Bb4": 70,
}


def ultra_sub(sr: int = DEFAULT_SAMPLE_RATE) -> Bass808:
    """Ultra sub preset: pure sine, 6s decay, 150ms glide, subtle thump."""
    bass = Bass808(sr)
    bass.amp_decay_ms = 6000.0
    bass.osc2_mix = 0.0
    bass.saturation_drive = 0.0
    bass.pitch_env_semitones = 1.0
    bass.pitch_env_decay_ms = 15.0
    bass.glide_time_ms = 150.0
    return bass


def sidechain_pump(
    bpm: float,
    num_samples: int,
    sr: int,
    depth_db: float = -8.0,
    shape: str = "exp",
) -> np.ndarray:
    """Beat-synced gain envelope — the Deadmau5 pump.

    Returns a float32 gain array (0.0–1.0) synced to the beat grid.
    """
    beat_samples = int(60.0 / bpm * sr)
    num_beats = num_samples // beat_samples + 1
    gain = np.ones(num_samples, dtype=np.float32)
    duck_lin = 10 ** (depth_db / 20.0)

    for i in range(num_beats):
        start = i * beat_samples
        end = min(start + beat_samples, num_samples)
        length = end - start
        if length <= 0:
            continue

        t = np.linspace(0, 1, length)
        if shape == "exp":
            curve = duck_lin + (1.0 - duck_lin) * (1.0 - np.exp(-t * 5.0))
        else:
            curve = duck_lin + (1.0 - duck_lin) * t

        att_len = max(1, length // 100)
        curve[:att_len] = np.linspace(1.0, duck_lin, att_len)

        gain[start:end] = curve.astype(np.float32)

    return gain


def master_chain(sr: int = DEFAULT_SAMPLE_RATE) -> EffectsChain:
    """Light master: preserve sub, gentle compression, limiter at -0.5 dBFS."""
    return (
        EffectsChain(sr)
        .add_highpass(cutoff_hz=22.0)
        .add_compressor(threshold_db=-8.0, ratio=2.5, attack_ms=10.0, release_ms=150.0)
        .add_gain(gain_db=1.0)
        .add_limiter(threshold_db=-0.5, release_ms=150.0)
    )
