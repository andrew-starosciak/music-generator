"""BRUTAL bass demo — Korn/Skrillex-level heaviness.

This is the crushed, destroyed, wall-of-harmonics version.
Every bass sound runs through cascaded multi-stage distortion,
the dynamics are slammed, and the master is pushed to maximum loudness.

Usage::

    python demo_brutal.py          # writes output/demo_brutal.wav
    python demo_brutal.py --bpm 135
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal

from engine.core.config import EngineConfig
from engine.core.types import AudioBuffer, Note
from engine.synthesis.oscillators import (
    midi_to_hz,
    render_saw,
    render_sine,
    render_lfo,
    render_supersaw,
    render_fm,
    render_square,
)
from engine.synthesis.envelope import (
    render_adsr,
    apply_envelope,
    ADSREnvelope,
    KICK_ENV,
    BASS_STAB,
    SUB_BASS,
)
from engine.synthesis.waveshaping import (
    cascade_distortion,
    multiband_distortion,
    soft_clip,
    hard_clip,
    tube_saturation,
    foldback_distortion,
    oversample_process,
)
from engine.synthesis.patches import (
    render_reese,
    render_growl,
    render_screech,
    render_wobble,
    render_talking_bass,
    _formant_filter,
    VOWEL_FORMANTS,
)
from engine.effects.dsp import bitcrush, ring_modulate, Phaser, wavefold
from engine.effects.chain import EffectsChain
from engine.mixing.mixer import Mixer, Track, normalize


# ---------------------------------------------------------------------------
# Brutal kick — layered, distorted, punchy
# ---------------------------------------------------------------------------

def render_brutal_kick(num_samples: int, sample_rate: int) -> np.ndarray:
    """Layered kick: pitched sine body + noise click + distortion."""
    t = np.arange(num_samples, dtype=np.float64) / sample_rate

    # Body: aggressive pitch sweep 800 -> 45 Hz
    pitch_env = np.exp(-np.arange(num_samples, dtype=np.float64) / (0.015 * sample_rate))
    freq_curve = 45.0 + (800.0 - 45.0) * pitch_env
    phase = np.cumsum(2.0 * np.pi * freq_curve / sample_rate)
    body = np.sin(phase)

    # Click transient: short burst of noise + high sine
    click_env = np.exp(-np.arange(num_samples, dtype=np.float64) / (0.002 * sample_rate))
    click = (np.random.RandomState(42).uniform(-1, 1, num_samples) * 0.3
             + np.sin(2 * np.pi * 3500.0 * t) * 0.5) * click_env

    # Combine
    raw = body * 0.8 + click * 0.4

    # Tight envelope
    env = render_adsr(
        ADSREnvelope(attack=0.0005, decay=0.12, sustain=0.0, release=0.01),
        num_samples / sample_rate,
        sample_rate,
    )
    if len(env) < num_samples:
        env = np.pad(env, (0, num_samples - len(env)))
    raw = raw * env[:num_samples]

    kick = raw.astype(np.float32)
    # Drive the kick through tube sat for punch
    kick = tube_saturation(kick, drive=4.0)
    # Hard clip the transient for more snap
    kick = hard_clip(kick, threshold=0.7)

    return kick


# ---------------------------------------------------------------------------
# Brutal bass rendering — cascaded destruction per patch
# ---------------------------------------------------------------------------

def render_brutal_bass(
    notes: list[Note],
    patch_type: str,
    total_samples: int,
    sample_rate: int,
    bpm: float,
    patch_kwargs: dict | None = None,
) -> np.ndarray:
    """Render notes through a patch with cascaded destruction."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm
    kwargs = patch_kwargs or {}

    # Choose patch function and envelope based on type
    patch_configs = {
        "reese": {
            "fn": render_reese,
            "env": ADSREnvelope(attack=0.01, decay=0.08, sustain=0.9, release=0.1),
            "defaults": {"detune_cents": 25.0, "lfo_rate": 0.15},
        },
        "growl": {
            "fn": render_growl,
            "env": ADSREnvelope(attack=0.003, decay=0.05, sustain=0.8, release=0.08),
            "defaults": {"vowel": "a", "lfo_rate": 5.0, "lfo_depth": 1.0},
        },
        "screech": {
            "fn": render_screech,
            "env": ADSREnvelope(attack=0.001, decay=0.06, sustain=0.6, release=0.05),
            "defaults": {"mod_index": 18.0, "feedback": 0.5},
        },
        "wobble": {
            "fn": render_wobble,
            "env": ADSREnvelope(attack=0.005, decay=0.05, sustain=0.85, release=0.1),
            "defaults": {"wobble_rate": 3.0, "resonance": 0.88},
        },
        "talking": {
            "fn": render_talking_bass,
            "env": ADSREnvelope(attack=0.003, decay=0.06, sustain=0.8, release=0.08),
            "defaults": {"vowel_sequence": "aoea", "rate": 4.0},
        },
    }

    cfg = patch_configs[patch_type]
    patch_fn = cfg["fn"]
    envelope = cfg["env"]
    merged_kwargs = {**cfg["defaults"], **kwargs}

    for note in notes:
        start_sample = int(note.start * beats_to_sec * sample_rate)
        note_samples = int(note.duration * beats_to_sec * sample_rate)
        if start_sample >= total_samples or note_samples <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        audio = patch_fn(freq, note_samples, sample_rate, **merged_kwargs)

        # Apply tight envelope
        env = render_adsr(envelope, note.duration * beats_to_sec, sample_rate)
        audio = apply_envelope(audio, env)

        # Velocity
        audio = audio * (note.velocity / 127.0)

        end = min(start_sample + len(audio), total_samples)
        copy_len = end - start_sample
        if copy_len > 0:
            out[start_sample:end] += audio[:copy_len].astype(np.float64)

    result = out.astype(np.float32)

    # ---- CASCADED DESTRUCTION ----
    # Stage 1: Multiband distortion — destroy the mids
    result = multiband_distortion(
        result, sample_rate,
        sub_drive=2.0,
        mid_drive=20.0,  # CRANK the mids
        top_drive=12.0,
        mid_type="soft_clip",
        top_type="hard_clip",
    )

    # Stage 2: Cascade distortion — 3 passes of layered destruction
    result = cascade_distortion(result, sample_rate, stages=3)

    # Stage 3: Final tube saturation to glue harmonics
    result = tube_saturation(result, drive=3.0)

    return result


# ---------------------------------------------------------------------------
# Sub bass — separate clean sub layer
# ---------------------------------------------------------------------------

def render_sub_layer(
    notes: list[Note],
    total_samples: int,
    sample_rate: int,
    bpm: float,
) -> np.ndarray:
    """Clean sine sub with harmonic enhancement for speaker translation."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start_sample = int(note.start * beats_to_sec * sample_rate)
        note_samples = int(note.duration * beats_to_sec * sample_rate)
        if start_sample >= total_samples or note_samples <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        # Pure sine sub
        sine, _ = render_sine(freq, note_samples, sample_rate)
        # Add 2nd harmonic for headphone/laptop translation
        sine2, _ = render_sine(freq * 2, note_samples, sample_rate)
        sub = sine * 0.8 + sine2 * 0.2

        # Envelope
        env = render_adsr(SUB_BASS, note.duration * beats_to_sec, sample_rate)
        sub = apply_envelope(sub.astype(np.float32), env)
        sub = sub * (note.velocity / 127.0)

        end = min(start_sample + len(sub), total_samples)
        copy_len = end - start_sample
        if copy_len > 0:
            out[start_sample:end] += sub[:copy_len].astype(np.float64)

    result = out.astype(np.float32)
    # Very gentle saturation on sub for warmth
    result = tube_saturation(result, drive=1.8)
    return result


# ---------------------------------------------------------------------------
# Sidechain (aggressive)
# ---------------------------------------------------------------------------

def brutal_sidechain(
    target: np.ndarray,
    kick: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    """Aggressive sidechain — fast attack, deep ducking."""
    length = min(len(target), len(kick))
    # Very fast attack, medium release for that pumping feel
    attack_coeff = math.exp(-1.0 / (0.0003 * sample_rate))  # 0.3ms
    release_coeff = math.exp(-1.0 / (0.060 * sample_rate))   # 60ms

    abs_kick = np.abs(kick[:length].astype(np.float64))
    envelope = np.zeros(length, dtype=np.float64)
    env_val = 0.0
    for i in range(length):
        s = abs_kick[i]
        if s > env_val:
            env_val = attack_coeff * env_val + (1.0 - attack_coeff) * s
        else:
            env_val = release_coeff * env_val + (1.0 - release_coeff) * s
        envelope[i] = env_val

    # Very aggressive compression: -12 dB threshold, 10:1 ratio
    threshold_db = -12.0
    ratio = 10.0
    threshold_lin = 10.0 ** (threshold_db / 20.0)
    env_db = np.where(envelope > 0, 20.0 * np.log10(np.maximum(envelope, 1e-10)), -200.0)
    overshoot = env_db - threshold_db
    reduction = np.where(overshoot > 0, overshoot * (1.0 - 1.0 / ratio), 0.0)
    gain = np.power(10.0, -reduction / 20.0)

    result = target[:length].astype(np.float64) * gain
    return result.astype(np.float32)


# ---------------------------------------------------------------------------
# Note patterns — heavier, more aggressive
# ---------------------------------------------------------------------------

def _drop_pattern_1() -> list[Note]:
    """Aggressive syncopated pattern in drop D / E1."""
    return [
        # Bar 1: pounding root
        Note(pitch=28, velocity=127, start=0.0,  duration=0.75),
        Note(pitch=28, velocity=120, start=0.75, duration=0.5),
        Note(pitch=28, velocity=127, start=1.5,  duration=0.5),
        Note(pitch=28, velocity=110, start=2.25, duration=0.5),
        Note(pitch=28, velocity=127, start=3.0,  duration=0.5),
        Note(pitch=28, velocity=120, start=3.5,  duration=0.5),
        # Bar 2: chromaticism
        Note(pitch=28, velocity=127, start=4.0,  duration=0.75),
        Note(pitch=29, velocity=120, start=4.75, duration=0.5),   # F1
        Note(pitch=28, velocity=127, start=5.5,  duration=0.5),
        Note(pitch=31, velocity=115, start=6.0,  duration=0.75),  # G1
        Note(pitch=28, velocity=127, start=7.0,  duration=0.5),
        Note(pitch=26, velocity=120, start=7.5,  duration=0.5),   # D1
        # Bar 3: machine-gun staccato
        Note(pitch=28, velocity=127, start=8.0,  duration=0.25),
        Note(pitch=28, velocity=110, start=8.5,  duration=0.25),
        Note(pitch=28, velocity=127, start=9.0,  duration=0.25),
        Note(pitch=28, velocity=110, start=9.5,  duration=0.25),
        Note(pitch=28, velocity=127, start=10.0, duration=0.25),
        Note(pitch=28, velocity=110, start=10.5, duration=0.25),
        Note(pitch=28, velocity=127, start=11.0, duration=0.5),
        Note(pitch=33, velocity=120, start=11.5, duration=0.5),   # A1
        # Bar 4: breakdown hit
        Note(pitch=28, velocity=127, start=12.0, duration=2.0),
        Note(pitch=28, velocity=120, start=14.0, duration=0.5),
        Note(pitch=31, velocity=127, start=14.5, duration=0.5),
        Note(pitch=33, velocity=127, start=15.0, duration=1.0),
    ]


def _drop_pattern_2() -> list[Note]:
    """Faster, more chaotic pattern for escalation."""
    notes = []
    # 16th-note staccato mayhem with pitch variation
    pitches = [
        28, 28, 28, 31, 28, 28, 33, 28,  # bar 1
        28, 35, 28, 28, 31, 28, 28, 28,  # bar 2
        28, 28, 31, 33, 28, 28, 35, 33,  # bar 3
        40, 28, 28, 28, 33, 31, 28, 28,  # bar 4
    ]
    velocities = [127, 100, 120, 110, 127, 95, 120, 127,
                  120, 127, 100, 120, 127, 110, 100, 120,
                  127, 100, 110, 127, 120, 95, 127, 120,
                  127, 120, 100, 127, 110, 120, 127, 127]

    for i, (p, v) in enumerate(zip(pitches, velocities)):
        notes.append(Note(pitch=p, velocity=v, start=i * 0.5, duration=0.4))
    return notes


def _screech_hits() -> list[Note]:
    """Sparse screech stabs — high register chaos."""
    return [
        Note(pitch=52, velocity=127, start=0.5,  duration=0.25),
        Note(pitch=55, velocity=120, start=1.5,  duration=0.25),
        Note(pitch=52, velocity=127, start=3.0,  duration=0.5),
        Note(pitch=59, velocity=120, start=5.0,  duration=0.25),
        Note(pitch=52, velocity=127, start=6.0,  duration=0.25),
        Note(pitch=64, velocity=127, start=7.0,  duration=0.5),
        Note(pitch=52, velocity=120, start=8.5,  duration=0.25),
        Note(pitch=55, velocity=127, start=9.5,  duration=0.5),
        Note(pitch=52, velocity=120, start=11.0, duration=0.25),
        Note(pitch=59, velocity=127, start=12.0, duration=0.5),
        Note(pitch=52, velocity=120, start=13.5, duration=0.25),
        Note(pitch=64, velocity=127, start=14.0, duration=0.25),
        Note(pitch=52, velocity=127, start=15.0, duration=0.5),
    ]


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render_brutal(
    bpm: float = 140.0,
    bars: int = 16,
    sample_rate: int = 44100,
) -> AudioBuffer:
    """Render the brutal 16-bar drop."""

    config = EngineConfig(sample_rate=sample_rate, bpm=bpm)
    beats_per_bar = config.time_signature[0]
    total_beats = bars * beats_per_bar
    total_samples = int(total_beats * config.samples_per_beat)
    section_bars = bars // 4
    section_beats = section_bars * beats_per_bar
    section_samples = int(section_beats * config.samples_per_beat)

    print(f"BRUTAL MODE: {bars} bars at {bpm} BPM ({total_samples / sample_rate:.1f}s)")

    # ---- Kick ----
    print("  [1/7] Brutal kick drum...")
    kick = np.zeros(total_samples, dtype=np.float32)
    beats_to_sec = 60.0 / bpm

    for bar in range(bars):
        offset = bar * beats_per_bar
        for beat in range(beats_per_bar):
            start = int((offset + beat) * beats_to_sec * sample_rate)
            n = int(0.35 * beats_to_sec * sample_rate)
            if start >= total_samples:
                continue
            hit = render_brutal_kick(n, sample_rate)
            end = min(start + len(hit), total_samples)
            kick[start:end] += hit[:end - start]
        # Offbeat ghost
        for ghost_beat in [1.5, 3.5]:
            start = int((offset + ghost_beat) * beats_to_sec * sample_rate)
            n = int(0.2 * beats_to_sec * sample_rate)
            if start < total_samples:
                hit = render_brutal_kick(n, sample_rate) * 0.4
                end = min(start + len(hit), total_samples)
                kick[start:end] += hit[:end - start]

    # ---- Section 1: Reese → destroyed (bars 1-4) ----
    print("  [2/7] Section 1: Destroyed reese bass...")
    reese = render_brutal_bass(
        _drop_pattern_1(), "reese", section_samples, sample_rate, bpm,
        {"detune_cents": 30.0, "lfo_rate": 0.1},
    )
    # Extra: ring mod for metallic undertone
    reese = reese * 0.7 + ring_modulate(reese, 80.0, sample_rate, mix=0.8) * 0.3

    # ---- Section 2: Wobble → crushed (bars 5-8) ----
    print("  [3/7] Section 2: Crushed wobble bass...")
    wobble = render_brutal_bass(
        _drop_pattern_1(), "wobble", section_samples, sample_rate, bpm,
        {"wobble_rate": 3.5, "resonance": 0.9},
    )
    # Extra: bitcrush for digital grit
    wobble = wobble * 0.6 + bitcrush(wobble, bit_depth=6, sample_rate_reduction=2) * 0.4

    # ---- Section 3: Growl → maximum yah-wah (bars 9-12) ----
    print("  [4/7] Section 3: Maximum growl bass...")
    growl = render_brutal_bass(
        _drop_pattern_2(), "growl", section_samples, sample_rate, bpm,
        {"vowel": "a", "lfo_rate": 6.0, "lfo_depth": 1.0},
    )
    # Extra: phaser sweep for movement
    phaser = Phaser(sample_rate, num_stages=6, rate_hz=0.8, depth=0.7, feedback=0.6)
    growl = growl * 0.75 + phaser.process(growl) * 0.35

    # ---- Section 4: Screech + talking = absolute chaos (bars 13-16) ----
    print("  [5/7] Section 4: Screech + talking chaos...")
    screech = render_brutal_bass(
        _screech_hits(), "screech", section_samples, sample_rate, bpm,
        {"mod_index": 20.0, "feedback": 0.6},
    )
    talking = render_brutal_bass(
        _drop_pattern_2(), "talking", section_samples, sample_rate, bpm,
        {"vowel_sequence": "aoea", "rate": 5.0},
    )
    # Layer screech on top of talking bass
    section4 = talking * 0.6 + screech * 0.5
    # Wavefold the entire section for extra harmonic density
    section4 = wavefold(section4, threshold=0.4, stages=2)

    # ---- Sub layer (clean, runs throughout) ----
    print("  [6/7] Sub bass layer...")
    # Build full-length sub pattern
    full_sub_notes = []
    for section in range(4):
        section_offset = section * section_beats
        base = _drop_pattern_1() if section < 2 else _drop_pattern_2()
        for note in base:
            full_sub_notes.append(Note(
                pitch=note.pitch,
                velocity=note.velocity,
                start=note.start + section_offset,
                duration=note.duration,
            ))
    sub = render_sub_layer(full_sub_notes, total_samples, sample_rate, bpm)

    # ---- Assemble ----
    print("  [7/7] Mixing, sidechain, and mastering...")

    # Assemble bass sections
    bass = np.zeros(total_samples, dtype=np.float32)
    s = section_samples
    bass[0:s] = reese[:s]
    bass[s:2*s] = wobble[:s]
    bass[2*s:3*s] = growl[:s]
    end_idx = min(4*s, total_samples)
    bass[3*s:end_idx] = section4[:end_idx - 3*s]

    # Sidechain EVERYTHING against kick
    bass_sc = brutal_sidechain(bass, kick, sample_rate)
    sub_sc = brutal_sidechain(sub, kick, sample_rate)

    # Mix: kick + sidechained bass + sidechained sub
    mix = kick * 1.0 + bass_sc * 0.85 + sub_sc * 0.5

    # Stereo: Haas delay + subtle mid/side
    stereo = np.zeros((2, total_samples), dtype=np.float32)
    delay = int(0.0004 * sample_rate)  # 0.4ms Haas
    stereo[0] = mix
    stereo[1, delay:] = mix[:-delay]
    # Widen the mids slightly by inverting a tiny bit of one channel
    stereo[1] = stereo[1] * 0.97 + stereo[0] * 0.03

    # Master chain: aggressive compression + limiting
    master = (
        EffectsChain(sample_rate)
        .add_highpass(cutoff_hz=25.0)          # rumble filter
        .add_compressor(                        # slam the dynamics
            threshold_db=-8.0,
            ratio=6.0,
            attack_ms=2.0,
            release_ms=50.0,
        )
        .add_gain(gain_db=4.0)                 # make up gain
        .add_compressor(                        # second stage compression
            threshold_db=-4.0,
            ratio=8.0,
            attack_ms=0.5,
            release_ms=30.0,
        )
        .add_limiter(threshold_db=-0.5, release_ms=50.0)
    )

    stereo_buf = AudioBuffer(data=stereo, sample_rate=sample_rate)
    mastered = master.process(stereo_buf)

    # Final normalize to -0.3 dBFS (loud!)
    mastered = normalize(mastered, target_db=-0.3)

    return mastered


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="BRUTAL bass drop demo")
    parser.add_argument("--bpm", type=float, default=140.0)
    parser.add_argument("--bars", type=int, default=16)
    parser.add_argument("--sr", type=int, default=44100)
    parser.add_argument("-o", "--output", default="output/demo_brutal.wav")
    args = parser.parse_args()

    result = render_brutal(bpm=args.bpm, bars=args.bars, sample_rate=args.sr)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = result.data
    if data.ndim == 2:
        data = data.T
    sf.write(str(out_path), data, result.sample_rate, subtype="PCM_24")

    # Print stats
    peak = np.max(np.abs(data))
    rms = np.sqrt(np.mean(data**2))
    rms_db = 20 * np.log10(rms + 1e-10)
    peak_db = 20 * np.log10(peak + 1e-10)
    print(f"\nDone! {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"  Peak: {peak_db:.1f} dBFS | RMS: {rms_db:.1f} dBFS")
    print(f"  Loudness ratio (RMS/peak): {rms/peak:.2f}")


if __name__ == "__main__":
    main()
