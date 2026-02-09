"""8-bar dubstep drop demo — renders a Korn/Skrillex-style bass drop to WAV.

Usage::

    python demo_drop.py          # writes output/demo_drop.wav
    python demo_drop.py --bpm 150 --bars 16

Layers:
    kick    – four-on-the-floor with ghost hits
    sub     – sine sub bass following root notes
    mid     – supersaw mid-bass with wobble LFO
    top     – FM metallic growl harmonics

Processing:
    sidechain compression on sub/mid/top against kick
    wobble bass chain on mid layer
    master bus compression + limiter
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.core.config import EngineConfig
from engine.core.types import AudioBuffer, Note
from engine.synthesis.engine import SynthEngine
from engine.synthesis.oscillators import render_sine, render_lfo
from engine.synthesis.envelope import render_adsr, apply_envelope, KICK_ENV
from engine.synthesis.waveshaping import tube_saturation
from engine.composition.sequencer import (
    euclidean_rhythm,
    rhythm_to_pattern,
    repeat_pattern,
    velocity_curve,
)
from engine.effects.chain import wobble_bass_chain, master_chain
from engine.mixing.mixer import Mixer, Track, normalize


# ---------------------------------------------------------------------------
# Kick drum synthesizer (sine body + pitch envelope + click)
# ---------------------------------------------------------------------------

def render_kick(
    num_samples: int,
    sample_rate: int,
    body_freq: float = 55.0,
    click_freq: float = 1200.0,
    pitch_decay_ms: float = 30.0,
) -> np.ndarray:
    """Synthesize a single kick hit with pitch-swept sine + click transient."""
    t = np.arange(num_samples, dtype=np.float64) / sample_rate

    # Pitch envelope: exponential sweep from click_freq down to body_freq
    pitch_decay_samples = pitch_decay_ms * 0.001 * sample_rate
    pitch_env = np.exp(-np.arange(num_samples, dtype=np.float64) / max(pitch_decay_samples, 1))
    freq_curve = body_freq + (click_freq - body_freq) * pitch_env

    # Phase integration for frequency sweep
    phase = np.cumsum(2.0 * np.pi * freq_curve / sample_rate)
    body = np.sin(phase)

    # Amplitude envelope
    env = render_adsr(KICK_ENV, num_samples / sample_rate, sample_rate)
    if len(env) < num_samples:
        env = np.pad(env, (0, num_samples - len(env)))
    elif len(env) > num_samples:
        env = env[:num_samples]

    kick = (body * env[:num_samples]).astype(np.float32)
    # Light saturation for punch
    kick = tube_saturation(kick, drive=2.0)
    return kick


# ---------------------------------------------------------------------------
# Pattern builders
# ---------------------------------------------------------------------------

def build_kick_pattern(bars: int, beats_per_bar: int = 4) -> list[Note]:
    """Four-on-the-floor kick with ghost hits on the 'and' of 2 and 4."""
    total_beats = bars * beats_per_bar
    notes: list[Note] = []

    for bar in range(bars):
        bar_offset = bar * beats_per_bar
        # Main hits on each beat
        for beat in range(beats_per_bar):
            notes.append(Note(pitch=36, velocity=127, start=bar_offset + beat, duration=0.5))
        # Ghost hits on the 'and' of beat 2 and 4
        notes.append(Note(pitch=36, velocity=80, start=bar_offset + 1.5, duration=0.25))
        notes.append(Note(pitch=36, velocity=80, start=bar_offset + 3.5, duration=0.25))

    return notes


def build_bass_pattern(bars: int, beats_per_bar: int = 4) -> list[Note]:
    """Aggressive rhythmic bass pattern — root note with syncopation.

    Uses E1 (MIDI 28) as root for that heavy Korn tuning.
    Alternates between root and octave for movement.
    """
    # Two-bar phrase that repeats
    phrase: list[Note] = [
        # Bar 1: syncopated root hits
        Note(pitch=28, velocity=120, start=0.0,   duration=0.75),  # E1 on 1
        Note(pitch=28, velocity=110, start=1.0,   duration=0.5),   # on 2
        Note(pitch=28, velocity=120, start=1.75,  duration=0.75),  # syncopated
        Note(pitch=28, velocity=100, start=2.75,  duration=0.5),   # syncopated
        Note(pitch=28, velocity=110, start=3.5,   duration=0.5),   # and of 4
        # Bar 2: variation with octave and chromatic movement
        Note(pitch=40, velocity=115, start=4.0,   duration=0.5),   # E2
        Note(pitch=28, velocity=120, start=4.75,  duration=0.75),  # E1
        Note(pitch=31, velocity=100, start=5.75,  duration=0.5),   # G1 (minor 3rd)
        Note(pitch=28, velocity=120, start=6.5,   duration=0.75),  # E1
        Note(pitch=33, velocity=110, start=7.5,   duration=0.5),   # A1 (4th)
    ]

    reps = max(1, bars // 2)
    return repeat_pattern(phrase, reps, offset_beats=8.0)


def build_top_pattern(bars: int, beats_per_bar: int = 4) -> list[Note]:
    """Sparse metallic stabs for the top layer — FM screeches."""
    phrase: list[Note] = [
        Note(pitch=64, velocity=90,  start=0.5,  duration=0.25),
        Note(pitch=67, velocity=100, start=1.75, duration=0.25),
        Note(pitch=64, velocity=85,  start=3.0,  duration=0.5),
        Note(pitch=71, velocity=95,  start=5.5,  duration=0.25),
        Note(pitch=64, velocity=100, start=7.0,  duration=0.25),
        Note(pitch=60, velocity=90,  start=7.5,  duration=0.25),
    ]

    reps = max(1, bars // 2)
    return repeat_pattern(phrase, reps, offset_beats=8.0)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render_drop(bpm: float = 140.0, bars: int = 8, sample_rate: int = 44100) -> AudioBuffer:
    """Render the full drop and return a stereo AudioBuffer."""

    config = EngineConfig(sample_rate=sample_rate, bpm=bpm)
    beats_per_bar = config.time_signature[0]
    total_beats = bars * beats_per_bar
    total_samples = int(total_beats * config.samples_per_beat)

    print(f"Rendering {bars}-bar drop at {bpm} BPM ({total_beats} beats, {total_samples} samples)")
    print(f"Duration: {total_samples / sample_rate:.2f}s")

    # ---- 1. Kick track ----
    print("  [1/5] Rendering kick drum...")
    kick_pattern = build_kick_pattern(bars, beats_per_bar)
    kick_audio = np.zeros(total_samples, dtype=np.float32)
    beats_to_sec = 60.0 / bpm

    for note in kick_pattern:
        start_sample = int(note.start * beats_to_sec * sample_rate)
        note_samples = int(note.duration * beats_to_sec * sample_rate)
        if start_sample >= total_samples or note_samples <= 0:
            continue
        hit = render_kick(note_samples, sample_rate)
        vel_scale = note.velocity / 127.0
        hit = hit * vel_scale
        end = min(start_sample + len(hit), total_samples)
        copy_len = end - start_sample
        if copy_len > 0:
            kick_audio[start_sample:end] += hit[:copy_len]

    kick_buf = AudioBuffer(data=kick_audio, sample_rate=sample_rate)

    # ---- 2. Synthesis layers (sub, mid, top) ----
    print("  [2/5] Rendering synthesis layers...")
    engine = SynthEngine.create_bass_stack(config)

    bass_notes = build_bass_pattern(bars, beats_per_bar)
    top_notes = build_top_pattern(bars, beats_per_bar)

    layer_patterns = {
        "sub": bass_notes,
        "mid": bass_notes,  # Same notes, different timbre from supersaw
        "top": top_notes,
    }

    layer_buffers = engine.render_layers(layer_patterns, total_beats)

    for name, buf in layer_buffers.items():
        peak = float(np.max(np.abs(buf.data)))
        print(f"    {name}: peak={peak:.4f}")

    # ---- 3. Wobble LFO on mid layer ----
    print("  [3/5] Applying wobble bass effect...")
    mid_data = layer_buffers["mid"].data.copy()

    # Generate a tempo-synced wobble LFO at 1/2 note rate (= bpm/120 Hz)
    wobble_rate = bpm / 120.0  # quarter note wobble
    lfo, _ = render_lfo(wobble_rate, total_samples, sample_rate, shape="sine")
    # Map LFO from [-1, 1] to [200, 3000] Hz for filter cutoff modulation
    cutoff_mod = 200.0 + (lfo + 1.0) * 0.5 * 2800.0

    # Apply simple one-pole lowpass modulated by LFO
    filtered = np.zeros_like(mid_data, dtype=np.float64)
    y_prev = 0.0
    for i in range(len(mid_data)):
        fc = cutoff_mod[i]
        rc = 1.0 / (2.0 * np.pi * fc)
        dt = 1.0 / sample_rate
        alpha = dt / (rc + dt)
        y_prev = y_prev + alpha * (float(mid_data[i]) - y_prev)
        filtered[i] = y_prev

    mid_data = filtered.astype(np.float32)
    # Boost wobbled mid to compensate for filter
    mid_data = mid_data * 2.5
    layer_buffers["mid"] = AudioBuffer(data=mid_data, sample_rate=sample_rate)

    # ---- 4. Mix with sidechain ----
    print("  [4/5] Mixing with sidechain compression...")
    mixer = Mixer(config)

    mixer.add_track(Track(name="kick", audio=kick_buf, gain_db=0.0, pan=0.0))
    mixer.add_track(Track(
        name="sub",
        audio=layer_buffers["sub"],
        gain_db=-3.0,
        pan=0.0,  # Sub stays centre
    ))
    mixer.add_track(Track(
        name="mid",
        audio=layer_buffers["mid"],
        gain_db=-2.0,
        pan=0.0,
    ))
    mixer.add_track(Track(
        name="top",
        audio=layer_buffers["top"],
        gain_db=-6.0,
        pan=0.05,  # Slight stereo offset
    ))

    # Sidechain: duck sub and mid against kick
    sc_sub = mixer.apply_sidechain(
        "sub", "kick",
        threshold_db=-18.0, ratio=6.0, attack_ms=0.5, release_ms=80.0,
    )
    sc_mid = mixer.apply_sidechain(
        "mid", "kick",
        threshold_db=-15.0, ratio=4.0, attack_ms=1.0, release_ms=120.0,
    )

    # Replace tracks with sidechained versions
    mixer.add_track(Track(name="sub", audio=sc_sub, gain_db=-3.0, pan=0.0))
    mixer.add_track(Track(name="mid", audio=sc_mid, gain_db=-2.0, pan=0.0))

    # Final mixdown
    stereo = mixer.mixdown()

    # ---- 5. Master chain ----
    print("  [5/5] Applying master chain...")
    master = master_chain(sample_rate)
    mastered = master.process(stereo)

    # Normalize to -1 dBFS
    mastered = normalize(mastered, target_db=-1.0)

    return mastered


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Render a dubstep bass drop demo")
    parser.add_argument("--bpm", type=float, default=140.0, help="Tempo in BPM (default: 140)")
    parser.add_argument("--bars", type=int, default=8, help="Number of bars (default: 8)")
    parser.add_argument("--sr", type=int, default=44100, help="Sample rate (default: 44100)")
    parser.add_argument("-o", "--output", type=str, default="output/demo_drop.wav",
                        help="Output file path (default: output/demo_drop.wav)")
    args = parser.parse_args()

    result = render_drop(bpm=args.bpm, bars=args.bars, sample_rate=args.sr)

    # Ensure output directory exists
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to WAV
    data = result.data
    if data.ndim == 2:
        data = data.T  # soundfile expects (samples, channels)

    sf.write(str(out_path), data, result.sample_rate, subtype="PCM_24")
    print(f"\nDone! Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"  Format: WAV 24-bit, {result.sample_rate} Hz, {'stereo' if result.data.ndim == 2 else 'mono'}")


if __name__ == "__main__":
    main()
