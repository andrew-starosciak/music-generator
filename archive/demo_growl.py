"""Showcase demo — Korn/Skrillex-style growl bass drop.

Renders a 16-bar arrangement featuring all the new synthesis patches:
  Bars  1-4:   Reese bass intro (building tension)
  Bars  5-8:   Wobble bass drop
  Bars  9-12:  Growl bass (the Skrillex "yah-wah")
  Bars 13-16:  Screech + talking bass climax

Each section has a kick pattern, sidechain pumping, and master processing.

Usage::

    python demo_growl.py                # writes output/demo_growl.wav
    python demo_growl.py --bpm 150
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.core.config import EngineConfig
from engine.core.types import AudioBuffer, Note
from engine.synthesis.oscillators import midi_to_hz, render_sine, render_lfo
from engine.synthesis.envelope import render_adsr, apply_envelope, ADSREnvelope, KICK_ENV
from engine.synthesis.waveshaping import tube_saturation
from engine.synthesis.patches import (
    render_reese,
    render_growl,
    render_screech,
    render_wobble,
    render_talking_bass,
)
from engine.effects.dsp import bitcrush, Phaser, ring_modulate, wavefold
from engine.effects.chain import master_chain
from engine.mixing.mixer import Mixer, Track, normalize


# ---------------------------------------------------------------------------
# Kick drum (reused from demo_drop.py)
# ---------------------------------------------------------------------------

def render_kick(num_samples: int, sample_rate: int) -> np.ndarray:
    """Synthesize a kick hit with pitch-swept sine."""
    pitch_decay = 0.03 * sample_rate
    freq_env = np.exp(-np.arange(num_samples, dtype=np.float64) / max(pitch_decay, 1))
    freq_curve = 55.0 + (1200.0 - 55.0) * freq_env
    phase = np.cumsum(2.0 * np.pi * freq_curve / sample_rate)
    body = np.sin(phase)

    env = render_adsr(KICK_ENV, num_samples / sample_rate, sample_rate)
    if len(env) < num_samples:
        env = np.pad(env, (0, num_samples - len(env)))
    kick = (body * env[:num_samples]).astype(np.float32)
    return tube_saturation(kick, drive=2.5)


def render_kick_track(
    bars: int,
    beats_per_bar: int,
    bpm: float,
    sample_rate: int,
    total_samples: int,
) -> np.ndarray:
    """Render a full kick track — four-on-the-floor with ghost hits."""
    audio = np.zeros(total_samples, dtype=np.float32)
    beats_to_sec = 60.0 / bpm

    for bar in range(bars):
        offset = bar * beats_per_bar
        # Main kicks
        for beat in range(beats_per_bar):
            start = int((offset + beat) * beats_to_sec * sample_rate)
            n = int(0.4 * beats_to_sec * sample_rate)
            if start >= total_samples:
                continue
            hit = render_kick(n, sample_rate)
            end = min(start + len(hit), total_samples)
            audio[start:end] += hit[: end - start]
        # Ghost hit on 'and' of 2
        start = int((offset + 1.5) * beats_to_sec * sample_rate)
        n = int(0.2 * beats_to_sec * sample_rate)
        if start < total_samples:
            hit = render_kick(n, sample_rate) * 0.5
            end = min(start + len(hit), total_samples)
            audio[start:end] += hit[: end - start]

    return audio


# ---------------------------------------------------------------------------
# Per-section bass renderers
# ---------------------------------------------------------------------------

def _render_notes_with_patch(
    notes: list[Note],
    patch_fn,
    patch_kwargs: dict,
    total_samples: int,
    sample_rate: int,
    bpm: float,
) -> np.ndarray:
    """Render a list of notes through a patch function and sum into a buffer."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start_sample = int(note.start * beats_to_sec * sample_rate)
        note_samples = int(note.duration * beats_to_sec * sample_rate)
        if start_sample >= total_samples or note_samples <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        audio = patch_fn(freq, note_samples, sample_rate, **patch_kwargs)

        # Apply envelope
        env = render_adsr(
            ADSREnvelope(attack=0.005, decay=0.1, sustain=0.7, release=0.15),
            note.duration * beats_to_sec,
            sample_rate,
        )
        audio = apply_envelope(audio, env)

        # Velocity scale
        audio = audio * (note.velocity / 127.0)

        end = min(start_sample + len(audio), total_samples)
        copy_len = end - start_sample
        if copy_len > 0:
            out[start_sample:end] += audio[:copy_len].astype(np.float64)

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Note patterns
# ---------------------------------------------------------------------------

def _bass_pattern_a() -> list[Note]:
    """4-bar syncopated bass — E1 root with movement."""
    return [
        # Bar 1
        Note(pitch=28, velocity=120, start=0.0,  duration=1.5),
        Note(pitch=28, velocity=110, start=1.75, duration=0.75),
        Note(pitch=31, velocity=100, start=2.75, duration=0.75),
        Note(pitch=28, velocity=120, start=3.5,  duration=0.5),
        # Bar 2
        Note(pitch=28, velocity=115, start=4.0,  duration=1.0),
        Note(pitch=33, velocity=100, start=5.0,  duration=0.75),
        Note(pitch=28, velocity=120, start=6.0,  duration=1.5),
        Note(pitch=31, velocity=110, start=7.5,  duration=0.5),
        # Bar 3
        Note(pitch=28, velocity=127, start=8.0,  duration=0.75),
        Note(pitch=28, velocity=100, start=8.75, duration=0.75),
        Note(pitch=35, velocity=110, start=9.75, duration=0.75),
        Note(pitch=28, velocity=120, start=10.75, duration=1.25),
        # Bar 4
        Note(pitch=40, velocity=110, start=12.0, duration=0.5),
        Note(pitch=28, velocity=120, start=12.75, duration=1.0),
        Note(pitch=33, velocity=100, start=14.0, duration=0.75),
        Note(pitch=28, velocity=127, start=15.0, duration=1.0),
    ]


def _bass_pattern_b() -> list[Note]:
    """4-bar aggressive staccato pattern."""
    notes = []
    pitches = [28, 28, 31, 28, 33, 28, 35, 28,
               28, 40, 28, 31, 28, 33, 28, 28]
    for i, p in enumerate(pitches):
        notes.append(Note(
            pitch=p,
            velocity=100 + (i % 4) * 7,  # accent pattern
            start=i * 1.0,
            duration=0.75,
        ))
    return notes


def _screech_stabs() -> list[Note]:
    """4-bar screech stab pattern — high-register hits."""
    return [
        Note(pitch=52, velocity=110, start=0.0,  duration=0.25),
        Note(pitch=55, velocity=100, start=0.5,  duration=0.25),
        Note(pitch=52, velocity=120, start=1.5,  duration=0.5),
        Note(pitch=59, velocity=100, start=3.0,  duration=0.25),
        Note(pitch=52, velocity=110, start=3.5,  duration=0.5),
        # Bar 2
        Note(pitch=52, velocity=120, start=4.5,  duration=0.25),
        Note(pitch=55, velocity=110, start=5.0,  duration=0.75),
        Note(pitch=52, velocity=100, start=6.5,  duration=0.25),
        Note(pitch=64, velocity=120, start=7.0,  duration=0.5),
        Note(pitch=52, velocity=110, start=7.75, duration=0.25),
        # Bars 3-4 repeat with variation
        Note(pitch=52, velocity=127, start=8.0,  duration=0.5),
        Note(pitch=55, velocity=110, start=9.0,  duration=0.25),
        Note(pitch=59, velocity=120, start=10.0, duration=0.5),
        Note(pitch=52, velocity=100, start=11.0, duration=0.75),
        Note(pitch=64, velocity=127, start=12.0, duration=0.25),
        Note(pitch=52, velocity=110, start=12.5, duration=0.5),
        Note(pitch=55, velocity=120, start=13.5, duration=0.25),
        Note(pitch=52, velocity=100, start=14.0, duration=0.75),
        Note(pitch=52, velocity=127, start=15.0, duration=0.5),
    ]


# ---------------------------------------------------------------------------
# Sidechain compression (simplified inline)
# ---------------------------------------------------------------------------

def apply_sidechain(
    target: np.ndarray,
    kick: np.ndarray,
    sample_rate: int,
    threshold_db: float = -18.0,
    ratio: float = 6.0,
    attack_ms: float = 0.5,
    release_ms: float = 80.0,
) -> np.ndarray:
    """Apply sidechain compression to target driven by kick envelope."""
    import math

    length = min(len(target), len(kick))
    attack_coeff = math.exp(-1.0 / (attack_ms * 0.001 * sample_rate))
    release_coeff = math.exp(-1.0 / (release_ms * 0.001 * sample_rate))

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

    threshold_lin = 10.0 ** (threshold_db / 20.0)
    env_db = np.where(envelope > 0, 20.0 * np.log10(np.maximum(envelope, 1e-10)), -200.0)
    overshoot = env_db - threshold_db
    reduction = np.where(overshoot > 0, overshoot * (1.0 - 1.0 / ratio), 0.0)
    gain = np.power(10.0, -reduction / 20.0)

    result = target[:length].astype(np.float64) * gain
    return result.astype(np.float32)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render_showcase(
    bpm: float = 140.0,
    bars: int = 16,
    sample_rate: int = 44100,
) -> AudioBuffer:
    """Render the full 16-bar showcase."""

    config = EngineConfig(sample_rate=sample_rate, bpm=bpm)
    beats_per_bar = config.time_signature[0]
    total_beats = bars * beats_per_bar
    total_samples = int(total_beats * config.samples_per_beat)
    section_bars = bars // 4
    section_samples = int(section_bars * beats_per_bar * config.samples_per_beat)

    print(f"Rendering {bars}-bar growl showcase at {bpm} BPM")
    print(f"Duration: {total_samples / sample_rate:.1f}s | Sections: {section_bars} bars each")

    # ---- Kick track (full duration) ----
    print("  [1/6] Kick drum...")
    kick = render_kick_track(bars, beats_per_bar, bpm, sample_rate, total_samples)

    # ---- Section 1: Reese bass intro ----
    print("  [2/6] Section 1 — Reese bass intro...")
    reese_notes = _bass_pattern_a()
    reese_audio = _render_notes_with_patch(
        reese_notes, render_reese,
        {"detune_cents": 20.0, "lfo_rate": 0.2},
        section_samples, sample_rate, bpm,
    )
    # Fade in over first 2 beats
    fade_samples = int(2 * config.samples_per_beat)
    fade = np.linspace(0, 1, fade_samples, dtype=np.float32)
    reese_audio[:fade_samples] *= fade

    # ---- Section 2: Wobble bass drop ----
    print("  [3/6] Section 2 — Wobble bass drop...")
    wobble_notes = _bass_pattern_a()
    wobble_audio = _render_notes_with_patch(
        wobble_notes, render_wobble,
        {"wobble_rate": 2.0, "resonance": 0.75},
        section_samples, sample_rate, bpm,
    )

    # ---- Section 3: Growl bass ----
    print("  [4/6] Section 3 — Growl bass (yah-wah)...")
    growl_notes = _bass_pattern_b()
    growl_audio = _render_notes_with_patch(
        growl_notes, render_growl,
        {"vowel": "a", "lfo_rate": 4.0, "lfo_depth": 0.9},
        section_samples, sample_rate, bpm,
    )

    # ---- Section 4: Screech + talking bass climax ----
    print("  [5/6] Section 4 — Screech + talking bass climax...")
    screech_notes = _screech_stabs()
    screech_audio = _render_notes_with_patch(
        screech_notes, render_screech,
        {"mod_index": 14.0, "feedback": 0.4},
        section_samples, sample_rate, bpm,
    )

    talking_notes = _bass_pattern_b()
    talking_audio = _render_notes_with_patch(
        talking_notes, render_talking_bass,
        {"vowel_sequence": "aeiou", "rate": 3.0},
        section_samples, sample_rate, bpm,
    )

    # Blend screech + talking in section 4
    section4 = screech_audio * 0.6 + talking_audio * 0.5

    # Apply some effects to section 4 for extra aggression
    phaser = Phaser(sample_rate, num_stages=4, rate_hz=1.5, depth=0.6, feedback=0.4)
    section4 = phaser.process(section4)

    # ---- Assemble full bass track ----
    bass_full = np.zeros(total_samples, dtype=np.float32)
    s = section_samples
    bass_full[0:s] = reese_audio[:s]
    bass_full[s:2*s] = wobble_audio[:s]
    bass_full[2*s:3*s] = growl_audio[:s]
    bass_full[3*s:min(4*s, total_samples)] = section4[:min(s, total_samples - 3*s)]

    # ---- Sidechain + mix ----
    print("  [6/6] Sidechain compression + master chain...")
    bass_sc = apply_sidechain(bass_full, kick, sample_rate,
                              threshold_db=-16.0, ratio=5.0,
                              attack_ms=0.5, release_ms=100.0)

    # Mix: kick + sidechained bass
    mix_mono = kick * 0.9 + bass_sc * 0.75

    # Stereo widening: slight delay on right channel for width
    delay_samples = int(0.0003 * sample_rate)  # 0.3ms Haas effect
    stereo = np.zeros((2, total_samples), dtype=np.float32)
    stereo[0] = mix_mono
    stereo[1, delay_samples:] = mix_mono[:-delay_samples] if delay_samples > 0 else mix_mono

    stereo_buf = AudioBuffer(data=stereo, sample_rate=sample_rate)

    # Master chain
    master = master_chain(sample_rate)
    mastered = master.process(stereo_buf)
    mastered = normalize(mastered, target_db=-1.0)

    return mastered


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Growl bass showcase demo")
    parser.add_argument("--bpm", type=float, default=140.0)
    parser.add_argument("--bars", type=int, default=16)
    parser.add_argument("--sr", type=int, default=44100)
    parser.add_argument("-o", "--output", default="output/demo_growl.wav")
    args = parser.parse_args()

    result = render_showcase(bpm=args.bpm, bars=args.bars, sample_rate=args.sr)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = result.data
    if data.ndim == 2:
        data = data.T
    sf.write(str(out_path), data, result.sample_rate, subtype="PCM_24")

    print(f"\nDone! {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
