"""Korn 'Narcissistic Cannibal' style industrial/electronic beat.

98 BPM, B minor, aggressive & driving. Electronic nu-metal with dubstep influence.
Uses drum samples extracted from the actual song analysis.

Structure:
  Intro (4 bars)   — filtered aggressive riff, sparse percussion
  Build (4 bars)   — drums fade in, tension rises
  Drop A (8 bars)  — full aggressive beat, heavy distorted bass
  Break (4 bars)   — strip to atmosphere + sub bass
  Drop B (8 bars)  — heavier, more layers, max intensity
  Outro (4 bars)   — decay out

Usage::

    python demo_korn.py                      # writes output/demo_korn.wav
    python demo_korn.py --bpm 100 --seed 7
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.core.config import EngineConfig
from engine.core.types import AudioBuffer, Note
from engine.composition.arrangement import (
    Arrangement, Section, SectionType, Transition,
    render_riser, render_impact,
)
from engine.composition.hihat_engine import HiHatEngine
from engine.synthesis.trap808 import Bass808
from engine.synthesis.drums import DrumKit, create_sample_kit, create_heavy_kit
from engine.synthesis.oscillators import midi_to_hz, render_sine
from engine.synthesis.envelope import ADSREnvelope, render_adsr
from engine.synthesis.patches import render_dark_lead, render_dark_pad, render_pluck
from engine.synthesis.waveshaping import tube_saturation, soft_clip
from engine.synthesis.filters import MoogLadder, SVFilter
from engine.effects.chain import EffectsChain
from engine.effects.spatial import PlateReverb, StereoDelay, StereoWidener
from engine.mixing.mixer import normalize


# ---------------------------------------------------------------------------
# B minor scale: B C# D E F# G A
# Chromatic notes used: A# (Bb) for tension (from analysis)
# ---------------------------------------------------------------------------
B_MINOR = [47, 49, 50, 52, 54, 55, 57]  # B2 C#3 D3 E3 F#3 G3 A3
ROOT = 47  # B2


def _b_minor_note(degree: int, octave_offset: int = 0) -> int:
    """Get MIDI note from scale degree (0-indexed) with octave offset."""
    return B_MINOR[degree % 7] + 12 * (degree // 7 + octave_offset)


# ---------------------------------------------------------------------------
# Pattern generators — industrial/electronic style
# ---------------------------------------------------------------------------

def _industrial_kick(bars: int, bpb: int = 4) -> list[Note]:
    """Aggressive four-on-the-floor with syncopated hits."""
    notes = []
    for bar in range(bars):
        offset = bar * bpb
        # Four on the floor
        for beat in range(bpb):
            notes.append(Note(pitch=36, start=offset + beat, duration=0.25, velocity=120))
        # Syncopated extra hits
        notes.append(Note(pitch=36, start=offset + 0.75, duration=0.25, velocity=90))
        notes.append(Note(pitch=36, start=offset + 2.5, duration=0.25, velocity=95))
        if bar % 2 == 1:
            notes.append(Note(pitch=36, start=offset + 3.75, duration=0.25, velocity=85))
    return notes


def _industrial_snare(bars: int, bpb: int = 4) -> list[Note]:
    """Snare on 2 and 4, with ghost notes for aggression."""
    notes = []
    for bar in range(bars):
        offset = bar * bpb
        # Main hits on 2 and 4
        notes.append(Note(pitch=38, start=offset + 1.0, duration=0.25, velocity=120))
        notes.append(Note(pitch=38, start=offset + 3.0, duration=0.25, velocity=120))
        # Ghost notes for drive
        notes.append(Note(pitch=38, start=offset + 1.75, duration=0.125, velocity=55))
        notes.append(Note(pitch=38, start=offset + 3.5, duration=0.125, velocity=60))
        if bar % 2 == 1:
            notes.append(Note(pitch=38, start=offset + 0.5, duration=0.125, velocity=50))
    return notes


def _industrial_hihat(bars: int, bpm: float) -> list[Note]:
    """Driving 16th-note hi-hats, straight (no swing), varying velocity."""
    notes = []
    for bar in range(bars):
        for step in range(16):
            beat = bar * 4 + step * 0.25
            # Accent pattern: strong on downbeats, medium on 8ths, soft on 16ths
            if step % 4 == 0:
                vel = 110
            elif step % 2 == 0:
                vel = 85
            else:
                vel = 65
            notes.append(Note(pitch=42, start=beat, duration=0.125, velocity=vel))
    return notes


def _bass_pattern(bars: int, bpb: int = 4, style: str = "aggressive") -> list[Note]:
    """Industrial bass pattern — short punchy hits following the kick."""
    notes = []
    # B minor riff: B B D E | B B F# E (repeating 2-bar phrase)
    riff_pitches = [
        # Bar 1: root-based aggression
        (0.0, 35, 0.5, 120),   # B1
        (1.0, 35, 0.25, 110),  # B1
        (1.5, 38, 0.25, 100),  # D2
        (2.0, 40, 0.5, 115),   # E2
        (2.75, 35, 0.25, 95),  # B1
        (3.5, 34, 0.25, 100),  # A#1 — chromatic tension
        # Bar 2: variation
        (4.0, 35, 0.5, 120),   # B1
        (5.0, 35, 0.25, 110),  # B1
        (5.5, 42, 0.25, 105),  # F#2
        (6.0, 40, 0.5, 115),   # E2
        (6.75, 38, 0.25, 100), # D2
        (7.0, 35, 0.5, 110),   # B1
    ]

    phrase_len = 2 * bpb  # 8 beats
    for bar_pair in range(bars // 2):
        offset = bar_pair * phrase_len
        for beat, pitch, dur, vel in riff_pitches:
            if style == "sustained":
                dur = dur * 2.0
            notes.append(Note(pitch=pitch, start=offset + beat, duration=dur, velocity=vel))

    # Handle odd remaining bar
    if bars % 2:
        offset = (bars - 1) * bpb
        for beat, pitch, dur, vel in riff_pitches[:6]:
            notes.append(Note(pitch=pitch, start=offset + beat, duration=dur, velocity=vel))

    return notes


def _riff_notes(bars: int, bpb: int = 4, octave: int = 0) -> list[Note]:
    """Aggressive synth riff in B minor — Korn-style chromatic tension."""
    notes = []
    # 2-bar riff: staccato aggressive motif
    riff = [
        # Bar 1: B minor descent with chromatic color
        (0.0,   _b_minor_note(0, octave), 0.375, 110),   # B
        (0.5,   _b_minor_note(0, octave), 0.25,  100),   # B (repeat for aggression)
        (1.0,   _b_minor_note(6, octave), 0.375, 105),   # A
        (1.5,   _b_minor_note(6, octave) - 1, 0.25, 100), # A# (chromatic)
        (2.0,   _b_minor_note(4, octave), 0.5,   115),   # F#
        (3.0,   _b_minor_note(3, octave), 0.25,  105),   # E
        (3.5,   _b_minor_note(2, octave), 0.25,  100),   # D
        (3.75,  _b_minor_note(0, octave), 0.25,  95),    # B
        # Bar 2: variation with more chromatic movement
        (4.0,   _b_minor_note(0, octave), 0.375, 115),   # B
        (0.5+4, _b_minor_note(0, octave) + 1, 0.25, 90), # C (chromatic passing)
        (1.0+4, _b_minor_note(1, octave), 0.375, 105),   # C#
        (1.5+4, _b_minor_note(2, octave), 0.375, 110),   # D
        (2.0+4, _b_minor_note(3, octave), 0.5,   115),   # E
        (3.0+4, _b_minor_note(4, octave), 0.5,   120),   # F#
        (3.5+4, _b_minor_note(3, octave), 0.25,  100),   # E
        (3.75+4,_b_minor_note(2, octave), 0.25,  95),    # D
    ]

    phrase_len = 2 * bpb
    for pair in range(bars // 2):
        offset = pair * phrase_len
        for beat, pitch, dur, vel in riff:
            notes.append(Note(pitch=pitch, start=offset + beat, duration=dur, velocity=vel))

    if bars % 2:
        offset = (bars - 1) * bpb
        for beat, pitch, dur, vel in riff[:8]:
            notes.append(Note(pitch=pitch, start=offset + beat, duration=dur, velocity=vel))

    return notes


def _dark_chords(bars: int, bpb: int = 4) -> list[Note]:
    """Power chord stabs in B minor — atmospheric tension."""
    notes = []
    # 4-bar chord progression: Bm | G | E5 | F#5
    chords_prog = [
        [_b_minor_note(0, 1), _b_minor_note(2, 1), _b_minor_note(4, 1)],  # Bm
        [_b_minor_note(5, 0), _b_minor_note(0, 1), _b_minor_note(2, 1)],  # G
        [_b_minor_note(3, 1), _b_minor_note(4, 1), _b_minor_note(0, 2)],  # E5 + B
        [_b_minor_note(4, 1), _b_minor_note(6, 1), _b_minor_note(1, 2)],  # F#
    ]

    for bar in range(bars):
        offset = bar * bpb
        chord = chords_prog[bar % 4]
        for pitch in chord:
            notes.append(Note(pitch=pitch, start=offset, duration=bpb * 0.9, velocity=85))
    return notes


# ---------------------------------------------------------------------------
# Render helpers
# ---------------------------------------------------------------------------

def _render_riff(
    notes: list[Note], total_samples: int, sr: int, bpm: float,
    brightness: float = 0.85, distortion: float = 0.6,
) -> np.ndarray:
    """Render aggressive synth riff with distortion."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        tone = render_dark_lead(freq, dur_samp, sr,
                                brightness=brightness, decay_ms=200.0).astype(np.float64)

        # Apply tube saturation for industrial aggression
        if distortion > 0:
            tone_f32 = tone.astype(np.float32)
            tone_f32 = tube_saturation(tone_f32, drive=1.0 + distortion * 4.0)
            tone = tone_f32.astype(np.float64) * 0.7

        tone *= note.velocity / 127.0

        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    return out.astype(np.float32)


def _render_pad(
    notes: list[Note], total_samples: int, sr: int, bpm: float,
) -> np.ndarray:
    """Dark atmospheric pad."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        tone = render_dark_pad(freq, dur_samp, sr,
                               morph_rate=0.15, reverb_decay=1.5).astype(np.float64)

        env = render_adsr(
            ADSREnvelope(attack=0.3, decay=0.4, sustain=0.6, release=1.0),
            note.duration * beats_to_sec, sr,
        )
        if len(env) < dur_samp:
            env = np.pad(env, (0, dur_samp - len(env)))
        tone = tone * env[:dur_samp] * (note.velocity / 127.0)

        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    return out.astype(np.float32)


def _sidechain(target: np.ndarray, trigger: np.ndarray, sr: int,
               attack_ms: float = 1.0, release_ms: float = 100.0,
               duck_db: float = -6.0) -> np.ndarray:
    """Aggressive sidechain ducking for industrial pumping."""
    length = min(len(target), len(trigger))
    att = math.exp(-1.0 / (attack_ms * 0.001 * sr))
    rel = math.exp(-1.0 / (release_ms * 0.001 * sr))

    abs_t = np.abs(trigger[:length].astype(np.float64))
    env = np.zeros(length, dtype=np.float64)
    e = 0.0
    for i in range(length):
        s = abs_t[i]
        if s > e:
            e = att * e + (1 - att) * s
        else:
            e = rel * e + (1 - rel) * s
        env[i] = e

    thr_lin = 10 ** (-15.0 / 20.0)
    duck_lin = 10 ** (duck_db / 20.0)
    mask = env > thr_lin
    gain = np.ones(length, dtype=np.float64)
    gain[mask] = duck_lin + (1.0 - duck_lin) * (1.0 - np.minimum(env[mask] / (np.max(env) + 1e-10), 1.0))

    return (target[:length].astype(np.float64) * gain).astype(np.float32)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render_korn_beat(
    bpm: float = 98.0,
    sample_rate: int = 44100,
    seed: int = 42,
) -> AudioBuffer:
    """Render a Narcissistic Cannibal-style industrial beat."""

    config = EngineConfig(sample_rate=sample_rate, bpm=bpm)
    bpb = config.time_signature[0]
    beats_to_sec = 60.0 / bpm

    # ---- Build arrangement ----
    arr = Arrangement(config)
    arr.add_section(Section("intro", SectionType.INTRO, 4, {}, intensity=0.4))
    arr.add_section(Section("build", SectionType.BUILD, 4, {}, intensity=0.7),
                    Transition("crossfade", 2.0))
    arr.add_section(Section("drop_a", SectionType.DROP, 8, {}, intensity=1.0),
                    Transition("riser", 4.0))
    arr.add_section(Section("break", SectionType.BREAKDOWN, 4, {}, intensity=0.3),
                    Transition("cut"))
    arr.add_section(Section("drop_b", SectionType.DROP, 8, {}, intensity=1.0),
                    Transition("riser", 4.0))
    arr.add_section(Section("outro", SectionType.OUTRO, 4, {}, intensity=0.2),
                    Transition("crossfade", 2.0))

    timeline = arr.get_timeline()
    total_samples = arr.total_samples
    total_sec = total_samples / sample_rate

    print(f"Korn Industrial Beat: {arr.total_bars} bars at {bpm} BPM ({total_sec:.1f}s)")
    for e in timeline:
        print(f"  {e['name']:15s} {e['section_type']:12s} bars={e['bars']:2d} intensity={e['intensity']:.1f}")

    section_map = {e["name"]: e for e in timeline}

    # ---- Load drum kit ----
    print("\n  [1/6] Loading drum kit...")
    # Try extracted kit from song analysis first, then fallback
    extracted_kit_dir = Path("output/narcissistic_cannibal/extracted_kit")
    kit_808_dir = Path("samples/808")

    if extracted_kit_dir.exists():
        kit = create_sample_kit(extracted_kit_dir, sample_rate)
        print("         (using extracted Korn samples)")
        # The extracted kit might lack kicks — supplement from 808 kit
        if kit_808_dir.exists():
            kick_kit = create_sample_kit(kit_808_dir, sample_rate)
            print("         (+ 808 kit for kicks)")
        else:
            kick_kit = create_heavy_kit(sample_rate)
    elif kit_808_dir.exists():
        kit = create_sample_kit(kit_808_dir, sample_rate)
        kick_kit = kit
        print("         (using 808 sample kit)")
    else:
        kit = create_heavy_kit(sample_rate)
        kick_kit = kit
        print("         (using synthesized kit)")

    # ---- Generate patterns per section ----
    print("  [2/6] Generating patterns...")

    drum_patterns: dict[str, dict[str, list[Note]]] = {}

    # Intro: sparse percussion, building
    intro_hh = HiHatEngine(bars=4, bpm=bpm, base_division="8th", swing=0.0)
    drum_patterns["intro"] = {
        "hihat": intro_hh.generate_base(velocity_base=60).all_notes,
    }

    # Build: full drums fading in
    drum_patterns["build"] = {
        "kick": _industrial_kick(4),
        "snare": _industrial_snare(4),
        "hihat": _industrial_hihat(4, bpm),
    }

    # Drop A: full aggression
    drum_patterns["drop_a"] = {
        "kick": _industrial_kick(8),
        "snare": _industrial_snare(8),
        "hihat": _industrial_hihat(8, bpm),
    }

    # Break: sparse, atmospheric
    break_hh = HiHatEngine(bars=4, bpm=bpm, base_division="8th", swing=0.0)
    # Sparse break: only use every other hit for quarter-note feel
    break_notes = [n for i, n in enumerate(break_hh.generate_base(velocity_base=50).all_notes)
                   if i % 2 == 0]
    drum_patterns["break"] = {"hihat": break_notes}

    # Drop B: maximum aggression
    drop_b_kick = _industrial_kick(8)
    drop_b_snare = _industrial_snare(8)
    drop_b_hh = _industrial_hihat(8, bpm)
    drum_patterns["drop_b"] = {
        "kick": drop_b_kick,
        "snare": drop_b_snare,
        "hihat": drop_b_hh,
    }

    # Outro: decaying
    outro_hh = HiHatEngine(bars=4, bpm=bpm, base_division="8th", swing=0.0)
    drum_patterns["outro"] = {
        "kick": [Note(pitch=36, start=i * 4.0, duration=0.25, velocity=100)
                 for i in range(4)],
        "hihat": outro_hh.generate_base(velocity_base=55).all_notes,
    }

    # ---- Bass patterns ----
    bass_patterns: dict[str, list[Note]] = {}
    bass_patterns["intro"] = _bass_pattern(4, style="sustained")
    bass_patterns["build"] = _bass_pattern(4, style="aggressive")
    bass_patterns["drop_a"] = _bass_pattern(8, style="aggressive")
    bass_patterns["break"] = _bass_pattern(4, style="sustained")
    bass_patterns["drop_b"] = _bass_pattern(8, style="aggressive")
    bass_patterns["outro"] = _bass_pattern(4, style="sustained")

    # ---- Render drums ----
    print("  [3/6] Rendering drums...")
    drum_audio = np.zeros(total_samples, dtype=np.float32)
    kick_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        patterns = drum_patterns.get(name, {})
        if not patterns:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]

        # Render kicks separately (use kick_kit which has proper kick samples)
        kick_notes = [n for track, notes in patterns.items()
                      for n in notes if n.pitch in (35, 36)]
        other_notes = [n for track, notes in patterns.items()
                       for n in notes if n.pitch not in (35, 36)]

        if kick_notes:
            rendered = kick_kit.render_pattern(kick_notes, sec_samples, bpm)
            e = min(s + len(rendered), total_samples)
            drum_audio[s:e] += rendered[:e - s]
            kick_audio[s:e] += rendered[:e - s]

        if other_notes:
            rendered = kit.render_pattern(other_notes, sec_samples, bpm)
            e = min(s + len(rendered), total_samples)
            drum_audio[s:e] += rendered[:e - s]

    # ---- Render 808 bass ----
    print("  [4/6] Rendering bass...")
    bass808 = Bass808(sample_rate=sample_rate)
    bass808.amp_decay_ms = 600.0
    bass808.saturation_drive = 3.5
    bass808.pitch_env_semitones = 5.0
    bass808.pitch_env_decay_ms = 30.0
    bass_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        notes = bass_patterns.get(name, [])
        if not notes:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]

        kick_notes = [n for n in drum_patterns.get(name, {}).get("kick", [])
                      if n.pitch in (35, 36)]
        if kick_notes:
            rendered = bass808.render_with_kick(notes, kick_notes, sec_samples, bpm, duck_db=-6.0)
        else:
            rendered = bass808.render_pattern(notes, sec_samples, bpm)

        # Extra distortion for industrial character
        rendered = tube_saturation(rendered, drive=2.5) * 0.7

        e = min(s + len(rendered), total_samples)
        bass_audio[s:e] += rendered[:e - s]

    # ---- Render synth riff + pad ----
    print("  [5/6] Rendering synths...")
    riff_audio = np.zeros(total_samples, dtype=np.float32)
    pad_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        sec_samples = entry["end_sample"] - entry["start_sample"]
        sec_bars = entry["bars"]
        s = entry["start_sample"]
        intensity = entry["intensity"]

        # Riff — all sections
        riff_notes = _riff_notes(sec_bars, bpb, octave=1)  # B3 range
        brightness = 0.6 + intensity * 0.3
        distortion = 0.3 + intensity * 0.5
        rendered = _render_riff(riff_notes, sec_samples, sample_rate, bpm,
                                brightness=brightness, distortion=distortion)

        # Filter for low-intensity sections
        if intensity < 0.5:
            ladder = MoogLadder(sample_rate)
            cutoff = 500.0 + intensity * 3000.0
            rendered = ladder.process(rendered, cutoff_hz=cutoff, resonance=0.35)

        e = min(s + len(rendered), total_samples)
        riff_audio[s:e] += rendered[:e - s]

        # Pad — breakdown + outro for atmosphere, drops for density
        if name in ("break", "outro", "drop_a", "drop_b"):
            chord_notes = _dark_chords(sec_bars, bpb)
            rendered = _render_pad(chord_notes, sec_samples, sample_rate, bpm)
            level = 0.5 if name in ("break", "outro") else 0.25
            rendered *= level
            e = min(s + len(rendered), total_samples)
            pad_audio[s:e] += rendered[:e - s]

    # ---- Transitions ----
    print("  [6/6] Mixing and mastering...")
    fx_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        s = entry["start_sample"]
        if name in ("drop_a", "drop_b"):
            riser = render_riser(4.0, config, start_freq=200.0, end_freq=8000.0)
            rs = s - len(riser)
            if rs >= 0:
                e = min(rs + len(riser), total_samples)
                fx_audio[rs:e] += riser[:e - rs] * 0.5

            impact = render_impact(config, freq=40.0, decay=1.5)
            e = min(s + len(impact), total_samples)
            if e > s:
                fx_audio[s:e] += impact[:e - s] * 0.7

    # ---- Spatial processing ----
    # Riff: short reverb for space without washing out aggression
    riff_reverb = PlateReverb(sample_rate, decay=1.0, damping=0.6, mix=0.20, room_size=0.6)
    riff_processed = riff_reverb.process(riff_audio)

    # Pad: larger reverb for atmosphere
    pad_reverb = PlateReverb(sample_rate, decay=2.5, damping=0.3, mix=0.45, room_size=1.0)
    pad_processed = pad_reverb.process(pad_audio)

    # Sidechain synths to kick + bass for pumping effect
    trigger = kick_audio * 0.8 + bass_audio * 0.2
    riff_processed = _sidechain(riff_processed, trigger, sample_rate,
                                attack_ms=1.0, release_ms=80.0, duck_db=-5.0)
    pad_processed = _sidechain(pad_processed, trigger, sample_rate,
                               attack_ms=2.0, release_ms=150.0, duck_db=-4.0)

    # ---- Final mix ----
    mix_mono = (
        drum_audio * 0.85
        + bass_audio * 0.90
        + riff_processed * 0.50
        + pad_processed * 0.30
        + fx_audio * 0.35
    )

    # Stereo
    stereo = np.zeros((2, total_samples), dtype=np.float32)
    stereo[0] = mix_mono
    stereo[1] = mix_mono

    # Stereo width
    widener = StereoWidener(sample_rate, width=1.4, haas_delay_ms=0.3)
    stereo = widener.process(stereo)

    stereo_buf = AudioBuffer(data=stereo, sample_rate=sample_rate)

    # Master chain: aggressive for industrial
    master = (
        EffectsChain(sample_rate)
        .add_highpass(cutoff_hz=30.0)
        .add_compressor(threshold_db=-8.0, ratio=4.0, attack_ms=3.0, release_ms=80.0)
        .add_gain(gain_db=2.0)
        .add_limiter(threshold_db=-0.5, release_ms=80.0)
    )

    mastered = master.process(stereo_buf)
    mastered = normalize(mastered, target_db=-1.0)
    return mastered


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Korn-style industrial beat")
    parser.add_argument("--bpm", type=float, default=98.0)
    parser.add_argument("--sr", type=int, default=44100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", default="output/demo_korn.wav")
    args = parser.parse_args()

    result = render_korn_beat(bpm=args.bpm, sample_rate=args.sr, seed=args.seed)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = result.data
    if data.ndim == 2:
        data = data.T
    sf.write(str(out_path), data, result.sample_rate, subtype="PCM_24")

    peak = np.max(np.abs(data))
    rms = np.sqrt(np.mean(data**2))
    print(f"\nDone! {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"  Peak: {20 * np.log10(peak + 1e-10):.1f} dBFS")
    print(f"  RMS:  {20 * np.log10(rms + 1e-10):.1f} dBFS")
    print(f"  Duration: {len(data) / result.sample_rate:.1f}s")


if __name__ == "__main__":
    main()
