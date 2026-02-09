"""Deadmau5-style progressive deep bass track built around the ultra sub bass preset.

125 BPM, F minor, maximum physical sub-bass impact.
Pure sine sub with 6s decay, 150ms glide, subtle 1-semitone thump.
Everything else serves the bass: filtered pad, minimal melody, heavy sidechain pump.

Structure (48 bars, ~92 seconds):
  Intro (8 bars)      -- filtered pad slowly opening, sparse hats, no bass
  Bass Intro (8 bars) -- ultra sub enters on F1, pad opening, kick 4-on-floor
  Build (8 bars)      -- filter sweep 300Hz->4kHz, hats intensify, bass melodic
  Drop (16 bars)      -- full arrangement, bass dominant, deep sub glides
  Outro (8 bars)      -- filter closes, bass sustains, elements fade

Usage::

    python demo_deepbass.py                  # writes output/demo_deepbass.wav
    python demo_deepbass.py --bpm 128
    python demo_deepbass.py -o my_track.wav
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
    render_riser, render_impact, render_reverse_crash,
)
from engine.synthesis.trap808 import Bass808
from engine.synthesis.drums import DrumKit, create_heavy_kit, create_sample_kit
from engine.synthesis.oscillators import midi_to_hz, render_sine, render_lfo
from engine.synthesis.envelope import ADSREnvelope, render_adsr
from engine.synthesis.patches import render_dark_pad, render_dark_lead, render_pluck
from engine.synthesis.filters import MoogLadder
from engine.effects.chain import EffectsChain
from engine.effects.spatial import PlateReverb, Chorus, StereoDelay, StereoWidener
from engine.mixing.mixer import normalize


# ---------------------------------------------------------------------------
# F minor scale reference
# ---------------------------------------------------------------------------
# F minor: F  G  Ab  Bb  C  Db  Eb
# MIDI:    29 31  32  34  36  37  39  (octave 1)
#          41 43  44  46  48  49  51  (octave 2)
#          53 55  56  58  60  61  63  (octave 3)

F1 = 29
G1 = 31
Ab1 = 32
Bb1 = 34
C2 = 36
Db2 = 37
Eb2 = 39
F2 = 41

# Lower register for deep sub weight
C1 = 24
Db1 = 25
Eb1 = 27


# ---------------------------------------------------------------------------
# Ultra sub bass preset (inline)
# ---------------------------------------------------------------------------

def _create_ultra_sub(sample_rate: int) -> Bass808:
    """Ultra sub 808 -- pure sine, 6s decay, smooth glide.

    Maximum chest rattle with zero harmonic clutter.
    """
    bass808 = Bass808(sample_rate)
    bass808.amp_decay_ms = 6000.0
    bass808.osc2_mix = 0.0
    bass808.saturation_drive = 0.0
    bass808.pitch_env_semitones = 1.0
    bass808.pitch_env_decay_ms = 15.0
    bass808.glide_time_ms = 150.0
    return bass808


# ---------------------------------------------------------------------------
# Sidechain pump -- the Deadmau5 pump
# ---------------------------------------------------------------------------

def _sidechain_pump(
    bpm: float,
    num_samples: int,
    sr: int,
    depth_db: float = -8.0,
    shape: str = "exp",
) -> np.ndarray:
    """Beat-synced gain envelope -- the Deadmau5 pump."""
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

        # Fast attack (first 1% of beat)
        att_len = max(1, length // 100)
        curve[:att_len] = np.linspace(1.0, duck_lin, att_len)

        gain[start:end] = curve.astype(np.float32)

    return gain


# ---------------------------------------------------------------------------
# Bass patterns in F minor
# ---------------------------------------------------------------------------

def _bass_intro_pattern(bars: int, bpb: int) -> list[Note]:
    """Sustained F1 notes, 4 beats each -- pure weight, no movement."""
    notes = []
    for bar in range(bars):
        beat = bar * bpb
        notes.append(Note(pitch=F1, velocity=120, start=beat, duration=4.0))
    return notes


def _bass_build_pattern(bars: int, bpb: int) -> list[Note]:
    """F1->Ab1->Bb1->F1 progression, notes get shorter as tension builds."""
    notes = []
    # 2-bar chord loop: F1(2b) Ab1(2b) Bb1(2b) F1(2b)
    chord_pitches = [F1, Ab1, Bb1, F1]
    reps = bars // 4
    for rep in range(reps):
        base_beat = rep * 4 * bpb
        # First half: 2-beat sustained notes
        if rep == 0:
            durations = [4.0, 4.0, 4.0, 4.0]
        else:
            # Second rep: shorter, more rhythmic
            durations = [3.0, 3.0, 3.0, 3.0]

        beat_offset = 0.0
        for pitch, dur in zip(chord_pitches, durations):
            notes.append(Note(
                pitch=pitch, velocity=120,
                start=base_beat + beat_offset, duration=dur,
            ))
            beat_offset += 4.0

    return notes


def _bass_drop_pattern(bars: int, bpb: int) -> list[Note]:
    """Deep sub patterns with glides -- F1, Eb1, Db1, C1, F1.

    More rhythmic with some 8th-note hits for bounce.
    Maximum physical impact in the C1-F1 range (29-41 Hz).
    """
    notes = []
    # 4-bar loop repeated
    reps = bars // 4

    for rep in range(reps):
        base = rep * 4 * bpb

        # Bar 1: F1 sustained with an 8th note pickup
        notes.append(Note(pitch=F1, velocity=127, start=base + 0.0, duration=3.5))
        notes.append(Note(pitch=F1, velocity=100, start=base + 3.5, duration=0.5))

        # Bar 2: Eb1 -> glide down to Db1
        notes.append(Note(pitch=Eb1, velocity=120, start=base + 4.0, duration=2.0))
        notes.append(Note(pitch=Db1, velocity=115, start=base + 6.0, duration=2.0))

        # Bar 3: C1 sustained -- maximum sub weight
        notes.append(Note(pitch=C1, velocity=127, start=base + 8.0, duration=3.0))
        notes.append(Note(pitch=C1, velocity=100, start=base + 11.0, duration=0.5))
        notes.append(Note(pitch=Eb1, velocity=105, start=base + 11.5, duration=0.5))

        # Bar 4: Walk back up to F1 for loop
        notes.append(Note(pitch=F1, velocity=120, start=base + 12.0, duration=2.0))
        notes.append(Note(pitch=Eb1, velocity=110, start=base + 14.0, duration=1.0))
        notes.append(Note(pitch=F1, velocity=115, start=base + 15.0, duration=1.0))

    return notes


def _bass_outro_pattern(bars: int, bpb: int) -> list[Note]:
    """Sustained F1 fading out -- end on a long sub note."""
    notes = []
    # First 4 bars: F1 half notes
    for bar in range(min(4, bars)):
        beat = bar * bpb
        notes.append(Note(pitch=F1, velocity=110, start=beat, duration=4.0))
    # Last 4 bars: one long sustained F1
    if bars > 4:
        notes.append(Note(pitch=F1, velocity=100, start=4 * bpb, duration=(bars - 4) * bpb))
    return notes


# ---------------------------------------------------------------------------
# Pad chord patterns in F minor: Fm -> Db -> Ab -> Eb
# ---------------------------------------------------------------------------

def _pad_chords(bars: int, bpb: int) -> list[Note]:
    """Fm -> Db -> Ab -> Eb, each chord lasting 1 bar.

    Voices in octave 3-4 range to stay out of sub territory.
    """
    # Fm = F3 Ab3 C4   (MIDI 53 56 60)
    # Db = Db3 F3 Ab3  (MIDI 49 53 56)
    # Ab = Ab3 C4 Eb4  (MIDI 56 60 63)
    # Eb = Eb3 G3 Bb3  (MIDI 51 55 58)
    chords = [
        [53, 56, 60],  # Fm
        [49, 53, 56],  # Db
        [56, 60, 63],  # Ab
        [51, 55, 58],  # Eb
    ]

    notes = []
    reps = max(1, bars // 4)
    for rep in range(reps):
        for ci, chord in enumerate(chords):
            bar_idx = rep * 4 + ci
            if bar_idx >= bars:
                break
            beat = bar_idx * bpb
            for pitch in chord:
                notes.append(Note(
                    pitch=pitch, velocity=80, start=beat, duration=4.0,
                ))
    return notes


# ---------------------------------------------------------------------------
# Minimal melody (drop only) -- Deadmau5 style: few notes, hypnotic
# ---------------------------------------------------------------------------

def _drop_melody(bars: int, bpb: int) -> list[Note]:
    """Minimal, hypnotic melody. Just a few notes repeating.

    F4 -> Eb4 -> Db4 -> C4 -- descending, dark, simple.
    """
    # Very sparse: one note per bar, not every bar
    # MIDI: F4=65, Eb4=63, Db4=61, C4=60
    motif = [
        (65, 0.0, 1.5),   # F4 on beat 1
        (63, 4.0, 1.5),   # Eb4 on bar 2 beat 1
        (61, 10.0, 2.0),  # Db4 bar 3 beat 3
        (60, 14.0, 2.0),  # C4 bar 4 beat 3
    ]

    notes = []
    reps = max(1, bars // 4)
    for rep in range(reps):
        base = rep * 4 * bpb
        for pitch, start, dur in motif:
            notes.append(Note(
                pitch=pitch, velocity=70, start=base + start, duration=dur,
            ))
    return notes


# ---------------------------------------------------------------------------
# Drum patterns
# ---------------------------------------------------------------------------

def _four_on_floor(bars: int, bpb: int) -> list[Note]:
    """Classic four-on-the-floor kick pattern."""
    notes = []
    for bar in range(bars):
        for beat in range(bpb):
            notes.append(Note(
                pitch=36, velocity=110, start=bar * bpb + beat, duration=0.5,
            ))
    return notes


def _hihat_sparse(bars: int, bpb: int) -> list[Note]:
    """Sparse 8th-note hi-hats with low velocity."""
    notes = []
    for bar in range(bars):
        for eighth in range(bpb * 2):
            beat = bar * bpb + eighth * 0.5
            vel = 70 if eighth % 2 == 0 else 55
            notes.append(Note(pitch=42, velocity=vel, start=beat, duration=0.25))
    return notes


def _hihat_building(bars: int, bpb: int, seed: int = 42) -> list[Note]:
    """Hi-hats that get denser over time -- 8th -> 16th with ghost notes."""
    rng = np.random.RandomState(seed)
    notes = []
    for bar in range(bars):
        progress = bar / max(bars - 1, 1)
        # Start with 8th notes, evolve to 16th notes
        if progress < 0.5:
            div = 2  # 8th notes
        else:
            div = 4  # 16th notes

        for step in range(bpb * div):
            beat = bar * bpb + step / div
            if div == 4 and step % 2 == 1:
                # Ghost notes on the off-16ths
                vel = 40 + int(30 * progress)
                if rng.random() > 0.6:
                    continue  # skip some for variation
            else:
                vel = 60 + int(30 * progress)
            notes.append(Note(pitch=42, velocity=vel, start=beat, duration=0.125))

    return notes


def _hihat_drop(bars: int, bpb: int, seed: int = 42) -> list[Note]:
    """Full 16th hi-hats with occasional open hats for groove."""
    rng = np.random.RandomState(seed)
    notes = []
    for bar in range(bars):
        for step in range(bpb * 4):
            beat = bar * bpb + step / 4.0
            # Open hat every 2 bars on beat 2.5
            if step == 10 and bar % 2 == 1:
                notes.append(Note(pitch=46, velocity=85, start=beat, duration=0.5))
                continue
            # Closed hat with velocity variation
            vel = 75 if step % 4 == 0 else (55 if step % 2 == 0 else 40)
            # Skip some off-beat 16ths for humanization
            if step % 4 != 0 and rng.random() > 0.7:
                continue
            notes.append(Note(pitch=42, velocity=vel, start=beat, duration=0.125))

    return notes


# ---------------------------------------------------------------------------
# Melody and pad rendering helpers
# ---------------------------------------------------------------------------

def _render_melody(
    notes: list[Note],
    total_samples: int,
    sample_rate: int,
    bpm: float,
    timbre: str = "pluck",
) -> np.ndarray:
    """Render a melody line -- minimal, sidechained, way behind the bass."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sample_rate)
        dur_sec = note.duration * beats_to_sec
        dur_samp = int(dur_sec * sample_rate)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)

        if timbre == "pluck":
            tone = render_pluck(freq, dur_samp, sample_rate,
                                brightness=0.4, decay_ms=500.0).astype(np.float64)
        elif timbre == "lead":
            tone = render_dark_lead(freq, dur_samp, sample_rate,
                                    brightness=0.3, decay_ms=400.0).astype(np.float64)
        else:
            sine, _ = render_sine(freq, dur_samp, sample_rate)
            tone = sine.astype(np.float64)

        tone = tone * (note.velocity / 127.0)

        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    return out.astype(np.float32)


def _render_pad(
    chord_notes: list[Note],
    total_samples: int,
    sample_rate: int,
    bpm: float,
) -> np.ndarray:
    """Render sustained pad chords -- warm wavetable morphing + reverb."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in chord_notes:
        start = int(note.start * beats_to_sec * sample_rate)
        dur_sec = note.duration * beats_to_sec
        dur_samp = int(dur_sec * sample_rate)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)

        # Dark pad: slow morph, long reverb
        tone = render_dark_pad(freq, dur_samp, sample_rate,
                               morph_rate=0.08, reverb_decay=3.0).astype(np.float64)

        # Slow attack envelope -- Deadmau5 pads swell in gradually
        env = render_adsr(
            ADSREnvelope(attack=0.6, decay=0.3, sustain=0.8, release=2.0),
            dur_sec, sample_rate,
        )
        if len(env) < dur_samp:
            env = np.pad(env, (0, dur_samp - len(env)))
        tone = tone * env[:dur_samp] * (note.velocity / 127.0)

        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render_deepbass(
    bpm: float = 125.0,
    sample_rate: int = 44100,
    seed: int = 42,
) -> AudioBuffer:
    """Render a complete Deadmau5-style progressive deep bass track."""

    config = EngineConfig(sample_rate=sample_rate, bpm=bpm)
    bpb = config.time_signature[0]
    beats_to_sec = 60.0 / bpm

    # ---- Build arrangement ----
    arr = Arrangement(config)
    arr.add_section(Section("intro", SectionType.INTRO, 8, {}, intensity=0.2))
    arr.add_section(Section("bass_intro", SectionType.VERSE, 8, {}, intensity=0.5),
                    Transition("crossfade", 4.0))
    arr.add_section(Section("build", SectionType.BUILD, 8, {}, intensity=0.7),
                    Transition("crossfade", 4.0))
    arr.add_section(Section("drop", SectionType.DROP, 16, {}, intensity=1.0),
                    Transition("riser", 8.0))
    arr.add_section(Section("outro", SectionType.OUTRO, 8, {}, intensity=0.3),
                    Transition("crossfade", 4.0))

    timeline = arr.get_timeline()
    total_samples = arr.total_samples
    total_sec = total_samples / sample_rate

    print(f"Deep Bass Track: {arr.total_bars} bars at {bpm} BPM ({total_sec:.1f}s)")
    for e in timeline:
        print(f"  {e['name']:15s} {e['section_type']:12s} bars={e['bars']:2d} intensity={e['intensity']:.1f}")

    section_map = {e["name"]: e for e in timeline}

    # ---- Ultra sub bass ----
    print("\n  [1/7] Setting up ultra sub bass...")
    bass808 = _create_ultra_sub(sample_rate)

    # Per-section bass patterns
    bass_patterns: dict[str, list[Note]] = {
        "intro": [],  # No bass in intro
        "bass_intro": _bass_intro_pattern(8, bpb),
        "build": _bass_build_pattern(8, bpb),
        "drop": _bass_drop_pattern(16, bpb),
        "outro": _bass_outro_pattern(8, bpb),
    }

    # ---- Drum patterns ----
    print("  [2/7] Generating drum patterns...")
    drum_patterns: dict[str, list[Note]] = {
        "intro": _hihat_sparse(8, bpb),
        "bass_intro": _four_on_floor(8, bpb) + _hihat_sparse(8, bpb),
        "build": _four_on_floor(8, bpb) + _hihat_building(8, bpb, seed),
        "drop": _four_on_floor(16, bpb) + _hihat_drop(16, bpb, seed),
        "outro": _hihat_sparse(8, bpb),
    }

    # ---- Pad patterns ----
    pad_patterns: dict[str, list[Note]] = {
        "intro": _pad_chords(8, bpb),
        "bass_intro": _pad_chords(8, bpb),
        "build": _pad_chords(8, bpb),
        "drop": _pad_chords(16, bpb),
        "outro": _pad_chords(8, bpb),
    }

    # ---- Melody pattern (drop only) ----
    melody_patterns: dict[str, list[Note]] = {
        "drop": _drop_melody(16, bpb),
    }

    # ---- Render drums ----
    print("  [3/7] Rendering drums...")
    samples_dir = Path("samples/808")
    if samples_dir.exists():
        kit = create_sample_kit(samples_dir, sample_rate)
        print("         (using sample-based 808 kit)")
    else:
        kit = create_heavy_kit(sample_rate)
        print("         (using synthesized kit)")

    drum_audio = np.zeros(total_samples, dtype=np.float32)
    kick_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        notes = drum_patterns.get(name, [])
        if not notes:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]

        rendered = kit.render_pattern(notes, sec_samples, bpm)
        e = min(s + len(rendered), total_samples)
        drum_audio[s:e] += rendered[:e - s]

        # Extract kick for sidechain reference
        kick_notes = [n for n in notes if n.pitch in (35, 36)]
        if kick_notes:
            kick_rendered = kit.render_pattern(kick_notes, sec_samples, bpm)
            e = min(s + len(kick_rendered), total_samples)
            kick_audio[s:e] += kick_rendered[:e - s]

    # ---- Render ultra sub bass ----
    print("  [4/7] Rendering ultra sub bass...")
    bass_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        notes = bass_patterns.get(name, [])
        if not notes:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]

        rendered = bass808.render_pattern(notes, sec_samples, bpm)
        e = min(s + len(rendered), total_samples)
        bass_audio[s:e] += rendered[:e - s]

    # ---- Render pads ----
    print("  [5/7] Rendering pads...")
    pad_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        notes = pad_patterns.get(name, [])
        if not notes:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]

        rendered = _render_pad(notes, sec_samples, sample_rate, bpm)

        # --- Per-section filter treatment ---
        ladder = MoogLadder(sample_rate)

        if name == "intro":
            # Slowly opening filter: 200Hz -> 800Hz over 8 bars
            cutoff = np.exp(np.linspace(
                np.log(200.0), np.log(800.0), sec_samples,
            )).astype(np.float32)
            rendered = ladder.process(rendered, cutoff_hz=cutoff, resonance=0.3)

        elif name == "bass_intro":
            # Continue opening: 800Hz -> 1500Hz
            cutoff = np.exp(np.linspace(
                np.log(800.0), np.log(1500.0), sec_samples,
            )).astype(np.float32)
            rendered = ladder.process(rendered, cutoff_hz=cutoff, resonance=0.25)

        elif name == "build":
            # Main filter sweep: 300Hz -> 4kHz over 8 bars
            cutoff = np.exp(np.linspace(
                np.log(300.0), np.log(4000.0), sec_samples,
            )).astype(np.float32)
            rendered = ladder.process(rendered, cutoff_hz=cutoff, resonance=0.3)

        elif name == "drop":
            # Filter fully open -- just gentle LP to keep it warm
            rendered = ladder.process(rendered, cutoff_hz=5000.0, resonance=0.15)

        elif name == "outro":
            # Filter closing back down: 3000Hz -> 300Hz
            cutoff = np.exp(np.linspace(
                np.log(3000.0), np.log(300.0), sec_samples,
            )).astype(np.float32)
            rendered = ladder.process(rendered, cutoff_hz=cutoff, resonance=0.3)

        e = min(s + len(rendered), total_samples)
        pad_audio[s:e] += rendered[:e - s]

    # ---- Render melody (drop only) ----
    print("  [6/7] Rendering melody...")
    melody_audio = np.zeros(total_samples, dtype=np.float32)

    for name, entry in section_map.items():
        notes = melody_patterns.get(name, [])
        if not notes:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]

        rendered = _render_melody(notes, sec_samples, sample_rate, bpm, "pluck")

        # Add reverb for depth -- melody sits far back in the mix
        mel_reverb = PlateReverb(sample_rate, decay=2.5, damping=0.4, mix=0.45, room_size=1.0)
        rendered = mel_reverb.process(rendered)

        e = min(s + len(rendered), total_samples)
        melody_audio[s:e] += rendered[:e - s]

    # ---- Transitions / FX ----
    fx_audio = np.zeros(total_samples, dtype=np.float32)

    # Riser before drop
    drop_entry = section_map["drop"]
    riser = render_riser(8.0, config, start_freq=100.0, end_freq=4000.0)
    rs = drop_entry["start_sample"] - len(riser)
    if rs >= 0:
        re = min(rs + len(riser), total_samples)
        fx_audio[rs:re] += riser[:re - rs] * 0.4

    # Impact at drop start
    impact = render_impact(config, freq=30.0, decay=2.5)
    ds = drop_entry["start_sample"]
    de = min(ds + len(impact), total_samples)
    if de > ds:
        fx_audio[ds:de] += impact[:de - ds] * 0.5

    # Reverse crash before bass_intro
    bass_intro_entry = section_map["bass_intro"]
    crash = render_reverse_crash(4.0, config)
    cs = bass_intro_entry["start_sample"] - len(crash)
    if cs >= 0:
        ce = min(cs + len(crash), total_samples)
        fx_audio[cs:ce] += crash[:ce - cs] * 0.25

    # ---- Mix ----
    print("  [7/7] Mixing and mastering...")

    # -- Sidechain pump on pad and melody (NOT on bass) --
    # Generate pump envelope for sections with kick
    pump_sections = ["bass_intro", "build", "drop"]
    pump_gain = np.ones(total_samples, dtype=np.float32)

    for name in pump_sections:
        entry = section_map[name]
        s = entry["start_sample"]
        sec_samples = entry["end_sample"] - s

        # Heavier pump on drop
        if name == "drop":
            sec_pump = _sidechain_pump(bpm, sec_samples, sample_rate, depth_db=-10.0)
        else:
            sec_pump = _sidechain_pump(bpm, sec_samples, sample_rate, depth_db=-6.0)

        e = min(s + sec_samples, total_samples)
        pump_gain[s:e] = sec_pump[:e - s]

    # Apply sidechain to pad and melody (NOT bass)
    pad_pumped = pad_audio * pump_gain
    melody_pumped = melody_audio * pump_gain

    # -- Pad spatial processing --
    pad_reverb = PlateReverb(sample_rate, decay=3.5, damping=0.3, mix=0.40, room_size=1.2)
    pad_processed = pad_reverb.process(pad_pumped)

    # -- Volume fades for intro/outro --
    # Intro: fade drums in over first 4 bars
    intro_entry = section_map["intro"]
    intro_samples = intro_entry["end_sample"] - intro_entry["start_sample"]
    fade_in_len = intro_samples // 2
    if fade_in_len > 0:
        fade_in = np.linspace(0.0, 1.0, fade_in_len, dtype=np.float32)
        s = intro_entry["start_sample"]
        drum_audio[s:s + fade_in_len] *= fade_in

    # Outro: fade everything except bass over last 4 bars
    outro_entry = section_map["outro"]
    outro_samples = outro_entry["end_sample"] - outro_entry["start_sample"]
    fade_out_len = outro_samples
    if fade_out_len > 0:
        fade_out = np.linspace(1.0, 0.0, fade_out_len, dtype=np.float32)
        s = outro_entry["start_sample"]
        e = min(s + fade_out_len, total_samples)
        actual_len = e - s
        drum_audio[s:e] *= fade_out[:actual_len]
        pad_processed[s:e] *= fade_out[:actual_len]
        melody_pumped[s:e] *= fade_out[:actual_len]
        fx_audio[s:e] *= fade_out[:actual_len]
        # Bass fades more slowly -- it's the last thing you hear
        bass_fade = np.linspace(1.0, 0.3, actual_len, dtype=np.float32)
        bass_audio[s:e] *= bass_fade

    # -- Final mix levels --
    # Bass is king. Everything else serves the bass.
    mix_mono = (
        bass_audio * 0.95      # Ultra sub dominates
        + drum_audio * 0.65    # Drums behind bass
        + pad_processed * 0.25 # Pad is texture
        + melody_pumped * 0.15 # Melody barely there
        + fx_audio * 0.20     # Transitions
    )

    # Stereo field: bass stays mono, other elements get width
    stereo = np.zeros((2, total_samples), dtype=np.float32)

    # Bass and kick -- dead centre (mono)
    stereo[0] += bass_audio * 0.95 + drum_audio * 0.65
    stereo[1] += bass_audio * 0.95 + drum_audio * 0.65

    # Pad -- add chorus for width
    pad_chorus = Chorus(sample_rate, num_voices=3, rate_hz=0.3, depth_ms=3.0, mix=0.35)
    pad_stereo = pad_chorus.process(pad_processed)
    stereo[0] += pad_stereo[0] * 0.25
    stereo[1] += pad_stereo[1] * 0.25

    # Melody -- stereo delay for depth
    mel_delay = StereoDelay(sample_rate,
                            delay_l_ms=3 * beats_to_sec * 1000 / 4,
                            delay_r_ms=3 * beats_to_sec * 1000 / 2,
                            feedback=0.2, mix=0.3)
    mel_stereo = mel_delay.process(melody_pumped)
    stereo[0] += mel_stereo[0] * 0.15
    stereo[1] += mel_stereo[1] * 0.15

    # FX -- centre
    stereo[0] += fx_audio * 0.20
    stereo[1] += fx_audio * 0.20

    # Gentle stereo widening -- keep sub mono, widen mids
    widener = StereoWidener(sample_rate, width=1.2, haas_delay_ms=0.3)
    stereo = widener.process(stereo)

    stereo_buf = AudioBuffer(data=stereo, sample_rate=sample_rate)

    # ---- Master chain ----
    # Light compression -- let the sub breathe. Limiter at -0.5 dBFS.
    master = (
        EffectsChain(sample_rate)
        .add_highpass(cutoff_hz=22.0)           # Remove DC / ultra-sub rumble
        .add_compressor(threshold_db=-8.0, ratio=2.5, attack_ms=10.0, release_ms=150.0)
        .add_gain(gain_db=1.0)
        .add_limiter(threshold_db=-0.5, release_ms=150.0)
    )

    mastered = master.process(stereo_buf)
    mastered = normalize(mastered, target_db=-0.5)

    return mastered


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deadmau5-style progressive deep bass track (ultra sub)",
    )
    parser.add_argument("--bpm", type=float, default=125.0,
                        help="Tempo in BPM (default: 125)")
    parser.add_argument("--sr", type=int, default=44100,
                        help="Sample rate in Hz (default: 44100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for pattern variation")
    parser.add_argument("-o", "--output", default="output/demo_deepbass.wav",
                        help="Output file path")
    args = parser.parse_args()

    result = render_deepbass(bpm=args.bpm, sample_rate=args.sr, seed=args.seed)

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
