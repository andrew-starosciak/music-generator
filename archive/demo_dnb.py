"""Full-structure drum & bass demo — intro/build/drop/breakdown/drop/outro.

Uses the arrangement system, drum synthesis, filters, and bass patches
to render a complete 64-bar dubstep/DnB-hybrid track.

Usage::

    python demo_dnb.py                 # writes output/demo_dnb.wav
    python demo_dnb.py --bpm 150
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
    Arrangement,
    Section,
    SectionType,
    Transition,
    create_dubstep_arrangement,
    render_riser,
    render_impact,
    render_fill,
    render_reverse_crash,
)
from engine.composition.sequencer import (
    euclidean_rhythm,
    rhythm_to_pattern,
    repeat_pattern,
    transpose_pattern,
    velocity_curve,
)
from engine.synthesis.drums import DrumKit, create_heavy_kit
from engine.synthesis.oscillators import midi_to_hz, render_sine, render_lfo
from engine.synthesis.envelope import (
    ADSREnvelope, render_adsr, apply_envelope, SUB_BASS,
)
from engine.synthesis.patches import render_reese, render_growl, render_wobble
from engine.synthesis.filters import (
    MoogLadder, SVFilter, portamento, generate_sub_harmonic, UnisonEngine,
)
from engine.synthesis.waveshaping import (
    tube_saturation, multiband_distortion, soft_clip,
)
from engine.effects.chain import EffectsChain
from engine.mixing.mixer import Mixer, Track, normalize


# ---------------------------------------------------------------------------
# Drum patterns per section
# ---------------------------------------------------------------------------

def _intro_drums(bars: int, bpb: int = 4) -> list[Note]:
    """Sparse intro drums — just hats and light kick."""
    notes = []
    for bar in range(bars):
        off = bar * bpb
        # Closed hat on 8ths
        for i in range(8):
            vel = 90 if i % 2 == 0 else 60
            notes.append(Note(pitch=42, velocity=vel, start=off + i * 0.5, duration=0.1))
        # Kick on 1 only
        notes.append(Note(pitch=36, velocity=100, start=off, duration=0.5))
    return notes


def _build_drums(bars: int, bpb: int = 4) -> list[Note]:
    """Building drums — add snare, accelerating hats."""
    notes = []
    for bar in range(bars):
        off = bar * bpb
        # Kick on 1 and 3
        notes.append(Note(pitch=36, velocity=120, start=off, duration=0.5))
        notes.append(Note(pitch=36, velocity=110, start=off + 2, duration=0.5))
        # Snare on 2 and 4
        notes.append(Note(pitch=38, velocity=110, start=off + 1, duration=0.25))
        notes.append(Note(pitch=38, velocity=115, start=off + 3, duration=0.25))
        # Hats — get denser as build progresses
        density = 8 + (bar * 2)  # 8ths -> 16ths -> 32nds
        density = min(density, 16)
        step = bpb / density
        for i in range(density):
            vel = 80 + (bar * 3)  # louder over time
            vel = min(vel, 120)
            notes.append(Note(pitch=42, velocity=vel, start=off + i * step, duration=0.05))
    return notes


def _drop_drums(bars: int, bpb: int = 4) -> list[Note]:
    """Full drop drums — four-on-the-floor kick, snare 2&4, hats, clap layers."""
    notes = []
    for bar in range(bars):
        off = bar * bpb
        # Kick on every beat
        for beat in range(bpb):
            notes.append(Note(pitch=36, velocity=127, start=off + beat, duration=0.4))
        # Ghost kick
        notes.append(Note(pitch=36, velocity=80, start=off + 1.5, duration=0.2))
        notes.append(Note(pitch=36, velocity=80, start=off + 3.5, duration=0.2))
        # Snare on 2 and 4
        notes.append(Note(pitch=38, velocity=127, start=off + 1, duration=0.25))
        notes.append(Note(pitch=38, velocity=127, start=off + 3, duration=0.25))
        # Clap layered with snare
        notes.append(Note(pitch=39, velocity=100, start=off + 1, duration=0.15))
        notes.append(Note(pitch=39, velocity=100, start=off + 3, duration=0.15))
        # Closed hats on 16ths
        for i in range(16):
            vel = 100 if i % 4 == 0 else 70
            notes.append(Note(pitch=42, velocity=vel, start=off + i * 0.25, duration=0.05))
        # Open hat on the 'and' of 2 and 4
        notes.append(Note(pitch=46, velocity=95, start=off + 1.5, duration=0.15))
        notes.append(Note(pitch=46, velocity=95, start=off + 3.5, duration=0.15))
    return notes


def _breakdown_drums(bars: int, bpb: int = 4) -> list[Note]:
    """Stripped-back breakdown — kick and sparse hats."""
    notes = []
    for bar in range(bars):
        off = bar * bpb
        # Half-time kick
        notes.append(Note(pitch=36, velocity=110, start=off, duration=0.5))
        notes.append(Note(pitch=36, velocity=100, start=off + 2.5, duration=0.5))
        # Sparse hats
        for i in range(4):
            notes.append(Note(pitch=42, velocity=70, start=off + i, duration=0.1))
        # Rimshot on 3
        notes.append(Note(pitch=37, velocity=90, start=off + 2, duration=0.1))
    return notes


# ---------------------------------------------------------------------------
# Bass patterns per section
# ---------------------------------------------------------------------------

def _intro_bass() -> list[Note]:
    """Subtle intro bass — long held notes."""
    return [
        Note(pitch=28, velocity=80, start=0, duration=8.0),
        Note(pitch=28, velocity=85, start=8, duration=4.0),
        Note(pitch=31, velocity=80, start=12, duration=4.0),
        Note(pitch=28, velocity=85, start=16, duration=8.0),
        Note(pitch=33, velocity=80, start=24, duration=8.0),
    ]


def _build_bass() -> list[Note]:
    """Building bass — shorter notes, building energy."""
    notes = []
    # 8th note pulse on root
    for i in range(32):
        vel = 80 + i * 1  # crescendo
        vel = min(vel, 120)
        notes.append(Note(pitch=28, velocity=vel, start=i, duration=0.75))
    return notes


def _drop_bass_a() -> list[Note]:
    """Drop bass pattern A — aggressive syncopated riff."""
    phrase = [
        Note(pitch=28, velocity=127, start=0.0,  duration=0.75),
        Note(pitch=28, velocity=120, start=0.75, duration=0.5),
        Note(pitch=28, velocity=127, start=1.5,  duration=0.5),
        Note(pitch=31, velocity=115, start=2.25, duration=0.5),
        Note(pitch=28, velocity=127, start=3.0,  duration=0.5),
        Note(pitch=28, velocity=120, start=3.5,  duration=0.5),
        Note(pitch=28, velocity=127, start=4.0,  duration=0.75),
        Note(pitch=33, velocity=115, start=4.75, duration=0.5),
        Note(pitch=28, velocity=127, start=5.5,  duration=0.5),
        Note(pitch=35, velocity=120, start=6.0,  duration=0.75),
        Note(pitch=28, velocity=127, start=7.0,  duration=0.5),
        Note(pitch=26, velocity=120, start=7.5,  duration=0.5),
    ]
    return repeat_pattern(phrase, 8, offset_beats=8.0)


def _drop_bass_b() -> list[Note]:
    """Drop bass pattern B — machine-gun 8ths with pitch variation."""
    pitches = [28, 28, 31, 28, 33, 28, 35, 28] * 8
    notes = []
    for i, p in enumerate(pitches):
        vel = 120 + (7 if i % 4 == 0 else 0)
        notes.append(Note(pitch=p, velocity=min(vel, 127), start=i * 0.5, duration=0.4))
    return notes


def _breakdown_bass() -> list[Note]:
    """Breakdown bass — long atmospheric notes."""
    return [
        Note(pitch=28, velocity=90, start=0, duration=4.0),
        Note(pitch=31, velocity=85, start=4, duration=4.0),
        Note(pitch=33, velocity=90, start=8, duration=4.0),
        Note(pitch=28, velocity=95, start=12, duration=4.0),
        Note(pitch=28, velocity=85, start=16, duration=8.0),
        Note(pitch=35, velocity=90, start=24, duration=8.0),
    ]


# ---------------------------------------------------------------------------
# Per-section bass rendering
# ---------------------------------------------------------------------------

def _render_bass_section(
    notes: list[Note],
    patch_type: str,
    num_samples: int,
    sample_rate: int,
    bpm: float,
    config: EngineConfig,
    intensity: float = 0.5,
) -> np.ndarray:
    """Render bass notes through a patch, filter, and distortion chain."""
    out = np.zeros(num_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    # Use portamento for glide on the bass
    freq_array = portamento(
        notes, glide_time=0.04, total_samples=num_samples,
        sample_rate=sample_rate, bpm=bpm, curve="exponential",
    )

    # Choose rendering approach based on patch type
    if patch_type == "reese":
        # Render note-by-note for reese (needs per-note freq)
        for note in notes:
            start = int(note.start * beats_to_sec * sample_rate)
            dur = int(note.duration * beats_to_sec * sample_rate)
            if start >= num_samples or dur <= 0:
                continue
            freq = midi_to_hz(note.pitch)
            audio = render_reese(freq, dur, sample_rate, detune_cents=20.0, lfo_rate=0.2)
            env = render_adsr(
                ADSREnvelope(attack=0.01, decay=0.08, sustain=0.85, release=0.12),
                note.duration * beats_to_sec, sample_rate,
            )
            audio = apply_envelope(audio, env) * (note.velocity / 127.0)
            end = min(start + len(audio), num_samples)
            out[start:end] += audio[:end - start].astype(np.float64)

    elif patch_type == "growl":
        for note in notes:
            start = int(note.start * beats_to_sec * sample_rate)
            dur = int(note.duration * beats_to_sec * sample_rate)
            if start >= num_samples or dur <= 0:
                continue
            freq = midi_to_hz(note.pitch)
            lfo_rate = 3.0 + intensity * 4.0  # faster growl at high intensity
            audio = render_growl(freq, dur, sample_rate, vowel="a",
                                 lfo_rate=lfo_rate, lfo_depth=0.7 + intensity * 0.3)
            env = render_adsr(
                ADSREnvelope(attack=0.003, decay=0.06, sustain=0.75, release=0.08),
                note.duration * beats_to_sec, sample_rate,
            )
            audio = apply_envelope(audio, env) * (note.velocity / 127.0)
            end = min(start + len(audio), num_samples)
            out[start:end] += audio[:end - start].astype(np.float64)

    elif patch_type == "wobble":
        for note in notes:
            start = int(note.start * beats_to_sec * sample_rate)
            dur = int(note.duration * beats_to_sec * sample_rate)
            if start >= num_samples or dur <= 0:
                continue
            freq = midi_to_hz(note.pitch)
            audio = render_wobble(freq, dur, sample_rate,
                                  wobble_rate=2.0 + intensity * 2.0,
                                  resonance=0.6 + intensity * 0.25)
            env = render_adsr(
                ADSREnvelope(attack=0.005, decay=0.05, sustain=0.8, release=0.1),
                note.duration * beats_to_sec, sample_rate,
            )
            audio = apply_envelope(audio, env) * (note.velocity / 127.0)
            end = min(start + len(audio), num_samples)
            out[start:end] += audio[:end - start].astype(np.float64)

    result = out.astype(np.float32)

    # Intensity-driven distortion
    if intensity > 0.5:
        drive = 4.0 + (intensity - 0.5) * 16.0  # 4-12 drive
        result = multiband_distortion(
            result, sample_rate,
            sub_drive=1.5, mid_drive=drive, top_drive=drive * 0.6,
        )

    # Moog filter sweep driven by intensity
    ladder = MoogLadder(sample_rate)
    cutoff = 400.0 + intensity * 4000.0  # 400-4400 Hz
    result = ladder.process(result, cutoff_hz=cutoff, resonance=0.3 + intensity * 0.3)

    return result


# ---------------------------------------------------------------------------
# Sub bass layer
# ---------------------------------------------------------------------------

def _render_sub(
    notes: list[Note],
    num_samples: int,
    sample_rate: int,
    bpm: float,
) -> np.ndarray:
    """Clean sine sub with portamento glide."""
    freq_arr = portamento(
        notes, glide_time=0.05, total_samples=num_samples,
        sample_rate=sample_rate, bpm=bpm, curve="exponential",
    )

    out = np.zeros(num_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sample_rate)
        dur = int(note.duration * beats_to_sec * sample_rate)
        if start >= num_samples or dur <= 0:
            continue
        freq = midi_to_hz(note.pitch)
        sine, _ = render_sine(freq, dur, sample_rate)
        # Add subtle 2nd harmonic
        sine2, _ = render_sine(freq * 2, dur, sample_rate)
        sub = sine * 0.85 + sine2 * 0.15
        env = render_adsr(SUB_BASS, note.duration * beats_to_sec, sample_rate)
        sub = apply_envelope(sub.astype(np.float32), env) * (note.velocity / 127.0)
        end = min(start + len(sub), num_samples)
        out[start:end] += sub[:end - start].astype(np.float64)

    result = out.astype(np.float32)
    return tube_saturation(result, drive=1.5)


# ---------------------------------------------------------------------------
# Sidechain
# ---------------------------------------------------------------------------

def _sidechain(target: np.ndarray, kick: np.ndarray, sr: int) -> np.ndarray:
    """Apply sidechain compression."""
    length = min(len(target), len(kick))
    att = math.exp(-1.0 / (0.0005 * sr))
    rel = math.exp(-1.0 / (0.070 * sr))

    abs_k = np.abs(kick[:length].astype(np.float64))
    env = np.zeros(length, dtype=np.float64)
    e = 0.0
    for i in range(length):
        s = abs_k[i]
        if s > e:
            e = att * e + (1.0 - att) * s
        else:
            e = rel * e + (1.0 - rel) * s
        env[i] = e

    thr_db, ratio = -15.0, 8.0
    env_db = np.where(env > 0, 20.0 * np.log10(np.maximum(env, 1e-10)), -200.0)
    over = env_db - thr_db
    red = np.where(over > 0, over * (1.0 - 1.0 / ratio), 0.0)
    gain = np.power(10.0, -red / 20.0)

    return (target[:length].astype(np.float64) * gain).astype(np.float32)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render_full_track(
    bpm: float = 140.0,
    sample_rate: int = 44100,
) -> AudioBuffer:
    """Render a complete 64-bar track using the arrangement system."""

    config = EngineConfig(sample_rate=sample_rate, bpm=bpm)
    bpb = config.time_signature[0]
    beats_to_sec = 60.0 / bpm

    # ---- Build arrangement ----
    arr = create_dubstep_arrangement(config)

    # Populate patterns
    sections = arr.sections
    section_map = {s.name: s for s in sections}

    section_map["intro"].patterns["drums"] = _intro_drums(8, bpb)
    section_map["intro"].patterns["bass"] = _intro_bass()

    section_map["build"].patterns["drums"] = _build_drums(8, bpb)
    section_map["build"].patterns["bass"] = _build_bass()

    section_map["drop"].patterns["drums"] = _drop_drums(16, bpb)
    section_map["drop"].patterns["bass"] = _drop_bass_a()

    section_map["breakdown"].patterns["drums"] = _breakdown_drums(8, bpb)
    section_map["breakdown"].patterns["bass"] = _breakdown_bass()

    section_map["drop_2"].patterns["drums"] = _drop_drums(16, bpb)
    section_map["drop_2"].patterns["bass"] = _drop_bass_b()

    section_map["outro"].patterns["drums"] = _intro_drums(8, bpb)
    section_map["outro"].patterns["bass"] = _intro_bass()

    timeline = arr.get_timeline()
    total_samples = arr.total_samples

    print(f"Rendering full track: {arr.total_bars} bars at {bpm} BPM ({total_samples / sample_rate:.1f}s)")
    for entry in timeline:
        print(f"  {entry['name']:15s} {entry['section_type']:12s} "
              f"bars={entry['bars']:2d}  intensity={entry['intensity']:.1f}")

    # ---- Drum kit ----
    print("\n  [1/6] Rendering drums...")
    kit = create_heavy_kit(sample_rate)

    drum_audio = np.zeros(total_samples, dtype=np.float32)
    for entry in timeline:
        section = section_map[entry["name"]]
        drum_notes = section.patterns.get("drums", [])
        if not drum_notes:
            continue
        section_samples = entry["end_sample"] - entry["start_sample"]
        section_audio = kit.render_pattern(drum_notes, section_samples, bpm)
        s = entry["start_sample"]
        e = min(s + len(section_audio), total_samples)
        drum_audio[s:e] += section_audio[:e - s]

    # Extract kick for sidechain
    kick_solo = np.zeros(total_samples, dtype=np.float32)
    for entry in timeline:
        section = section_map[entry["name"]]
        kick_notes = [n for n in section.patterns.get("drums", []) if n.pitch in (35, 36)]
        if not kick_notes:
            continue
        section_samples = entry["end_sample"] - entry["start_sample"]
        kick_audio = kit.render_pattern(kick_notes, section_samples, bpm)
        s = entry["start_sample"]
        e = min(s + len(kick_audio), total_samples)
        kick_solo[s:e] += kick_audio[:e - s]

    # ---- Bass per section ----
    print("  [2/6] Rendering bass sections...")
    bass_audio = np.zeros(total_samples, dtype=np.float32)

    # Section -> patch type mapping
    patch_map = {
        "intro": "reese",
        "build": "wobble",
        "drop": "growl",
        "breakdown": "reese",
        "drop_2": "wobble",
        "outro": "reese",
    }

    for entry in timeline:
        section = section_map[entry["name"]]
        bass_notes = section.patterns.get("bass", [])
        if not bass_notes:
            continue
        section_samples = entry["end_sample"] - entry["start_sample"]
        patch = patch_map.get(entry["name"], "reese")
        print(f"    {entry['name']:15s} -> {patch} (intensity={section.intensity:.1f})")

        section_bass = _render_bass_section(
            bass_notes, patch, section_samples, sample_rate, bpm, config,
            intensity=section.intensity,
        )
        s = entry["start_sample"]
        e = min(s + len(section_bass), total_samples)
        bass_audio[s:e] += section_bass[:e - s]

    # ---- Sub bass ----
    print("  [3/6] Rendering sub bass...")
    all_bass_notes = arr.flatten_patterns("bass")
    sub_audio = _render_sub(all_bass_notes, total_samples, sample_rate, bpm)

    # ---- Transitions ----
    print("  [4/6] Rendering transitions...")
    transition_audio = np.zeros(total_samples, dtype=np.float32)

    for i, entry in enumerate(timeline):
        section = section_map[entry["name"]]
        # Find the transition for this section
        for sec, trans in arr._sections:
            if sec.name == entry["name"] and trans is not None:
                start_sample = entry["start_sample"]

                if trans.transition_type == "riser":
                    riser = render_riser(trans.duration_beats, config)
                    # Place riser ending at the section start
                    riser_start = start_sample - len(riser)
                    if riser_start >= 0:
                        end = min(riser_start + len(riser), total_samples)
                        cl = end - riser_start
                        transition_audio[riser_start:end] += riser[:cl]

                elif trans.transition_type == "impact":
                    impact = render_impact(config)
                    end = min(start_sample + len(impact), total_samples)
                    cl = end - start_sample
                    if cl > 0:
                        transition_audio[start_sample:end] += impact[:cl]

                elif trans.transition_type == "fill":
                    fill = render_fill(trans.duration_beats, config, density="heavy")
                    fill_start = start_sample - len(fill)
                    if fill_start >= 0:
                        end = min(fill_start + len(fill), total_samples)
                        cl = end - fill_start
                        transition_audio[fill_start:end] += fill[:cl]

    # Add reverse crash before drops
    for entry in timeline:
        if entry["section_type"] == "drop":
            crash = render_reverse_crash(4.0, config)
            crash_start = entry["start_sample"] - len(crash)
            if crash_start >= 0:
                end = min(crash_start + len(crash), total_samples)
                cl = end - crash_start
                transition_audio[crash_start:end] += crash[:cl] * 0.5

    # ---- Sidechain + mix ----
    print("  [5/6] Mixing with sidechain...")
    bass_sc = _sidechain(bass_audio, kick_solo, sample_rate)
    sub_sc = _sidechain(sub_audio, kick_solo, sample_rate)

    # Intensity curve for dynamic mixing
    intensity_curve = arr.get_intensity_curve(total_samples)

    # Dynamic gains based on intensity
    drum_gain = 0.85
    bass_gain = 0.4 + intensity_curve * 0.35  # 0.4-0.75
    sub_gain = 0.35
    fx_gain = 0.3 + intensity_curve * 0.2

    mix = (
        drum_audio * drum_gain
        + bass_sc * bass_gain
        + sub_sc * sub_gain
        + transition_audio * fx_gain
    )

    # ---- Master ----
    print("  [6/6] Mastering...")

    # Stereo widening
    delay = int(0.0003 * sample_rate)
    stereo = np.zeros((2, total_samples), dtype=np.float32)
    stereo[0] = mix
    stereo[1, delay:] = mix[:-delay]

    stereo_buf = AudioBuffer(data=stereo, sample_rate=sample_rate)

    master = (
        EffectsChain(sample_rate)
        .add_highpass(cutoff_hz=28.0)
        .add_compressor(threshold_db=-12.0, ratio=4.0, attack_ms=3.0, release_ms=80.0)
        .add_gain(gain_db=2.0)
        .add_limiter(threshold_db=-0.5, release_ms=80.0)
    )

    mastered = master.process(stereo_buf)
    mastered = normalize(mastered, target_db=-0.5)

    return mastered


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Full-structure drum & bass demo")
    parser.add_argument("--bpm", type=float, default=140.0)
    parser.add_argument("--sr", type=int, default=44100)
    parser.add_argument("-o", "--output", default="output/demo_dnb.wav")
    args = parser.parse_args()

    result = render_full_track(bpm=args.bpm, sample_rate=args.sr)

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
