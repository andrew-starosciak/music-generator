#!/usr/bin/env python3
"""Rapid sound design iteration tool for the music engine.

Renders individual sounds, short loops, stems, and quick mixes to
output/preview/ for fast auditioning without full 4-minute renders.

Usage examples::

    python preview.py kick                        # render a kick hit
    python preview.py snare --decay 0.3           # snare with custom decay
    python preview.py 808 --note E1 --decay 1.2   # 808 bass note
    python preview.py hat --style dark_trap        # hi-hat pattern
    python preview.py melody --scale "C minor" --bars 4
    python preview.py pad --note C3 --duration 3.0
    python preview.py lead --note A3
    python preview.py drums --style trap --bars 4
    python preview.py bass --style 808 --bars 4
    python preview.py section --demo trap --section hook --bars 4
    python preview.py stems --demo trap --bars 4
    python preview.py mix --demo trap --bars 8
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SR = 44100
BPM = 70.0
BPB = 4  # beats per bar
OUTPUT_DIR = Path("output/preview")

# Note name -> MIDI lookup
_NOTE_NAMES = {
    "C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11,
}


def _note_name_to_midi(name: str) -> int:
    """Parse a note name like 'C3', 'E1', 'F#4', 'Bb2' to a MIDI number.

    Convention: C4 = 60 (middle C).
    """
    name = name.strip()
    match = re.match(r"^([A-Ga-g])([#b]?)(-?\d+)$", name)
    if not match:
        raise ValueError(f"Cannot parse note name: {name!r}")
    letter = match.group(1).upper()
    accidental = match.group(2)
    octave = int(match.group(3))
    midi = _NOTE_NAMES[letter] + (octave + 1) * 12
    if accidental == "#":
        midi += 1
    elif accidental == "b":
        midi -= 1
    return max(0, min(127, midi))


def _parse_scale(scale_str: str) -> tuple[int, str]:
    """Parse a scale string like 'C minor', 'E phrygian', 'F# harmonic_minor'.

    Returns (root_midi, scale_type).
    """
    parts = scale_str.strip().split()
    if len(parts) < 2:
        raise ValueError(
            f"Scale must be 'NOTE SCALE_TYPE', e.g. 'C minor'. Got: {scale_str!r}"
        )
    note_str = parts[0]
    # Default octave 3 if none given
    if not re.search(r"-?\d", note_str):
        note_str += "3"
    root = _note_name_to_midi(note_str)
    scale_type = "_".join(parts[1:])  # e.g. "natural_minor" or "harmonic_minor"
    return root, scale_type


# ---------------------------------------------------------------------------
# Audio I/O helpers
# ---------------------------------------------------------------------------

def _save_wav(audio: np.ndarray, path: Path, sample_rate: int = SR) -> None:
    """Write a mono or stereo float32 array to a 16-bit WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Clip to prevent distortion
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
    # soundfile expects (N,) for mono or (N, channels) for stereo
    if audio.ndim == 2 and audio.shape[0] in (1, 2):
        audio = audio.T
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")


def _print_stats(audio: np.ndarray, path: Path, sample_rate: int = SR,
                 elapsed: float | None = None) -> None:
    """Print useful stats about a rendered audio buffer."""
    duration = len(audio) / sample_rate
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    peak_db = 20 * np.log10(peak + 1e-10)
    rms_db = 20 * np.log10(rms + 1e-10)
    size_kb = path.stat().st_size / 1024

    print(f"  Saved: {path}")
    print(f"  Duration: {duration:.3f}s  |  Samples: {len(audio)}")
    print(f"  Peak: {peak_db:.1f} dBFS ({peak:.4f})")
    print(f"  RMS:  {rms_db:.1f} dBFS ({rms:.4f})")
    print(f"  Size: {size_kb:.1f} KB")
    if elapsed is not None:
        print(f"  Render time: {elapsed:.3f}s")


def _normalize_peak(audio: np.ndarray, target: float = 0.9) -> np.ndarray:
    """Peak-normalize audio to a target amplitude."""
    peak = float(np.max(np.abs(audio)))
    if peak > 0.0:
        audio = audio * (target / peak)
    return audio.astype(np.float32)


def _beats_to_samples(beats: float, bpm: float = BPM, sr: int = SR) -> int:
    """Convert a beat duration to sample count."""
    return int(beats * 60.0 / bpm * sr)


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------

def cmd_kick(args: argparse.Namespace) -> None:
    """Render a single kick drum hit."""
    from engine.synthesis.drums import render_kick_808

    t0 = time.monotonic()
    duration_samples = int(args.duration * SR)
    audio = render_kick_808(
        num_samples=duration_samples,
        sample_rate=SR,
        pitch=args.pitch,
        decay=args.decay,
        drive=args.drive,
        click=args.click,
    )
    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / "kick.wav"
    _save_wav(audio, path)
    print("Kick (808):")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_snare(args: argparse.Namespace) -> None:
    """Render a single snare hit."""
    from engine.synthesis.drums import render_snare

    t0 = time.monotonic()
    duration_samples = int(args.duration * SR)
    audio = render_snare(
        num_samples=duration_samples,
        sample_rate=SR,
        tone_freq=args.tone_freq,
        tone_decay=args.tone_decay,
        noise_decay=args.decay,
        noise_color=args.noise_color,
        drive=args.drive,
    )
    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / "snare.wav"
    _save_wav(audio, path)
    print("Snare:")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_808(args: argparse.Namespace) -> None:
    """Render a single 808 bass note."""
    from engine.synthesis.trap808 import Bass808, preset_dark_trap
    from engine.synthesis.oscillators import midi_to_hz

    t0 = time.monotonic()
    midi = _note_name_to_midi(args.note)
    freq = midi_to_hz(midi)

    bass = preset_dark_trap(SR)
    if args.decay is not None:
        bass.amp_decay_ms = args.decay * 1000.0
    if args.drive is not None:
        bass.saturation_drive = args.drive

    audio = bass.render_note(freq_hz=freq, duration_sec=args.duration)
    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / "808.wav"
    _save_wav(audio, path)
    print(f"808 Bass ({args.note}, {freq:.1f} Hz, MIDI {midi}):")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_hat(args: argparse.Namespace) -> None:
    """Render a hi-hat pattern."""
    from engine.synthesis.drums import DrumKit
    from engine.composition.hihat_engine import HiHatEngine

    t0 = time.monotonic()
    bars = args.bars
    total_beats = bars * BPB
    total_samples = _beats_to_samples(total_beats)

    engine = HiHatEngine(
        bars=bars,
        bpm=BPM,
        base_division="16th",
        swing=0.15,
        humanize_timing_ms=5.0,
        humanize_velocity=10,
    )

    if args.style == "dark_trap":
        pattern = engine.generate_dark_trap_pattern()
    elif args.style == "trap":
        pattern = engine.generate_trap_pattern()
    else:
        pattern = engine.generate_base(velocity_base=90)

    kit = DrumKit(sample_rate=SR)
    audio = kit.render_pattern(pattern.all_notes, total_samples, BPM)
    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / "hat.wav"
    _save_wav(audio, path)
    print(f"Hi-hat ({args.style}, {bars} bars):")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_melody(args: argparse.Namespace) -> None:
    """Render a melody preview."""
    from engine.composition.melody_gen import (
        DarkMelodyGenerator, MelodyConfig, dark_trap_melody,
    )
    from engine.synthesis.oscillators import midi_to_hz, render_sine
    from engine.synthesis.envelope import ADSREnvelope, render_adsr

    t0 = time.monotonic()
    root, scale_type = _parse_scale(args.scale)
    bars = args.bars
    total_beats = bars * BPB
    total_samples = _beats_to_samples(total_beats)

    # Generate melody notes
    config = MelodyConfig(
        root=root,
        scale_type=scale_type,
        octave_range=(root, root + 24),
        bars=bars,
        bpm=BPM,
        note_density=args.density,
        darkness=args.darkness,
        seed=args.seed,
    )
    gen = DarkMelodyGenerator(config)
    notes = gen.generate(num_phrases=1)

    # Render with bell-like timbre (reusing demo_trap approach inline)
    audio = _render_melody_notes(notes, total_samples, BPM)
    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / "melody.wav"
    _save_wav(audio, path)
    print(f"Melody ({args.scale}, {bars} bars, {len(notes)} notes):")
    _print_stats(audio, path, elapsed=elapsed)


def _render_melody_notes(notes, total_samples: int, bpm: float) -> np.ndarray:
    """Render a list of Note objects to audio with bell-like timbre."""
    from engine.synthesis.oscillators import midi_to_hz
    from engine.synthesis.envelope import ADSREnvelope, render_adsr

    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * SR)
        dur_sec = note.duration * beats_to_sec
        dur_samp = int(dur_sec * SR)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        t = np.arange(dur_samp, dtype=np.float64) / SR
        tone = (
            np.sin(2 * np.pi * freq * t) * 1.0
            + np.sin(2 * np.pi * freq * 2.76 * t) * 0.4
            + np.sin(2 * np.pi * freq * 4.07 * t) * 0.2
            + np.sin(2 * np.pi * freq * 5.58 * t) * 0.1
        )

        env = render_adsr(
            ADSREnvelope(attack=0.002, decay=0.3, sustain=0.15, release=0.4),
            dur_sec, SR,
        )
        if len(env) < dur_samp:
            env = np.pad(env, (0, dur_samp - len(env)))
        tone = tone * env[:dur_samp] * (note.velocity / 127.0)

        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    return out.astype(np.float32)


def _render_pad_notes(notes, total_samples: int, bpm: float) -> np.ndarray:
    """Render a list of Note objects to audio with warm pad timbre."""
    from engine.synthesis.oscillators import midi_to_hz
    from engine.synthesis.envelope import ADSREnvelope, render_adsr
    from engine.synthesis.filters import SVFilter

    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * SR)
        dur_sec = note.duration * beats_to_sec
        dur_samp = int(dur_sec * SR)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        t = np.arange(dur_samp, dtype=np.float64) / SR
        tone = (
            np.sin(2 * np.pi * freq * t) * 0.5
            + np.sin(2 * np.pi * freq * 1.003 * t) * 0.3
            + np.sin(2 * np.pi * freq * 2.0 * t) * 0.15
            + np.sin(2 * np.pi * freq * 0.998 * t) * 0.05
        )

        env = render_adsr(
            ADSREnvelope(attack=0.3, decay=0.5, sustain=0.7, release=1.0),
            dur_sec, SR,
        )
        if len(env) < dur_samp:
            env = np.pad(env, (0, dur_samp - len(env)))
        tone = tone * env[:dur_samp] * (note.velocity / 127.0)

        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    svf = SVFilter(SR)
    result = svf.process(out.astype(np.float32), cutoff_hz=3000.0,
                         resonance=0.1, mode="lowpass")
    return result


def cmd_pad(args: argparse.Namespace) -> None:
    """Render a pad sound."""
    from engine.synthesis.oscillators import midi_to_hz
    from engine.synthesis.envelope import ADSREnvelope, render_adsr
    from engine.synthesis.filters import SVFilter
    from engine.core.types import Note

    t0 = time.monotonic()
    midi = _note_name_to_midi(args.note)
    freq = midi_to_hz(midi)
    dur = args.duration
    dur_samp = int(dur * SR)

    # Warm detuned pad timbre
    t = np.arange(dur_samp, dtype=np.float64) / SR
    tone = (
        np.sin(2 * np.pi * freq * t) * 0.5
        + np.sin(2 * np.pi * freq * 1.003 * t) * 0.3
        + np.sin(2 * np.pi * freq * 2.0 * t) * 0.15
        + np.sin(2 * np.pi * freq * 0.998 * t) * 0.05
    )

    env = render_adsr(
        ADSREnvelope(
            attack=args.attack,
            decay=args.decay_env,
            sustain=args.sustain,
            release=args.release,
        ),
        dur, SR,
    )
    if len(env) < dur_samp:
        env = np.pad(env, (0, dur_samp - len(env)))
    audio = (tone * env[:dur_samp]).astype(np.float32)

    # Gentle lowpass
    cutoff = args.cutoff
    if cutoff > 0:
        svf = SVFilter(SR)
        audio = svf.process(audio, cutoff_hz=cutoff, resonance=args.resonance,
                            mode="lowpass")

    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / "pad.wav"
    _save_wav(audio, path)
    print(f"Pad ({args.note}, {freq:.1f} Hz, {dur:.1f}s):")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_lead(args: argparse.Namespace) -> None:
    """Render a lead synth note."""
    from engine.synthesis.oscillators import midi_to_hz, render_saw, render_supersaw
    from engine.synthesis.envelope import ADSREnvelope, render_adsr, apply_envelope
    from engine.synthesis.filters import MoogLadder

    t0 = time.monotonic()
    midi = _note_name_to_midi(args.note)
    freq = midi_to_hz(midi)
    dur = args.duration
    dur_samp = int(dur * SR)

    # Supersaw source
    audio, _ = render_supersaw(
        freq, dur_samp, SR,
        num_voices=args.voices,
        detune_amount=args.detune,
    )

    # ADSR envelope
    env = render_adsr(
        ADSREnvelope(attack=0.005, decay=0.2, sustain=0.6, release=0.3),
        dur, SR,
    )
    audio = apply_envelope(audio, env)

    # Moog ladder filter
    cutoff = args.cutoff
    if cutoff > 0:
        filt = MoogLadder(SR)
        audio = filt.process(audio, cutoff_hz=cutoff, resonance=args.resonance)

    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / "lead.wav"
    _save_wav(audio, path)
    print(f"Lead ({args.note}, {freq:.1f} Hz, supersaw x{args.voices}):")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_drums(args: argparse.Namespace) -> None:
    """Render a full drum loop."""
    from engine.synthesis.drums import DrumKit, create_heavy_kit
    from engine.composition.trap_patterns import full_trap_beat, half_time_beat

    t0 = time.monotonic()
    bars = args.bars
    total_beats = bars * BPB
    total_samples = _beats_to_samples(total_beats)

    if args.style == "trap":
        beat = full_trap_beat(bars=bars, bpb=BPB, style="dark")
    elif args.style == "bounce":
        beat = full_trap_beat(bars=bars, bpb=BPB, style="bounce")
    elif args.style == "minimal":
        beat = full_trap_beat(bars=bars, bpb=BPB, style="minimal")
    elif args.style == "halftime":
        beat = half_time_beat(bars=bars, bpb=BPB)
    else:
        beat = full_trap_beat(bars=bars, bpb=BPB, style="dark")

    kit = create_heavy_kit(SR)

    # Merge all drum notes (not 808)
    all_notes = []
    for track_name, notes in beat.items():
        if track_name != "808":
            all_notes.extend(notes)

    audio = kit.render_pattern(all_notes, total_samples, BPM)
    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / "drums.wav"
    _save_wav(audio, path)
    note_counts = {k: len(v) for k, v in beat.items() if k != "808"}
    print(f"Drums ({args.style}, {bars} bars, {sum(note_counts.values())} hits):")
    for k, v in note_counts.items():
        print(f"  {k}: {v} hits")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_bass(args: argparse.Namespace) -> None:
    """Render a bass loop."""
    from engine.synthesis.trap808 import Bass808, preset_dark_trap, preset_bouncy
    from engine.composition.trap_patterns import trap_808_pattern

    t0 = time.monotonic()
    bars = args.bars
    total_beats = bars * BPB
    total_samples = _beats_to_samples(total_beats)

    root_midi = _note_name_to_midi(args.root)

    if args.style == "808":
        bass = preset_dark_trap(SR)
        pattern_style = "sustained"
    elif args.style == "808_melodic":
        bass = preset_dark_trap(SR)
        pattern_style = "melodic"
    elif args.style == "808_bouncy":
        bass = preset_bouncy(SR)
        pattern_style = "staccato"
    else:
        bass = preset_dark_trap(SR)
        pattern_style = "sustained"

    if args.decay is not None:
        bass.amp_decay_ms = args.decay * 1000.0
    if args.drive is not None:
        bass.saturation_drive = args.drive

    notes = trap_808_pattern(
        bars=bars, bpb=BPB, root=root_midi, style=pattern_style,
    )

    audio = bass.render_pattern(notes, total_samples, BPM)
    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / "bass.wav"
    _save_wav(audio, path)
    print(f"Bass ({args.style}, {bars} bars, {len(notes)} notes, root={args.root}):")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_section(args: argparse.Namespace) -> None:
    """Render a specific section from a demo arrangement."""
    t0 = time.monotonic()
    bars = args.bars
    section_name = args.section
    total_beats = bars * BPB
    total_samples = _beats_to_samples(total_beats)

    if args.demo != "trap":
        print(f"Unknown demo: {args.demo!r}. Available: trap")
        sys.exit(1)

    # Build the elements for this section
    from engine.synthesis.drums import create_heavy_kit
    from engine.synthesis.trap808 import preset_dark_trap
    from engine.composition.trap_patterns import (
        full_trap_beat, half_time_beat, trap_808_pattern,
    )
    from engine.composition.melody_gen import saint_jhn_melody, dark_chords
    from engine.synthesis.oscillators import midi_to_hz

    root = 48  # C3
    seed = 42

    # Drums
    if section_name in ("hook", "verse", "final_drop"):
        beat = full_trap_beat(bars=bars, bpb=BPB, style="dark")
    elif section_name == "breakdown":
        beat = half_time_beat(bars=bars, bpb=BPB)
    else:
        beat = full_trap_beat(bars=bars, bpb=BPB, style="dark")

    kit = create_heavy_kit(SR)
    drum_notes = []
    for track_name, notes in beat.items():
        if track_name != "808":
            drum_notes.extend(notes)
    drum_audio = kit.render_pattern(drum_notes, total_samples, BPM)

    # 808
    bass808 = preset_dark_trap(SR)
    if section_name in ("hook", "final_drop"):
        e808_notes = trap_808_pattern(bars, BPB, root=36, style="melodic")
    else:
        e808_notes = trap_808_pattern(bars, BPB, root=36, style="sustained")
    e808_audio = bass808.render_pattern(e808_notes, total_samples, BPM)

    # Melody
    melody_notes = saint_jhn_melody(root=root, bars=min(bars, 8), bpm=BPM, seed=seed)
    melody_audio = _render_melody_notes(melody_notes, total_samples, BPM)

    # Pad
    pad_notes = dark_chords(root=root, bars=min(bars, 8), bpm=BPM)
    pad_audio = _render_pad_notes(pad_notes, total_samples, BPM)

    # Quick mix (no master processing for speed)
    mix = (
        drum_audio * 0.80
        + e808_audio * 0.90
        + melody_audio * 0.40
        + pad_audio * 0.20
    ).astype(np.float32)
    mix = _normalize_peak(mix)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / f"section_{section_name}.wav"
    _save_wav(mix, path)
    print(f"Section '{section_name}' ({args.demo} demo, {bars} bars):")
    _print_stats(mix, path, elapsed=elapsed)


def cmd_stems(args: argparse.Namespace) -> None:
    """Render all stems separately for a given section."""
    t0 = time.monotonic()
    bars = args.bars
    total_beats = bars * BPB
    total_samples = _beats_to_samples(total_beats)

    if args.demo != "trap":
        print(f"Unknown demo: {args.demo!r}. Available: trap")
        sys.exit(1)

    from engine.synthesis.drums import create_heavy_kit, DrumKit
    from engine.synthesis.trap808 import preset_dark_trap
    from engine.composition.trap_patterns import (
        full_trap_beat, trap_808_pattern, trap_kick, trap_snare,
    )
    from engine.composition.hihat_engine import HiHatEngine
    from engine.composition.melody_gen import saint_jhn_melody, dark_chords

    root = 48
    seed = 42

    beat = full_trap_beat(bars=bars, bpb=BPB, style="dark")
    kit = create_heavy_kit(SR)

    stems_dir = OUTPUT_DIR / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)

    stem_count = 0

    # Kick stem
    kick_notes = beat.get("kick", [])
    if kick_notes:
        audio = kit.render_pattern(kick_notes, total_samples, BPM)
        audio = _normalize_peak(audio)
        _save_wav(audio, stems_dir / "kick.wav")
        stem_count += 1
        print(f"  kick: {len(kick_notes)} hits")

    # Snare stem
    snare_notes = beat.get("snare", [])
    if snare_notes:
        audio = kit.render_pattern(snare_notes, total_samples, BPM)
        audio = _normalize_peak(audio)
        _save_wav(audio, stems_dir / "snare.wav")
        stem_count += 1
        print(f"  snare: {len(snare_notes)} hits")

    # Hihat stem
    hihat_notes = beat.get("hihat", [])
    if hihat_notes:
        audio = kit.render_pattern(hihat_notes, total_samples, BPM)
        audio = _normalize_peak(audio)
        _save_wav(audio, stems_dir / "hihat.wav")
        stem_count += 1
        print(f"  hihat: {len(hihat_notes)} hits")

    # Perc stem
    perc_notes = beat.get("perc", [])
    if perc_notes:
        audio = kit.render_pattern(perc_notes, total_samples, BPM)
        audio = _normalize_peak(audio)
        _save_wav(audio, stems_dir / "perc.wav")
        stem_count += 1
        print(f"  perc: {len(perc_notes)} hits")

    # 808 stem
    bass808 = preset_dark_trap(SR)
    e808_notes = trap_808_pattern(bars, BPB, root=36, style="sustained")
    audio = bass808.render_pattern(e808_notes, total_samples, BPM)
    audio = _normalize_peak(audio)
    _save_wav(audio, stems_dir / "808.wav")
    stem_count += 1
    print(f"  808: {len(e808_notes)} notes")

    # Melody stem
    melody_notes = saint_jhn_melody(root=root, bars=min(bars, 8), bpm=BPM, seed=seed)
    audio = _render_melody_notes(melody_notes, total_samples, BPM)
    audio = _normalize_peak(audio)
    _save_wav(audio, stems_dir / "melody.wav")
    stem_count += 1
    print(f"  melody: {len(melody_notes)} notes")

    # Pad stem
    pad_notes = dark_chords(root=root, bars=min(bars, 8), bpm=BPM)
    audio = _render_pad_notes(pad_notes, total_samples, BPM)
    audio = _normalize_peak(audio)
    _save_wav(audio, stems_dir / "pad.wav")
    stem_count += 1
    print(f"  pad: {len(pad_notes)} notes")

    elapsed = time.monotonic() - t0
    print(f"\nStems ({args.demo} demo, {bars} bars):")
    print(f"  {stem_count} stems exported to {stems_dir}/")
    print(f"  Render time: {elapsed:.3f}s")


def cmd_mix(args: argparse.Namespace) -> None:
    """Render a quick mix of the first N bars."""
    t0 = time.monotonic()
    bars = args.bars
    total_beats = bars * BPB
    total_samples = _beats_to_samples(total_beats)

    if args.demo != "trap":
        print(f"Unknown demo: {args.demo!r}. Available: trap")
        sys.exit(1)

    from engine.synthesis.drums import create_heavy_kit
    from engine.synthesis.trap808 import preset_dark_trap
    from engine.composition.trap_patterns import full_trap_beat, trap_808_pattern
    from engine.composition.melody_gen import saint_jhn_melody, dark_chords, dark_arp

    root = 48
    seed = 42

    # Drums
    beat = full_trap_beat(bars=bars, bpb=BPB, style="dark")
    kit = create_heavy_kit(SR)
    drum_notes = []
    for track_name, notes in beat.items():
        if track_name != "808":
            drum_notes.extend(notes)
    drum_audio = kit.render_pattern(drum_notes, total_samples, BPM)

    # 808
    bass808 = preset_dark_trap(SR)
    e808_notes = trap_808_pattern(bars, BPB, root=36, style="melodic")
    e808_audio = bass808.render_pattern(e808_notes, total_samples, BPM)

    # Melody
    melody_notes = saint_jhn_melody(root=root, bars=min(bars, 8), bpm=BPM, seed=seed)
    melody_audio = _render_melody_notes(melody_notes, total_samples, BPM)

    # Pad
    pad_notes = dark_chords(root=root, bars=min(bars, 8), bpm=BPM)
    pad_audio = _render_pad_notes(pad_notes, total_samples, BPM)

    # Arp
    arp_notes = dark_arp(root=root + 12, bars=min(bars, 8), bpm=BPM, seed=seed + 2)
    arp_audio = _render_melody_notes(arp_notes, total_samples, BPM) * 0.3

    # Quick mix -- no master chain for speed
    mix = (
        drum_audio * 0.80
        + e808_audio * 0.90
        + melody_audio * 0.45
        + pad_audio * 0.25
        + arp_audio * 0.15
    ).astype(np.float32)

    mix = _normalize_peak(mix)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / "mix.wav"
    _save_wav(mix, path)
    print(f"Quick mix ({args.demo} demo, {bars} bars):")
    _print_stats(mix, path, elapsed=elapsed)


def cmd_patch(args: argparse.Namespace) -> None:
    """Render a named synth patch."""
    from engine.synthesis.patches import (
        render_reese, render_growl, render_screech, render_wobble,
        render_talking_bass, render_dark_lead, render_dark_pad, render_pluck,
        render_proghouse_pad, render_proghouse_pluck, render_proghouse_bass,
        render_deep_sub, render_minimal_pad,
    )
    from engine.synthesis.oscillators import midi_to_hz

    patches = {
        "reese": render_reese,
        "growl": render_growl,
        "screech": render_screech,
        "wobble": render_wobble,
        "talking_bass": render_talking_bass,
        "dark_lead": render_dark_lead,
        "dark_pad": render_dark_pad,
        "pluck": render_pluck,
        "proghouse_pad": render_proghouse_pad,
        "proghouse_pluck": render_proghouse_pluck,
        "proghouse_bass": render_proghouse_bass,
        "deep_sub": render_deep_sub,
        "minimal_pad": render_minimal_pad,
    }

    name = args.name
    if name not in patches:
        print(f"Unknown patch: {name!r}. Available: {', '.join(sorted(patches))}")
        sys.exit(1)

    t0 = time.monotonic()
    midi = _note_name_to_midi(args.note)
    freq = midi_to_hz(midi)
    dur_samp = int(args.duration * SR)

    fn = patches[name]
    audio = fn(freq, dur_samp, SR)

    # Handle stereo output (proghouse_pad returns (2, N))
    if audio.ndim == 2:
        audio = (audio[0] + audio[1]) * 0.5  # mono mixdown for preview

    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    path = OUTPUT_DIR / f"patch_{name}.wav"
    _save_wav(audio, path)
    print(f"Patch '{name}' ({args.note}, {freq:.1f} Hz):")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_instrument(args: argparse.Namespace) -> None:
    """Render a sample instrument note."""
    from engine.synthesis.sample_instrument import SampleInstrument

    t0 = time.monotonic()
    midi = _note_name_to_midi(args.note)
    dur_samp = int(args.duration * SR)

    inst = SampleInstrument.from_directory(args.path, SR)
    audio = inst.render_note(midi, dur_samp, velocity=100)
    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    inst_name = inst.name or Path(args.path).name
    path = OUTPUT_DIR / f"instrument_{inst_name}.wav"
    _save_wav(audio, path)
    print(f"Instrument '{inst_name}' ({args.note}, MIDI {midi}):")
    print(f"  Zones: {len(inst.zones)}")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_drumkit(args: argparse.Namespace) -> None:
    """Render a drum kit loop from a sample directory."""
    from engine.synthesis.sample_player import SampleDrumKit
    from engine.composition.trap_patterns import full_trap_beat

    t0 = time.monotonic()
    bars = args.bars
    total_beats = bars * BPB
    total_samples = _beats_to_samples(total_beats, bpm=args.bpm)

    kit = SampleDrumKit.from_directory(args.kit, sample_rate=SR)

    beat = full_trap_beat(bars=bars, bpb=BPB, style="dark")
    all_notes = []
    for track_name, notes in beat.items():
        if track_name != "808":
            all_notes.extend(notes)

    audio = kit.render_pattern(all_notes, total_samples, args.bpm)
    audio = _normalize_peak(audio)
    elapsed = time.monotonic() - t0

    kit_name = Path(args.kit).name
    path = OUTPUT_DIR / f"drumkit_{kit_name}.wav"
    _save_wav(audio, path)
    print(f"Drum kit '{kit_name}' ({bars} bars, {len(all_notes)} hits, {args.bpm} BPM):")
    print(f"  Samples loaded: {len(kit.samples)}")
    _print_stats(audio, path, elapsed=elapsed)


def cmd_palette(args: argparse.Namespace) -> None:
    """List palette contents or render a combination."""
    import json
    from engine.synthesis.patches import render_deep_sub, render_minimal_pad
    from engine.synthesis.oscillators import midi_to_hz

    palette_path = Path("palettes/sounds.json")
    if not palette_path.exists():
        print(f"Palette not found: {palette_path}")
        sys.exit(1)

    palette = json.loads(palette_path.read_text())

    patch_fns = {
        "deep_sub": render_deep_sub,
        "minimal_pad": render_minimal_pad,
    }

    if args.action == "list":
        for cat, data in palette.items():
            if cat.startswith("_"):
                continue
            if cat == "combinations":
                print(f"\n  Combinations:")
                for name, combo in data.items():
                    layers = ", ".join(combo["layers"])
                    print(f"    {name}: [{layers}]  {combo.get('bpm', '?')} BPM")
                    print(f"      {combo.get('feel', '')}")
                continue
            if not isinstance(data, dict) or "sounds" not in data:
                continue
            print(f"\n  {cat}: {data.get('description', '')}")
            for s in data["sounds"]:
                print(f"    {s['name']:12s}  patch={s['patch']:15s}  note={s['note']}")
            if data.get("arrangement_notes"):
                print(f"    -> {data['arrangement_notes']}")
        return

    # -- render --
    dur_samp = int(args.duration * SR)

    if args.combo:
        combos = palette.get("combinations", {})
        combo = combos.get(args.combo)
        if combo is None:
            print(f"Unknown combo: {args.combo}. Available: {', '.join(combos)}")
            sys.exit(1)

        t0 = time.monotonic()
        stereo = np.zeros((2, dur_samp), dtype=np.float64)

        for layer_ref in combo["layers"]:
            cat_name, sound_name = layer_ref.split("/")
            cat = palette.get(cat_name, {})
            sound = next((s for s in cat.get("sounds", []) if s["name"] == sound_name), None)
            if sound is None:
                print(f"  Warning: sound {layer_ref} not found, skipping")
                continue

            fn = patch_fns.get(sound["patch"])
            if fn is None:
                print(f"  Warning: patch {sound['patch']} not wired, skipping")
                continue

            freq = midi_to_hz(sound["midi"])
            audio = fn(freq, dur_samp, SR)

            if hasattr(audio, 'ndim') and audio.ndim == 2:
                n = min(audio.shape[1], dur_samp)
                stereo[:, :n] += audio[:, :n].astype(np.float64) * 0.5
            else:
                n = min(len(audio), dur_samp)
                stereo[0, :n] += audio[:n].astype(np.float64) * 0.5
                stereo[1, :n] += audio[:n].astype(np.float64) * 0.5
            print(f"  + {layer_ref} ({sound['note']}, {freq:.1f} Hz)")

        peak = np.max(np.abs(stereo))
        if peak > 0:
            stereo *= 0.9 / peak
        elapsed = time.monotonic() - t0

        path = OUTPUT_DIR / f"palette_{args.combo}.wav"
        _save_wav(stereo.astype(np.float32), path)
        print(f"\nCombo '{args.combo}':")
        if combo.get("feel"):
            print(f"  Feel: {combo['feel']}")
        _print_stats(stereo.astype(np.float32), path, elapsed=elapsed)

    elif args.category:
        cat = palette.get(args.category)
        if cat is None or "sounds" not in cat:
            cats = [k for k in palette if not k.startswith("_") and k != "combinations"]
            print(f"Unknown category: {args.category}. Available: {', '.join(cats)}")
            sys.exit(1)

        t0 = time.monotonic()
        for sound in cat["sounds"]:
            fn = patch_fns.get(sound["patch"])
            if fn is None:
                print(f"  Warning: patch {sound['patch']} not wired, skipping")
                continue
            freq = midi_to_hz(sound["midi"])
            audio = fn(freq, dur_samp, SR)
            if hasattr(audio, 'ndim') and audio.ndim == 2:
                audio_save = audio
            else:
                audio_save = audio
            audio_save = _normalize_peak(audio_save)
            path = OUTPUT_DIR / f"palette_{args.category}_{sound['name']}.wav"
            _save_wav(audio_save, path)
            print(f"  {sound['name']}: {path.name}")
        print(f"  Render time: {time.monotonic() - t0:.3f}s")
    else:
        print("Specify --combo or --category to render. Use 'list' to see options.")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="preview.py",
        description="Rapid sound design iteration tool for the music engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- kick --
    p = sub.add_parser("kick", help="Render a single 808 kick hit")
    p.add_argument("--pitch", type=float, default=45.0, help="Fundamental freq Hz")
    p.add_argument("--decay", type=float, default=0.5, help="Decay time in seconds")
    p.add_argument("--drive", type=float, default=2.0, help="Tube saturation amount")
    p.add_argument("--click", type=float, default=0.3, help="Click transient intensity")
    p.add_argument("--duration", type=float, default=0.8, help="Total render duration (s)")
    p.set_defaults(func=cmd_kick)

    # -- snare --
    p = sub.add_parser("snare", help="Render a single snare hit")
    p.add_argument("--tone-freq", type=float, default=200.0, help="Tone body freq Hz")
    p.add_argument("--tone-decay", type=float, default=0.08, help="Tone decay (s)")
    p.add_argument("--decay", type=float, default=0.15, help="Noise tail decay (s)")
    p.add_argument("--noise-color", choices=["white", "pink"], default="white")
    p.add_argument("--drive", type=float, default=1.5, help="Saturation drive")
    p.add_argument("--duration", type=float, default=0.5, help="Total render duration (s)")
    p.set_defaults(func=cmd_snare)

    # -- 808 --
    p = sub.add_parser("808", help="Render a single 808 bass note")
    p.add_argument("--note", type=str, default="C2", help="Note name (e.g. E1, C2, F#1)")
    p.add_argument("--decay", type=float, default=None, help="Tail decay in seconds")
    p.add_argument("--drive", type=float, default=None, help="Saturation drive")
    p.add_argument("--duration", type=float, default=2.0, help="Total duration (s)")
    p.set_defaults(func=cmd_808)

    # -- hat --
    p = sub.add_parser("hat", help="Render a hi-hat pattern")
    p.add_argument("--style", choices=["trap", "dark_trap", "basic"],
                   default="dark_trap", help="Hi-hat pattern style")
    p.add_argument("--bars", type=int, default=4, help="Number of bars")
    p.set_defaults(func=cmd_hat)

    # -- melody --
    p = sub.add_parser("melody", help="Render a melody preview")
    p.add_argument("--scale", type=str, default="C minor",
                   help='Scale (e.g. "C minor", "E phrygian")')
    p.add_argument("--bars", type=int, default=4, help="Number of bars")
    p.add_argument("--density", type=float, default=0.4, help="Note density 0.0-1.0")
    p.add_argument("--darkness", type=float, default=0.7, help="Darkness 0.0-1.0")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.set_defaults(func=cmd_melody)

    # -- pad --
    p = sub.add_parser("pad", help="Render a pad sound")
    p.add_argument("--note", type=str, default="C3", help="Note name")
    p.add_argument("--duration", type=float, default=3.0, help="Duration (s)")
    p.add_argument("--attack", type=float, default=0.3, help="Attack (s)")
    p.add_argument("--decay-env", type=float, default=0.5, help="Decay (s)")
    p.add_argument("--sustain", type=float, default=0.7, help="Sustain level 0-1")
    p.add_argument("--release", type=float, default=1.0, help="Release (s)")
    p.add_argument("--cutoff", type=float, default=3000.0, help="LP filter cutoff Hz")
    p.add_argument("--resonance", type=float, default=0.1, help="Filter resonance 0-1")
    p.set_defaults(func=cmd_pad)

    # -- lead --
    p = sub.add_parser("lead", help="Render a lead synth note")
    p.add_argument("--note", type=str, default="A3", help="Note name")
    p.add_argument("--duration", type=float, default=2.0, help="Duration (s)")
    p.add_argument("--voices", type=int, default=5, help="Supersaw voice count")
    p.add_argument("--detune", type=float, default=0.3, help="Detune spread (semitones)")
    p.add_argument("--cutoff", type=float, default=4000.0, help="LP filter cutoff Hz")
    p.add_argument("--resonance", type=float, default=0.3, help="Filter resonance 0-1")
    p.set_defaults(func=cmd_lead)

    # -- drums --
    p = sub.add_parser("drums", help="Render a full drum loop")
    p.add_argument("--style", choices=["trap", "bounce", "minimal", "halftime"],
                   default="trap", help="Drum pattern style")
    p.add_argument("--bars", type=int, default=4, help="Number of bars")
    p.set_defaults(func=cmd_drums)

    # -- bass --
    p = sub.add_parser("bass", help="Render a bass loop")
    p.add_argument("--style", choices=["808", "808_melodic", "808_bouncy"],
                   default="808", help="Bass style")
    p.add_argument("--root", type=str, default="C2", help="Root note (e.g. C2, E1)")
    p.add_argument("--bars", type=int, default=4, help="Number of bars")
    p.add_argument("--decay", type=float, default=None, help="808 decay (s)")
    p.add_argument("--drive", type=float, default=None, help="Saturation drive")
    p.set_defaults(func=cmd_bass)

    # -- section --
    p = sub.add_parser("section", help="Render a section from a demo arrangement")
    p.add_argument("--demo", type=str, default="trap", help="Demo name")
    p.add_argument("--section", type=str, default="hook",
                   help="Section name (intro/verse/hook/breakdown/final_drop)")
    p.add_argument("--bars", type=int, default=4, help="Number of bars")
    p.set_defaults(func=cmd_section)

    # -- stems --
    p = sub.add_parser("stems", help="Export all stems separately")
    p.add_argument("--demo", type=str, default="trap", help="Demo name")
    p.add_argument("--bars", type=int, default=4, help="Number of bars")
    p.set_defaults(func=cmd_stems)

    # -- mix --
    p = sub.add_parser("mix", help="Quick mix of first N bars")
    p.add_argument("--demo", type=str, default="trap", help="Demo name")
    p.add_argument("--bars", type=int, default=8, help="Number of bars")
    p.set_defaults(func=cmd_mix)

    # -- patch --
    p = sub.add_parser("patch", help="Render a named synth patch")
    p.add_argument("--name", type=str, required=True,
                   help="Patch name (reese, growl, screech, wobble, talking_bass, "
                        "dark_lead, dark_pad, pluck, proghouse_pad, proghouse_pluck, "
                        "proghouse_bass)")
    p.add_argument("--note", type=str, default="C2", help="Note name")
    p.add_argument("--duration", type=float, default=2.0, help="Duration (s)")
    p.set_defaults(func=cmd_patch)

    # -- instrument --
    p = sub.add_parser("instrument", help="Render a sample instrument note")
    p.add_argument("--path", type=str, required=True,
                   help="Path to instrument directory (with instrument.json)")
    p.add_argument("--note", type=str, default="C4", help="Note name")
    p.add_argument("--duration", type=float, default=2.0, help="Duration (s)")
    p.set_defaults(func=cmd_instrument)

    # -- drumkit --
    p = sub.add_parser("drumkit", help="Render a drum loop from a sample kit")
    p.add_argument("--kit", type=str, default="samples/808",
                   help="Path to drum kit directory")
    p.add_argument("--bars", type=int, default=4, help="Number of bars")
    p.add_argument("--bpm", type=float, default=BPM, help="Tempo BPM")
    p.set_defaults(func=cmd_drumkit)

    # -- palette --
    p = sub.add_parser("palette", help="List or render sounds from the palette")
    p.add_argument("action", choices=["list", "render"],
                   help="'list' shows all sounds, 'render' renders a combo")
    p.add_argument("--combo", type=str, default=None,
                   help="Combination name to render (e.g. 'deep-meditation')")
    p.add_argument("--category", type=str, default=None,
                   help="Render all sounds in a category (e.g. 'spiritual-healing')")
    p.add_argument("--duration", type=float, default=8.0,
                   help="Duration in seconds")
    p.set_defaults(func=cmd_palette)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
