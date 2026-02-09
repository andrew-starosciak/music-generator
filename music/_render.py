"""Shared rendering helpers for track scripts.

Common plumbing between patterns and audio output — extracted from
demo scripts so tracks don't duplicate boilerplate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from engine.core.types import AudioBuffer, Note
from engine.synthesis.oscillators import midi_to_hz, render_sine
from engine.synthesis.envelope import ADSREnvelope, render_adsr
from engine.synthesis.patches import render_dark_pad, render_dark_lead, render_pluck
from engine.synthesis.filters import MoogLadder


# ---------------------------------------------------------------------------
# Melody / pad rendering
# ---------------------------------------------------------------------------

def render_melody(
    notes: list[Note],
    total_samples: int,
    sr: int,
    bpm: float,
    timbre: str = "pluck",
) -> np.ndarray:
    """Render a note list to audio. Timbres: pluck, lead, sine."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)

        if timbre == "pluck":
            tone = render_pluck(freq, dur_samp, sr,
                                brightness=0.4, decay_ms=500.0).astype(np.float64)
        elif timbre == "lead":
            tone = render_dark_lead(freq, dur_samp, sr,
                                    brightness=0.3, decay_ms=400.0).astype(np.float64)
        else:
            sine, _ = render_sine(freq, dur_samp, sr)
            tone = sine.astype(np.float64)

        tone *= note.velocity / 127.0
        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    return out.astype(np.float32)


def render_pad(
    notes: list[Note],
    total_samples: int,
    sr: int,
    bpm: float,
    morph_rate: float = 0.08,
    reverb_decay: float = 3.0,
) -> np.ndarray:
    """Render sustained pad chords — wavetable morphing + reverb."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_sec = note.duration * beats_to_sec
        dur_samp = int(dur_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        tone = render_dark_pad(freq, dur_samp, sr,
                               morph_rate=morph_rate,
                               reverb_decay=reverb_decay).astype(np.float64)

        env = render_adsr(
            ADSREnvelope(attack=0.6, decay=0.3, sustain=0.8, release=2.0),
            dur_sec, sr,
        )
        if len(env) < dur_samp:
            env = np.pad(env, (0, dur_samp - len(env)))
        tone = tone * env[:dur_samp] * (note.velocity / 127.0)

        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Section-based rendering
# ---------------------------------------------------------------------------

def render_for_sections(
    section_map: dict,
    patterns: dict[str, list[Note]],
    render_fn,
    total_samples: int,
    bpm: float,
) -> np.ndarray:
    """Render patterns per section using a render function.

    render_fn(notes, num_samples, bpm) -> np.ndarray
    """
    audio = np.zeros(total_samples, dtype=np.float32)
    for name, entry in section_map.items():
        notes = patterns.get(name, [])
        if not notes:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]
        rendered = render_fn(notes, sec_samples, bpm)
        e = min(s + len(rendered), total_samples)
        audio[s:e] += rendered[:e - s]
    return audio


def extract_kick(
    section_map: dict,
    drum_patterns: dict[str, list[Note]],
    kit,
    total_samples: int,
    bpm: float,
) -> np.ndarray:
    """Extract kick audio from drum patterns for sidechain reference."""
    kick_audio = np.zeros(total_samples, dtype=np.float32)
    for name, entry in section_map.items():
        notes = drum_patterns.get(name, [])
        kick_notes = [n for n in notes if n.pitch in (35, 36)]
        if not kick_notes:
            continue
        sec_samples = entry["end_sample"] - entry["start_sample"]
        s = entry["start_sample"]
        rendered = kit.render_pattern(kick_notes, sec_samples, bpm)
        e = min(s + len(rendered), total_samples)
        kick_audio[s:e] += rendered[:e - s]
    return kick_audio


# ---------------------------------------------------------------------------
# Filter sweep
# ---------------------------------------------------------------------------

def filter_sweep(
    audio: np.ndarray,
    sr: int,
    start_hz: float,
    end_hz: float,
    resonance: float = 0.3,
) -> np.ndarray:
    """Apply Moog ladder filter with logarithmic frequency sweep."""
    ladder = MoogLadder(sr)
    cutoff = np.exp(np.linspace(
        np.log(start_hz), np.log(end_hz), len(audio),
    )).astype(np.float32)
    return ladder.process(audio, cutoff_hz=cutoff, resonance=resonance)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_track(audio_buffer: AudioBuffer, path: str | Path) -> None:
    """Write AudioBuffer to 24-bit WAV and print stats."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = audio_buffer.data
    if data.ndim == 2:
        data = data.T
    sf.write(str(path), data, audio_buffer.sample_rate, subtype="PCM_24")

    peak = np.max(np.abs(data))
    rms = np.sqrt(np.mean(data**2))
    print(f"\nDone! {path} ({path.stat().st_size / 1024:.1f} KB)")
    print(f"  Peak: {20 * np.log10(peak + 1e-10):.1f} dBFS")
    print(f"  RMS:  {20 * np.log10(rms + 1e-10):.1f} dBFS")
    print(f"  Duration: {len(data) / audio_buffer.sample_rate:.1f}s")


def write_stems(
    stems: dict[str, np.ndarray],
    output_dir: str | Path,
    sr: int,
) -> None:
    """Write individual stem WAVs to a directory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, audio in stems.items():
        path = output_dir / f"{name}.wav"
        data = audio
        if data.ndim == 2:
            data = data.T
        sf.write(str(path), data, sr, subtype="FLOAT")
        print(f"  stem: {path}")
