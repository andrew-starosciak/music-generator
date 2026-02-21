"""Renders recipe arrangements to audio with per-track effects and master processing."""

from __future__ import annotations

import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.composition.arrangement import (
    Arrangement,
    Section,
    SectionType,
    Transition,
    render_downlifter,
    render_impact,
    render_pitch_riser,
    render_riser,
)
from engine.core.config import EngineConfig
from engine.core.types import AudioBuffer, Note
from engine.effects.chain import EffectsChain, master_chain
from engine.effects.spatial import Chorus, PlateReverb, StereoDelay, StereoWidener
from engine.mixing.mixer import mono_below
from engine.synthesis.drums import create_heavy_kit, create_sample_kit
from engine.synthesis.oscillators import midi_to_hz, render_fm, render_sine
from engine.synthesis.patch_registry import PatchEntry, PatchRegistry
from engine.synthesis.sample_instrument import SampleInstrument
from engine.synthesis.sample_player import SamplePlayer
from engine.synthesis.patches import (
    render_dark_lead, render_dark_pad, render_deep_sub, render_growl,
    render_minimal_pad, render_pluck,
    render_proghouse_bass, render_proghouse_pad, render_proghouse_pluck,
    render_reese as render_reese_hq, render_screech, render_talking_bass,
    render_wobble,
)
from engine.synthesis.trap808 import preset_dark_trap, preset_sub_heavy
from engine.synthesis.wavetable import WavetableOscillator, wt_basic, wt_warm

from music._render import render_for_sections, render_melody, render_pad

from server.recipe import Recipe, generate_pattern

log = logging.getLogger(__name__)


def _apply_cutoff(audio: np.ndarray, cutoff, sr: int) -> np.ndarray:
    """Apply filter sweep if cutoff param is a [start, end] pair."""
    if not isinstance(cutoff, (list, tuple)) or len(cutoff) != 2:
        return audio
    lo, hi = float(cutoff[0]), float(cutoff[1])
    if lo <= 20 and hi >= 20000:  # bypass — full range
        return audio
    from engine.composition.automation import filter_sweep
    return filter_sweep(audio, sr, lo, hi, len(audio), resonance=0.3, curve="log")

OUTPUT_DIR = Path("output/dashboard_preview")
SAMPLE_DIR = Path("samples/808")


class RenderResult:
    def __init__(self, render_id: str, file_path: Path, duration_sec: float, peak_db: float):
        self.render_id = render_id
        self.file_path = file_path
        self.duration_sec = duration_sec
        self.peak_db = peak_db


# ---------------------------------------------------------------------------
# Sidechain compression (simple envelope follower)
# ---------------------------------------------------------------------------

def _sidechain_compress(
    audio: np.ndarray,
    trigger: np.ndarray,
    threshold: float = 0.5,
    ratio: float = 3.0,
    attack_samples: int = 44,
    release_samples: int = 6615,
) -> np.ndarray:
    """Apply sidechain compression to *audio* triggered by *trigger* (kick).

    Works on 1-D or per-channel.  Returns same shape as input.
    Uses block-based envelope following for speed.
    """
    if trigger.ndim > 1:
        trigger = np.mean(trigger, axis=0)
    trigger = np.abs(trigger)

    # Block-based envelope follower (process in chunks for speed)
    block_size = max(attack_samples, 64)
    n_blocks = (len(trigger) + block_size - 1) // block_size
    env = np.zeros(len(trigger), dtype=np.float64)
    rel_coeff = np.exp(-1.0 / max(release_samples, 1))

    prev = 0.0
    for b in range(n_blocks):
        s = b * block_size
        e = min(s + block_size, len(trigger))
        block_peak = np.max(trigger[s:e])
        # Attack: jump to peak. Release: exponential decay.
        if block_peak > prev:
            level = block_peak
        else:
            level = prev * (rel_coeff ** (e - s))
        env[s:e] = np.linspace(prev, level, e - s)
        prev = level

    # Smooth envelope to remove block-boundary staircase artifacts
    from scipy.ndimage import gaussian_filter1d
    env = gaussian_filter1d(env, sigma=block_size * 0.5)

    # Gain reduction (vectorized)
    gain = np.ones_like(env)
    above = env > threshold
    gain[above] = (threshold + (env[above] - threshold) / ratio) / (env[above] + 1e-10)
    gain = np.clip(gain, 0.35, 1.0)

    if audio.ndim == 2:
        n = min(audio.shape[1], len(gain))
        out = audio.copy().astype(np.float64)
        out[:, :n] *= gain[:n]
        return out
    else:
        n = min(len(audio), len(gain))
        out = audio.copy().astype(np.float64)
        out[:n] *= gain[:n]
        return out


def _normalize_track(audio: np.ndarray, target_peak: float = 0.5) -> np.ndarray:
    """Peak-normalize a track to *target_peak* (-6 dBFS at 0.5).

    Ensures consistent levels entering the mix regardless of patch loudness.
    """
    peak = np.max(np.abs(audio))
    if peak < 1e-8:
        return audio
    return audio * (target_peak / peak)


# ---------------------------------------------------------------------------
# Super Saw oscillator — the progressive house sound
# ---------------------------------------------------------------------------

def _polyblep(phase: np.ndarray, dt: float) -> np.ndarray:
    """PolyBLEP correction for band-limited waveforms.

    Smooths the discontinuity at phase=0/1 to suppress aliasing.
    *dt* is frequency / sample_rate (phase increment per sample).
    """
    blep = np.zeros_like(phase)
    # Rising edge at phase ≈ 0 (wrapped from 1)
    mask1 = phase < dt
    t1 = phase[mask1] / dt
    blep[mask1] = 2.0 * t1 - t1 * t1 - 1.0
    # Falling side at phase ≈ 1
    mask2 = phase > (1.0 - dt)
    t2 = (phase[mask2] - 1.0) / dt
    blep[mask2] = t2 * t2 + 2.0 * t2 + 1.0
    return blep


def _render_supersaw(freq: float, num_samples: int, sr: int,
                     num_voices: int = 7, detune_cents: float = 25.0) -> np.ndarray:
    """Render a unison-detuned super saw wave (JP-8000 style).

    Uses PolyBLEP anti-aliasing to suppress aliasing artifacts.
    *num_voices* oscillators spread across *detune_cents*. Center voice is
    loudest, outer voices progressively softer for a focused but wide sound.
    """
    center = num_voices // 2
    t = np.arange(num_samples, dtype=np.float64) / sr
    out = np.zeros(num_samples, dtype=np.float64)
    total_gain = 0.0

    for i in range(num_voices):
        offset = (i - center) * detune_cents / max(center, 1)
        voice_freq = freq * (2.0 ** (offset / 1200.0))
        dt = voice_freq / sr  # phase increment per sample
        phase = (voice_freq * t + i * 0.13) % 1.0
        # Naive saw + PolyBLEP correction
        saw = 2.0 * phase - 1.0 - _polyblep(phase, dt)
        gain = 1.0 - 0.12 * abs(i - center)
        out += saw * gain
        total_gain += gain

    out /= total_gain
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Time-varying filters for modulated synthesis
# ---------------------------------------------------------------------------

def _apply_lp_sweep(audio: np.ndarray, sr: int,
                    start_hz: float, end_hz: float,
                    Q: float = 0.707) -> np.ndarray:
    """Apply lowpass filter sweeping from *start_hz* to *end_hz* over duration."""
    from scipy.signal import sosfilt, sosfilt_zi

    chunk_size = max(int(0.015 * sr), 256)  # 15ms chunks
    n_chunks = (len(audio) + chunk_size - 1) // chunk_size
    out = np.zeros_like(audio)

    # Carry filter state between chunks to avoid clicks
    sos = _biquad_lp_sos(start_hz, sr, Q)
    zi = sosfilt_zi(sos) * audio[0]

    for ci in range(n_chunks):
        s = ci * chunk_size
        e = min(s + chunk_size, len(audio))
        progress = ci / max(n_chunks - 1, 1)
        cutoff = start_hz + (end_hz - start_hz) * progress
        cutoff = np.clip(cutoff, 30, sr * 0.45)
        sos = _biquad_lp_sos(cutoff, sr, Q)
        out[s:e], zi = sosfilt(sos, audio[s:e], zi=zi)

    return out


def _apply_lp_lfo(audio: np.ndarray, sr: int,
                  base_hz: float = 2000.0, depth_hz: float = 1500.0,
                  rate_hz: float = 0.2, Q: float = 0.707) -> np.ndarray:
    """Apply lowpass filter with LFO-modulated cutoff for evolving pads."""
    from scipy.signal import sosfilt, sosfilt_zi

    chunk_size = max(int(0.015 * sr), 256)
    n_chunks = (len(audio) + chunk_size - 1) // chunk_size
    out = np.zeros_like(audio)

    # Carry filter state between chunks to avoid clicks
    init_cutoff = np.clip(base_hz, 50, sr * 0.45)
    sos = _biquad_lp_sos(init_cutoff, sr, Q)
    zi = sosfilt_zi(sos) * audio[0]

    for ci in range(n_chunks):
        s = ci * chunk_size
        e = min(s + chunk_size, len(audio))
        t = s / sr
        cutoff = base_hz + depth_hz * np.sin(2.0 * np.pi * rate_hz * t)
        cutoff = np.clip(cutoff, 50, sr * 0.45)
        sos = _biquad_lp_sos(cutoff, sr, Q)
        out[s:e], zi = sosfilt(sos, audio[s:e], zi=zi)

    return out


def _biquad_lp_sos(cutoff: float, sr: int, Q: float = 0.707) -> np.ndarray:
    """Design a resonant lowpass biquad (Audio EQ Cookbook) as SOS matrix."""
    w0 = 2.0 * np.pi * cutoff / sr
    alpha = np.sin(w0) / (2.0 * Q)
    cos_w0 = np.cos(w0)

    b0 = (1.0 - cos_w0) / 2.0
    b1 = 1.0 - cos_w0
    b2 = (1.0 - cos_w0) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha

    # SOS format: [[b0, b1, b2, 1, a1/a0, a2/a0]]
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


# ---------------------------------------------------------------------------
# New patch renderers
# ---------------------------------------------------------------------------

def _fast_render_supersaw_pad(notes: list[Note], total_samples: int,
                              sr: int, bpm: float) -> np.ndarray:
    """Super saw pad: 7-voice detuned saw, slow attack, filter LFO.

    THE progressive house pad sound — thick, evolving, warm.
    """
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        raw = _render_supersaw(freq, dur_samp, sr,
                               num_voices=7, detune_cents=30.0)

        # Filter LFO: cutoff breathes between 800-3500 Hz at ~0.15 Hz
        filtered = _apply_lp_lfo(raw.astype(np.float64), sr,
                                 base_hz=1800.0, depth_hz=1200.0,
                                 rate_hz=0.15, Q=1.2)

        # Slow attack (300ms), long sustain, gentle release (400ms)
        att = min(int(0.3 * sr), dur_samp)
        rel = min(int(0.4 * sr), dur_samp)
        env = np.ones(dur_samp, dtype=np.float64)
        if att > 0:
            env[:att] = np.linspace(0, 1, att) ** 0.7
        if rel > 0 and dur_samp > rel:
            env[-rel:] = np.linspace(1, 0, rel) ** 0.5

        filtered *= env * (note.velocity / 127.0)
        end = min(start + dur_samp, total_samples)
        out[start:end] += filtered[:end - start]

    return out.astype(np.float32)


def _fast_render_supersaw_stab(notes: list[Note], total_samples: int,
                               sr: int, bpm: float) -> np.ndarray:
    """Super saw stab: punchy chord hit with fast attack and short decay."""
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        raw = _render_supersaw(freq, dur_samp, sr,
                               num_voices=7, detune_cents=20.0)

        # Filter envelope: bright attack → darker sustain
        filtered = _apply_lp_sweep(raw.astype(np.float64), sr,
                                   start_hz=6000.0, end_hz=1200.0, Q=1.5)

        # Punchy envelope: instant attack, fast decay (150ms), low sustain
        env = np.zeros(dur_samp, dtype=np.float64)
        att = max(1, int(0.003 * sr))
        env[:att] = np.linspace(0, 1, att)
        sus = 0.25
        decay_samp = min(int(0.15 * sr), dur_samp - att)
        if decay_samp > 0:
            env[att:att + decay_samp] = 1.0 - (1.0 - sus) * np.linspace(0, 1, decay_samp) ** 0.5
        if att + decay_samp < dur_samp:
            env[att + decay_samp:] = sus
        # Release
        rel = min(int(0.1 * sr), dur_samp)
        if rel > 0 and dur_samp > rel:
            env[-rel:] *= np.linspace(1, 0, rel)

        filtered *= env * (note.velocity / 127.0)
        end = min(start + dur_samp, total_samples)
        out[start:end] += filtered[:end - start]

    return out.astype(np.float32)


def _fast_render_strobe_lead(notes: list[Note], total_samples: int,
                              sr: int, bpm: float) -> np.ndarray:
    """Strobe lead: 5-voice supersaw with quarter-note synced filter LFO.

    Mid-width unison (15 cents) with slow LP filter sweep — the pulsing
    'Strobe' lead sound.  Held notes, not pluck.
    """
    from scipy.signal import sosfilt, sosfilt_zi

    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm
    lfo_rate = bpm / 60.0 / 4.0  # 1/4 note sync

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        raw = _render_supersaw(freq, dur_samp, sr,
                               num_voices=5, detune_cents=15.0)

        # Chunked LP filter with LFO-modulated cutoff (1200-5000 Hz), Q=2.5
        chunk_sz = max(int(0.015 * sr), 256)
        n_chunks = max(1, (dur_samp + chunk_sz - 1) // chunk_sz)
        filtered = np.zeros(dur_samp, dtype=np.float64)
        raw64 = raw.astype(np.float64)
        init_sos = _biquad_lp_sos(3100.0, sr, Q=2.5)
        zi = sosfilt_zi(init_sos) * raw64[0]

        for ci in range(n_chunks):
            s = ci * chunk_sz
            e = min(s + chunk_sz, dur_samp)
            t = (start + s) / sr  # absolute time for LFO phase
            lfo = np.sin(2.0 * np.pi * lfo_rate * t)
            cutoff = 3100.0 + 1900.0 * lfo  # sweeps 1200-5000 Hz
            cutoff = np.clip(cutoff, 50, sr * 0.45)
            sos = _biquad_lp_sos(cutoff, sr, Q=2.5)
            filtered[s:e], zi = sosfilt(sos, raw64[s:e], zi=zi)

        # ADSR: 10ms attack, sustain=0.9, 200ms release
        att = max(1, int(0.010 * sr))
        rel = min(int(0.200 * sr), dur_samp)
        env = np.full(dur_samp, 0.9, dtype=np.float64)
        env[:att] = np.linspace(0, 1.0, att)
        if att < dur_samp:
            # Brief decay to sustain level
            decay_end = min(att + max(1, int(0.02 * sr)), dur_samp)
            env[att:decay_end] = np.linspace(1.0, 0.9, decay_end - att)
        if rel > 0 and dur_samp > rel:
            env[-rel:] = np.linspace(0.9, 0, rel)

        filtered *= env * (note.velocity / 127.0)
        end = min(start + dur_samp, total_samples)
        out[start:end] += filtered[:end - start]

    # Soft-limit
    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = np.tanh(out / peak * 1.5) / np.tanh(1.5)

    return out.astype(np.float32)


def _fast_render_mau5_pluck(notes: list[Note], total_samples: int,
                            sr: int, bpm: float) -> np.ndarray:
    """Deadmau5-style pluck: resonant filter with envelope tracking.

    Bright attack that decays into warmth — the 'ping' is from high resonance
    at the filter cutoff as it sweeps down.
    """
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)

        # Saw + slight detune for body
        raw = _render_supersaw(freq, dur_samp, sr,
                               num_voices=3, detune_cents=8.0)

        # Resonant filter envelope: 8kHz → 600Hz in ~250ms, Q=3 for the ping
        filter_decay = min(int(0.25 * sr), dur_samp)
        chunk_sz = max(int(0.015 * sr), 256)  # ~15ms chunks
        n_chunks = max(1, (dur_samp + chunk_sz - 1) // chunk_sz)
        from scipy.signal import sosfilt, sosfilt_zi
        filtered = np.zeros(dur_samp, dtype=np.float64)
        raw64 = raw.astype(np.float64)
        # Init filter state at starting cutoff
        init_sos = _biquad_lp_sos(8000.0, sr, Q=3.0)
        zi = sosfilt_zi(init_sos) * raw64[0]
        for ci in range(n_chunks):
            s = ci * chunk_sz
            e = min(s + chunk_sz, dur_samp)
            progress = min(s / max(filter_decay, 1), 1.0)
            # Exponential sweep: fast at start, slow at end
            cutoff = 600.0 + 7400.0 * np.exp(-5.0 * progress)
            cutoff = np.clip(cutoff, 200, sr * 0.45)
            sos = _biquad_lp_sos(cutoff, sr, Q=3.0)
            filtered[s:e], zi = sosfilt(sos, raw64[s:e], zi=zi)

        # Amplitude envelope: fast attack, medium decay
        decay_samp = min(int(0.5 * sr), dur_samp)
        env = np.zeros(dur_samp, dtype=np.float64)
        att = max(1, int(0.002 * sr))
        env[:att] = np.linspace(0, 1, att)
        env[att:] = np.exp(-3.0 * np.arange(dur_samp - att, dtype=np.float64) / max(decay_samp, 1))

        filtered *= env * (note.velocity / 127.0)
        end = min(start + dur_samp, total_samples)
        out[start:end] += filtered[:end - start]

    return out.astype(np.float32)


def _fast_render_reese(notes: list[Note], total_samples: int,
                       sr: int, bpm: float) -> np.ndarray:
    """Reese bass: clean sub sine + distorted detuned saw mid layer.

    Sub stays clean and mono below 100 Hz. Mid layer adds harmonics and
    movement through soft-clip saturation.
    """
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        t = np.arange(dur_samp, dtype=np.float64) / sr

        # Sub layer: clean sine
        sub = np.sin(2.0 * np.pi * freq * t) * 0.7

        # Mid layer: two detuned saws with soft-clip distortion
        saw1 = 2.0 * ((freq * 1.005 * t) % 1.0) - 1.0
        saw2 = 2.0 * ((freq * 0.995 * t) % 1.0) - 1.0
        mid_raw = saw1 + saw2
        # Soft clip (tanh saturation) — adds harmonics
        mid = np.tanh(mid_raw * 1.2) * 0.25
        # Bandpass the mid: keep 80-500 Hz to avoid muddying the sub
        from scipy.signal import butter, sosfilt
        if freq < sr * 0.4:
            lo = max(80.0, freq * 0.8) / (sr / 2)
            hi = min(500.0, freq * 6.0) / (sr / 2)
            if lo < hi < 1.0:
                sos_bp = butter(2, [lo, hi], btype='band', output='sos')
                mid = sosfilt(sos_bp, mid)

        mixed = sub + mid

        # Amplitude envelope: fast attack, full sustain, short release
        att = max(1, int(0.005 * sr))
        rel = min(int(0.03 * sr), dur_samp)
        env = np.ones(dur_samp, dtype=np.float64)
        env[:att] = np.linspace(0, 1, att)
        if rel > 0 and dur_samp > rel:
            env[-rel:] = np.linspace(1, 0, rel)

        mixed *= env * (note.velocity / 127.0)
        end = min(start + dur_samp, total_samples)
        out[start:end] += mixed[:end - start]

    return out.astype(np.float32)


def _render_bass_with_sub(
    notes: list[Note], total_samples: int, sr: int, bpm: float,
    patch_fn, sub_level: float = 0.6, mid_level: float = 0.4,
) -> np.ndarray:
    """Render bass with clean sub sine + patch-generated mid layer.

    All bass patches share this structure: a clean sine sub for weight,
    plus a filtered/modulated mid layer for character.  *patch_fn* is
    called as ``patch_fn(freq, dur_samp, sr)`` and returns mono audio.
    """
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        t = np.arange(dur_samp, dtype=np.float64) / sr

        # Sub layer: clean sine
        sub = np.sin(2.0 * np.pi * freq * t) * sub_level

        # Mid layer: patch-specific character
        mid = patch_fn(freq, dur_samp, sr).astype(np.float64) * mid_level

        mixed = sub + mid

        # Velocity envelope
        att = max(1, int(0.005 * sr))
        rel = min(int(0.03 * sr), dur_samp)
        env = np.ones(dur_samp, dtype=np.float64)
        env[:att] = np.linspace(0, 1, att)
        if rel > 0 and dur_samp > rel:
            env[-rel:] = np.linspace(1, 0, rel)

        mixed *= env * (note.velocity / 127.0)
        end = min(start + dur_samp, total_samples)
        out[start:end] += mixed[:end - start]

    return out.astype(np.float32)


def _fast_render_wobble(notes: list[Note], total_samples: int,
                        sr: int, bpm: float) -> np.ndarray:
    """Wobble bass: clean sub sine + LFO-modulated wobble mid layer."""
    return _render_bass_with_sub(notes, total_samples, sr, bpm,
                                 render_wobble, sub_level=0.65, mid_level=0.4)


def _fast_render_growl(notes: list[Note], total_samples: int,
                       sr: int, bpm: float) -> np.ndarray:
    """Growl bass: clean sub sine + formant-filtered growl mid layer."""
    return _render_bass_with_sub(notes, total_samples, sr, bpm,
                                 render_growl, sub_level=0.6, mid_level=0.45)


def _fast_render_screech(notes: list[Note], total_samples: int,
                         sr: int, bpm: float) -> np.ndarray:
    """Screech bass: clean sub sine + FM screech mid layer."""
    return _render_bass_with_sub(notes, total_samples, sr, bpm,
                                 render_screech, sub_level=0.6, mid_level=0.4)


def _fast_render_talking_bass(notes: list[Note], total_samples: int,
                              sr: int, bpm: float) -> np.ndarray:
    """Talking bass: clean sub sine + formant-morphing mid layer."""
    return _render_bass_with_sub(notes, total_samples, sr, bpm,
                                 render_talking_bass, sub_level=0.6, mid_level=0.4)


# ---------------------------------------------------------------------------
# Sample-based track renderer — plays WAV samples with per-note pitch shift
# ---------------------------------------------------------------------------

_SAMPLE_CACHE: dict[str, SamplePlayer] = {}
_INSTRUMENT_CACHE: dict[str, SampleInstrument] = {}


def _get_sample_player(file_path: str, root_note: int = 60) -> SamplePlayer:
    key = f"{file_path}:{root_note}"
    if key not in _SAMPLE_CACHE:
        _SAMPLE_CACHE[key] = SamplePlayer(Path(file_path), root_note=root_note)
    return _SAMPLE_CACHE[key]


def _get_instrument(dir_path: str, sr: int) -> SampleInstrument:
    """Get or create a cached SampleInstrument from a directory."""
    key = f"{dir_path}:{sr}"
    if key not in _INSTRUMENT_CACHE:
        _INSTRUMENT_CACHE[key] = SampleInstrument.from_directory(dir_path, sr)
    return _INSTRUMENT_CACHE[key]


def _render_sample_track(
    sample_path: str, sample_root_note: int,
    notes: list[Note], total_samples: int, sr: int, bpm: float,
) -> np.ndarray:
    """Render notes using a WAV sample or SampleInstrument.

    If *sample_path* points to a directory with ``instrument.json``,
    loads a :class:`SampleInstrument` for multisampled playback.
    Otherwise falls back to single-sample :class:`SamplePlayer`.

    Each note renders into the remaining buffer space so the sample's
    full natural decay rings out — never truncated to note duration.
    """
    p = Path(sample_path)

    # Auto-detect instrument directory
    if p.is_dir() and (p / "instrument.json").exists():
        inst = _get_instrument(sample_path, sr)
        return inst.render_pattern(notes, total_samples, bpm)

    player = _get_sample_player(sample_path, sample_root_note)
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm
    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        if start >= total_samples:
            continue
        pitch_shift = note.pitch - sample_root_note
        # Render into all remaining buffer — SamplePlayer zero-pads past
        # the sample's natural length, so the instrument rings out fully.
        remaining = total_samples - start
        audio = player.render(remaining, sr, pitch_shift, note.velocity)
        out[start:start + len(audio)] += audio.astype(np.float64)

    # Soft-limit overlapping notes
    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = np.tanh(out / peak * 1.5) / np.tanh(1.5)

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Fast melody renderer with cached wavetables
# ---------------------------------------------------------------------------

# Module-level wavetable cache — built once, reused across all renders
_WT_BASIC = None
_WT_WARM = None


def _get_cached_wt():
    global _WT_BASIC, _WT_WARM
    if _WT_BASIC is None:
        _WT_BASIC = wt_basic()
    if _WT_WARM is None:
        _WT_WARM = wt_warm()
    return _WT_BASIC, _WT_WARM


def _fast_render_pluck(freq: float, num_samples: int, sr: int,
                       brightness: float = 0.4, decay_ms: float = 500.0) -> np.ndarray:
    """Render a pluck note reusing cached wavetables (avoids FFT rebuild per note)."""
    wt_b, wt_w = _get_cached_wt()

    # Position envelope: bright attack -> warm decay
    pos_start = 0.2 + 0.6 * brightness
    pos_end = 0.05
    decay_samp = max(1, int(decay_ms * sr / 1000.0))
    pos_env = np.full(num_samples, pos_end, dtype=np.float32)
    n = min(decay_samp, num_samples)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    pos_env[:n] = pos_start + (pos_end - pos_start) * (1.0 - np.exp(-5.0 * t))

    # Layer 1: basic wavetable
    osc1 = WavetableOscillator(wt_b, sample_rate=sr)
    audio1 = osc1.render(freq, num_samples, position=pos_env)

    # Layer 2: warm wavetable, slight detune
    osc2 = WavetableOscillator(wt_w, sample_rate=sr)
    detune = 2.0 ** (5.0 / 1200.0)
    audio2 = osc2.render(freq * detune, num_samples, position=pos_env * 0.6)

    # Layer 3: FM bell transient
    fm_audio, _ = render_fm(
        carrier_freq=freq * 2.0, mod_freq=freq * 3.0, mod_index=2.5,
        num_samples=num_samples, sample_rate=sr,
    )
    fm_decay = max(1, int(decay_ms * 0.5 * sr / 1000.0))
    fm_env = np.zeros(num_samples, dtype=np.float32)
    t_fm = np.linspace(0.0, 1.0, min(fm_decay, num_samples), dtype=np.float32)
    fm_env[:len(t_fm)] = np.exp(-8.0 * t_fm)

    # Mix + amplitude envelope
    mixed = audio1 * 0.45 + audio2 * 0.30 + fm_audio * fm_env * 0.25
    amp_env = np.zeros(num_samples, dtype=np.float32)
    att = max(1, int(0.002 * sr))
    amp_env[:att] = np.linspace(0, 1, att, dtype=np.float32)
    amp_env[att:] = np.exp(-3.0 * np.arange(num_samples - att, dtype=np.float32) / max(decay_samp, 1))
    return (mixed * amp_env).astype(np.float32)


def _fast_render_lead(freq: float, num_samples: int, sr: int,
                      brightness: float = 0.3, decay_ms: float = 400.0) -> np.ndarray:
    """Render a lead note reusing cached wavetables."""
    wt_b, _ = _get_cached_wt()
    pos = 0.3 + 0.5 * brightness
    osc = WavetableOscillator(wt_b, sample_rate=sr)
    audio = osc.render(freq, num_samples, position=np.float32(pos))

    # Amplitude envelope
    decay_samp = max(1, int(decay_ms * sr / 1000.0))
    att = max(1, int(0.005 * sr))
    env = np.zeros(num_samples, dtype=np.float32)
    env[:att] = np.linspace(0, 1, att, dtype=np.float32)
    sus = max(0.3, 1.0 - decay_ms / 2000.0)
    env[att:] = sus + (1.0 - sus) * np.exp(-3.0 * np.arange(num_samples - att, dtype=np.float32) / max(decay_samp, 1))
    return (audio * env).astype(np.float32)


def _fast_render_pad_note(freq: float, num_samples: int, sr: int) -> np.ndarray:
    """Render a warm pad note using cached wavetables — slow attack, long sustain."""
    _, wt_w = _get_cached_wt()

    # Warm wavetable at low position for mellow tone
    osc1 = WavetableOscillator(wt_w, sample_rate=sr)
    audio1 = osc1.render(freq, num_samples, position=np.float32(0.15))

    # Second layer: slight detune for width
    osc2 = WavetableOscillator(wt_w, sample_rate=sr)
    detune = 2.0 ** (7.0 / 1200.0)  # 7 cents
    audio2 = osc2.render(freq * detune, num_samples, position=np.float32(0.1))

    mixed = audio1 * 0.55 + audio2 * 0.45

    # Slow attack (100ms), long sustain, gentle release (200ms)
    att = min(int(0.1 * sr), num_samples)
    rel = min(int(0.2 * sr), num_samples)
    env = np.ones(num_samples, dtype=np.float32)
    if att > 0:
        env[:att] = np.linspace(0, 1, att, dtype=np.float32) ** 0.5
    if rel > 0 and num_samples > rel:
        env[-rel:] = np.linspace(1, 0, rel, dtype=np.float32) ** 0.5

    return (mixed * env).astype(np.float32)


def _fast_render_pad(notes: list[Note], total_samples: int, sr: int,
                     bpm: float) -> np.ndarray:
    """Render pad notes using cached wavetables — much faster than render_pad."""
    _get_cached_wt()
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue
        freq = midi_to_hz(note.pitch)
        tone = _fast_render_pad_note(freq, dur_samp, sr).astype(np.float64)
        tone *= note.velocity / 127.0
        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    # Soft-limit overlapping chord notes to prevent clipping
    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = np.tanh(out / peak * 1.5) / np.tanh(1.5)

    return out.astype(np.float32)


def _fast_render_melody(notes: list[Note], total_samples: int, sr: int,
                        bpm: float, timbre: str = "pluck") -> np.ndarray:
    """Like render_melody but with cached wavetables — 10-50x faster."""
    # Pre-warm cache
    _get_cached_wt()

    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)

        if timbre == "pluck":
            tone = _fast_render_pluck(freq, dur_samp, sr).astype(np.float64)
        elif timbre == "lead":
            tone = _fast_render_lead(freq, dur_samp, sr).astype(np.float64)
        else:
            from engine.synthesis.oscillators import render_sine
            sine, _ = render_sine(freq, dur_samp, sr)
            tone = sine.astype(np.float64)

        tone *= note.velocity / 127.0
        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    # Soft-limit overlapping notes to prevent clipping
    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = np.tanh(out / peak * 1.5) / np.tanh(1.5)

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Equal-power pan law (mono -> stereo)
# ---------------------------------------------------------------------------

def _apply_pan(audio: np.ndarray, pan: float) -> np.ndarray:
    """Pan a mono signal to stereo using equal-power pan law.

    pan: -1.0 (left) to 1.0 (right), 0.0 = center.
    Returns shape (2, N).
    """
    if audio.ndim == 2:
        # Already stereo — apply pan as balance
        angle = (pan + 1.0) / 2.0 * (np.pi / 2.0)
        left_gain = np.cos(angle)
        right_gain = np.sin(angle)
        out = np.zeros_like(audio)
        out[0] = audio[0] * left_gain
        out[1] = audio[1] * right_gain
        return out

    angle = (pan + 1.0) / 2.0 * (np.pi / 2.0)
    left_gain = np.cos(angle)
    right_gain = np.sin(angle)
    stereo = np.zeros((2, len(audio)), dtype=audio.dtype)
    stereo[0] = audio * left_gain
    stereo[1] = audio * right_gain
    return stereo


# ---------------------------------------------------------------------------
# Noise / FX synthesis
# ---------------------------------------------------------------------------

def _render_noise_sweep(notes: list[Note], total_samples: int, sr: int,
                        bpm: float) -> np.ndarray:
    """Render filtered white noise sweep — used for risers and atmosphere.

    Each note defines a sweep region. Filter sweeps from ~200 Hz to ~8000 Hz
    over the note duration with amplitude fade-in.
    """
    from scipy.signal import butter, sosfilt

    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm
    rng = np.random.RandomState(0)

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue
        end = min(start + dur_samp, total_samples)
        n = end - start

        # White noise
        noise = rng.randn(n).astype(np.float64) * 0.3

        # Divide into chunks and apply progressively opening LP filter
        chunk_size = max(sr // 4, 1024)  # ~250ms chunks
        n_chunks = (n + chunk_size - 1) // chunk_size

        for ci in range(n_chunks):
            cs = ci * chunk_size
            ce = min(cs + chunk_size, n)
            progress = ci / max(n_chunks - 1, 1)
            # Sweep cutoff from 200 Hz -> 8000 Hz
            cutoff = 200.0 + 7800.0 * progress ** 2
            cutoff = min(cutoff, sr * 0.45)
            sos = butter(2, cutoff / (sr / 2), btype='low', output='sos')
            noise[cs:ce] = sosfilt(sos, noise[cs:ce])

        # Amplitude envelope: fade in over full duration
        env = np.linspace(0, 1, n, dtype=np.float64) ** 1.5
        noise *= env * (note.velocity / 127.0)

        out[start:end] += noise[:end - start]

    return out.astype(np.float32)


def _fast_render_pluck_arp(notes: list[Note], total_samples: int, sr: int,
                           bpm: float) -> np.ndarray:
    """Render pluck arp notes — shorter decay, brighter attack for arp context."""
    _get_cached_wt()
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = min(int(0.15 * sr), int(note.duration * beats_to_sec * sr))  # short decay
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        tone = _fast_render_pluck(freq, dur_samp, sr,
                                  brightness=0.6, decay_ms=150.0).astype(np.float64)
        tone *= note.velocity / 127.0
        end = min(start + dur_samp, total_samples)
        out[start:end] += tone[:end - start]

    return out.astype(np.float32)


def _fast_render_bell(notes: list[Note], total_samples: int,
                      sr: int, bpm: float) -> np.ndarray:
    """FM bell / vibraphone: carrier:modulator 1:3.5 with decaying mod index.

    Bright attack via high mod index (3.0) decaying to low (0.3).
    Long decay tail (800ms) with slight vibrato (5 Hz, 3 cents) for warmth.
    """
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        # Allow decay tail beyond note duration (800ms)
        tail_samp = int(0.8 * sr)
        render_samp = min(dur_samp + tail_samp, total_samples - start)
        if start >= total_samples or render_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        t = np.arange(render_samp, dtype=np.float64) / sr

        # FM synthesis: carrier * sin(2pi * fc * t + I(t) * sin(2pi * fm * t))
        fc = freq
        fm = freq * 3.5  # 1:3.5 ratio — bell-like inharmonic partials
        # Mod index envelope: 3.0 → 0.3 (exponential decay over ~200ms)
        mod_decay = max(1, int(0.2 * sr))
        idx_env = np.full(render_samp, 0.3, dtype=np.float64)
        n_decay = min(mod_decay, render_samp)
        idx_env[:n_decay] = 0.3 + 2.7 * np.exp(
            -6.0 * np.arange(n_decay, dtype=np.float64) / mod_decay)

        # Vibrato: 5 Hz, 3 cents depth, delayed onset (100ms)
        vib_onset = int(0.1 * sr)
        vib = np.zeros(render_samp, dtype=np.float64)
        if render_samp > vib_onset:
            vib_t = np.arange(render_samp - vib_onset, dtype=np.float64) / sr
            vib_depth = 3.0 / 1200.0  # 3 cents in octave fraction
            vib[vib_onset:] = vib_depth * np.sin(2.0 * np.pi * 5.0 * vib_t)

        # Carrier with vibrato + FM modulation
        carrier_phase = 2.0 * np.pi * fc * (1.0 + vib) * t
        mod_signal = idx_env * np.sin(2.0 * np.pi * fm * t)
        audio = np.sin(carrier_phase + mod_signal)

        # Amplitude envelope: instant attack, long decay (800ms)
        att = max(1, int(0.002 * sr))
        decay_samp_env = max(1, int(0.8 * sr))
        env = np.zeros(render_samp, dtype=np.float64)
        env[:att] = np.linspace(0, 1, att)
        if render_samp > att:
            env[att:] = np.exp(
                -3.0 * np.arange(render_samp - att, dtype=np.float64)
                / decay_samp_env)
        # Gentle release at very end
        rel = min(int(0.05 * sr), render_samp)
        if rel > 0 and render_samp > rel:
            env[-rel:] *= np.linspace(1, 0, rel)

        audio *= env * (note.velocity / 127.0)
        end = min(start + render_samp, total_samples)
        out[start:end] += audio[:end - start]

    # Soft-limit
    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = np.tanh(out / peak * 1.5) / np.tanh(1.5)

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# High-quality per-note renderer using patches.py (full render path)
# ---------------------------------------------------------------------------

def _hq_render_notes(
    notes: list[Note], total_samples: int, sr: int, bpm: float,
    patch_fn, stereo: bool = False,
) -> np.ndarray:
    """Render notes using a patches.py function for full-quality output.

    *patch_fn* is called as ``patch_fn(freq, dur_samp, sr)`` and returns
    mono or stereo audio.  Used for ``fast=False`` full renders.
    """
    out = np.zeros(total_samples, dtype=np.float64)
    beats_to_sec = 60.0 / bpm

    for note in notes:
        start = int(note.start * beats_to_sec * sr)
        dur_samp = int(note.duration * beats_to_sec * sr)
        if start >= total_samples or dur_samp <= 0:
            continue

        freq = midi_to_hz(note.pitch)
        audio = patch_fn(freq, dur_samp, sr)

        # Handle stereo patches — mix to mono for the track buffer
        if hasattr(audio, 'ndim') and audio.ndim == 2:
            audio = (audio[0].astype(np.float64) + audio[1].astype(np.float64)) * 0.5

        audio = audio.astype(np.float64) * (note.velocity / 127.0)
        end = min(start + dur_samp, total_samples)
        out[start:end] += audio[:end - start]

    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = np.tanh(out / peak * 1.5) / np.tanh(1.5)

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Patch registry — single source of truth for patch dispatch
# ---------------------------------------------------------------------------

_REGISTRY = PatchRegistry()


def _register_patches() -> None:
    """Populate the global patch registry with all known patches."""
    # -- Bass patches --
    _REGISTRY.register(PatchEntry(
        name="reese", track_type="bass",
        fast_fn=_fast_render_reese,
        hq_fn=lambda notes, total_samples, sr, bpm: _render_bass_with_sub(
            notes, total_samples, sr, bpm,
            render_reese_hq, sub_level=0.5, mid_level=0.5),
        tags=frozenset({"sub", "detuned"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="wobble", track_type="bass",
        fast_fn=_fast_render_wobble,
        tags=frozenset({"sub", "modulated"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="growl", track_type="bass",
        fast_fn=_fast_render_growl,
        tags=frozenset({"sub", "formant"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="screech", track_type="bass",
        fast_fn=_fast_render_screech,
        tags=frozenset({"sub", "fm"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="talking_bass", track_type="bass",
        fast_fn=_fast_render_talking_bass,
        tags=frozenset({"sub", "formant"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="proghouse_bass", track_type="bass",
        hq_fn=lambda notes, total_samples, sr, bpm: _hq_render_notes(
            notes, total_samples, sr, bpm, render_proghouse_bass),
        tags=frozenset({"sub", "progressive"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="deep_sub", track_type="bass",
        hq_fn=lambda notes, total_samples, sr, bpm: _hq_render_notes(
            notes, total_samples, sr, bpm, render_deep_sub),
        tags=frozenset({"sub", "clean"}),
    ))

    # -- Melody patches --
    _REGISTRY.register(PatchEntry(
        name="arp", track_type="melody",
        fast_fn=_fast_render_pluck_arp,
        tags=frozenset({"pluck", "rhythmic"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="mau5_pluck", track_type="melody",
        fast_fn=_fast_render_mau5_pluck,
        hq_fn=lambda notes, total_samples, sr, bpm: _hq_render_notes(
            notes, total_samples, sr, bpm, render_proghouse_pluck),
        tags=frozenset({"pluck", "resonant"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="strobe_lead", track_type="melody",
        fast_fn=_fast_render_strobe_lead,
        tags=frozenset({"lead", "supersaw"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="stab", track_type="melody",
        fast_fn=_fast_render_supersaw_stab,
        tags=frozenset({"chord", "punchy"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="pluck", track_type="melody",
        fast_fn=lambda notes, total_samples, sr, bpm: _fast_render_melody(
            notes, total_samples, sr, bpm, timbre="pluck"),
        hq_fn=lambda notes, total_samples, sr, bpm: _hq_render_notes(
            notes, total_samples, sr, bpm, render_pluck),
        tags=frozenset({"pluck"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="dark_lead", track_type="melody",
        fast_fn=lambda notes, total_samples, sr, bpm: _fast_render_melody(
            notes, total_samples, sr, bpm, timbre="lead"),
        hq_fn=lambda notes, total_samples, sr, bpm: _hq_render_notes(
            notes, total_samples, sr, bpm, render_dark_lead),
        tags=frozenset({"lead", "dark"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="lead", track_type="melody",
        fast_fn=lambda notes, total_samples, sr, bpm: _fast_render_melody(
            notes, total_samples, sr, bpm, timbre="lead"),
        tags=frozenset({"lead"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="bell", track_type="melody",
        fast_fn=_fast_render_bell,
        tags=frozenset({"bell", "fm", "ambient"}),
    ))

    # -- Pad patches --
    _REGISTRY.register(PatchEntry(
        name="supersaw", track_type="pad",
        fast_fn=_fast_render_supersaw_pad,
        hq_fn=lambda notes, total_samples, sr, bpm: _hq_render_notes(
            notes, total_samples, sr, bpm,
            lambda f, n, s: render_proghouse_pad(f, n, s)),
        stereo=True,
        tags=frozenset({"supersaw", "progressive"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="dark_pad", track_type="pad",
        fast_fn=_fast_render_pad,
        hq_fn=lambda notes, total_samples, sr, bpm: _hq_render_notes(
            notes, total_samples, sr, bpm, render_dark_pad),
        stereo=True,
        tags=frozenset({"warm", "dark"}),
    ))
    _REGISTRY.register(PatchEntry(
        name="minimal_pad", track_type="pad",
        hq_fn=lambda notes, total_samples, sr, bpm: _hq_render_notes(
            notes, total_samples, sr, bpm, render_minimal_pad),
        stereo=True,
        tags=frozenset({"minimal", "ambient"}),
    ))

    # -- FX patches --
    _REGISTRY.register(PatchEntry(
        name="noise_sweep", track_type="fx",
        fast_fn=_render_noise_sweep,
        tags=frozenset({"noise", "riser"}),
    ))


_register_patches()


def get_patch_registry() -> PatchRegistry:
    """Return the global patch registry."""
    return _REGISTRY


class ArrangementRenderer:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._synth_kit = None
        self._synth_kit_sr: int | None = None
        self._kit_cache: dict[str, tuple] = {}  # path -> (kit, sr)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def _get_kit(self, sr: int, kit_path: str | None = None):
        """Get sample-based kit from *kit_path* (or default), fall back to synthesis."""
        sample_dir = Path(kit_path) if kit_path else SAMPLE_DIR
        cache_key = str(sample_dir)

        if sample_dir.exists():
            cached = self._kit_cache.get(cache_key)
            if cached is not None and cached[1] == sr:
                return cached[0]
            try:
                kit = create_sample_kit(sample_dir, sr)
                self._kit_cache[cache_key] = (kit, sr)
                log.info("Using sample-based drum kit from %s", sample_dir)
                return kit
            except Exception as e:
                log.warning("Failed to load sample kit from %s, falling back to synthesis: %s", sample_dir, e)
                return self._get_synth_kit(sr)
        return self._get_synth_kit(sr)

    def _get_synth_kit(self, sr: int):
        if self._synth_kit is None or self._synth_kit_sr != sr:
            self._synth_kit = create_heavy_kit(sr)
            self._synth_kit_sr = sr
        return self._synth_kit

    # -- Per-track effects -----------------------------------------------------

    def _fx_drums(self, audio: np.ndarray, sr: int, bpm: float) -> np.ndarray:
        """Subtle room verb on drums, keep mostly dry and punchy."""
        reverb = PlateReverb(sr, decay=0.4, damping=0.7, pre_delay_ms=5.0,
                             mix=0.12, room_size=0.4)
        return reverb.process_stereo(audio)

    def _fx_bass(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """808 bass: keep mono below 100 Hz, slight saturation via chain."""
        # Make stereo first (center-panned)
        if audio.ndim == 1:
            stereo = np.stack([audio, audio])
        else:
            stereo = audio
        # Collapse sub frequencies to mono for clean low-end
        stereo = mono_below(stereo.astype(np.float32), sr, freq=100.0)
        return stereo

    def _fx_melody(self, audio: np.ndarray, sr: int, bpm: float) -> np.ndarray:
        """Melody: plate reverb + tempo-synced stereo delay for depth."""
        reverb = PlateReverb(sr, decay=1.2, damping=0.5, pre_delay_ms=15.0,
                             mix=0.22, room_size=0.7)
        wet = reverb.process_stereo(audio)  # -> (2, N)

        delay = StereoDelay.from_bpm(sr, bpm, division_l="1/4", division_r="3/8",
                                     feedback=0.3, filter_cutoff=3500.0, mix=0.18,
                                     ping_pong=True)
        # Delay expects mono input
        mono = audio if audio.ndim == 1 else np.mean(audio, axis=0)
        delayed = delay.process(mono.astype(np.float32))  # -> (2, N)

        # Combine reverb + delay
        n = min(wet.shape[1], delayed.shape[1])
        out = np.zeros((2, max(wet.shape[1], delayed.shape[1])), dtype=np.float64)
        out[:, :wet.shape[1]] += wet.astype(np.float64)
        out[:, :delayed.shape[1]] += delayed.astype(np.float64) * 0.5
        return out.astype(np.float32)

    def _fx_pad(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Pad: chorus for width + long reverb + stereo widener."""
        mono = audio if audio.ndim == 1 else np.mean(audio, axis=0)
        # Chorus adds stereo width
        chorus = Chorus(sr, num_voices=4, rate_hz=0.5, depth_ms=4.0,
                        delay_ms=8.0, mix=0.45)
        stereo = chorus.process(mono.astype(np.float32))  # -> (2, N)

        # Long reverb for atmosphere
        reverb = PlateReverb(sr, decay=2.5, damping=0.4, pre_delay_ms=25.0,
                             mix=0.35, room_size=1.0)
        stereo = reverb.process_stereo(stereo)

        # Widen the stereo image
        widener = StereoWidener(sr, width=1.4, haas_delay_ms=0.3)
        stereo = widener.process(stereo.astype(np.float32))
        return stereo

    def _fx_ambient_melody(self, audio: np.ndarray, sr: int, bpm: float) -> np.ndarray:
        """Ambient melody: longer reverb + wider stereo delay for ethereal depth."""
        reverb = PlateReverb(sr, decay=2.0, damping=0.35, pre_delay_ms=25.0,
                             mix=0.35, room_size=0.9)
        wet = reverb.process_stereo(audio)

        delay = StereoDelay.from_bpm(sr, bpm, division_l="3/8", division_r="1/2",
                                     feedback=0.35, filter_cutoff=3000.0, mix=0.25,
                                     ping_pong=True)
        mono = audio if audio.ndim == 1 else np.mean(audio, axis=0)
        delayed = delay.process(mono.astype(np.float32))

        n = min(wet.shape[1], delayed.shape[1])
        out = np.zeros((2, max(wet.shape[1], delayed.shape[1])), dtype=np.float64)
        out[:, :wet.shape[1]] += wet.astype(np.float64)
        out[:, :delayed.shape[1]] += delayed.astype(np.float64) * 0.6

        # Extra width for ambient feel
        widener = StereoWidener(sr, width=1.3, haas_delay_ms=0.4)
        return widener.process(out.astype(np.float32))

    def _fx_pluck_arp(self, audio: np.ndarray, sr: int, bpm: float) -> np.ndarray:
        """Pluck arp: bright reverb + ping-pong delay — signature Deadmau5 sound."""
        reverb = PlateReverb(sr, decay=1.5, damping=0.35, pre_delay_ms=10.0,
                             mix=0.30, room_size=0.8)
        wet = reverb.process_stereo(audio)

        delay = StereoDelay.from_bpm(sr, bpm, division_l="1/8", division_r="3/16",
                                     feedback=0.4, filter_cutoff=5000.0, mix=0.25,
                                     ping_pong=True)
        mono = audio if audio.ndim == 1 else np.mean(audio, axis=0)
        delayed = delay.process(mono.astype(np.float32))

        n = min(wet.shape[1], delayed.shape[1])
        out = np.zeros((2, max(wet.shape[1], delayed.shape[1])), dtype=np.float64)
        out[:, :wet.shape[1]] += wet.astype(np.float64)
        out[:, :delayed.shape[1]] += delayed.astype(np.float64) * 0.6
        return out.astype(np.float32)

    def _fx_noise(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Noise/FX: wide stereo reverb for atmosphere."""
        reverb = PlateReverb(sr, decay=2.0, damping=0.3, pre_delay_ms=20.0,
                             mix=0.5, room_size=1.0)
        widener = StereoWidener(sr, width=1.6, haas_delay_ms=0.5)
        stereo = reverb.process_stereo(audio)
        return widener.process(stereo.astype(np.float32))

    def _apply_track_fx(self, audio: np.ndarray, track_type: str, sr: int,
                        bpm: float, pan: float, fast: bool = False,
                        patch: str = "") -> np.ndarray:
        """Apply per-track effects and panning. Returns stereo (2, N)."""
        if fast:
            # Minimal processing for fast preview — just pan to stereo
            return _apply_pan(audio.astype(np.float64), pan).astype(np.float32)

        # Apply type-specific effects
        if track_type == "drums":
            processed = self._fx_drums(audio, sr, bpm)
        elif track_type == "bass":
            processed = self._fx_bass(audio, sr)
        elif track_type == "melody":
            if patch == "arp":
                processed = self._fx_pluck_arp(audio, sr, bpm)
            elif patch == "mau5_pluck":
                processed = self._fx_pluck_arp(audio, sr, bpm)
            elif patch == "bell":
                processed = self._fx_ambient_melody(audio, sr, bpm)
            elif patch == "stab":
                # Stabs: short reverb + subtle delay for space
                processed = self._fx_melody(audio, sr, bpm)
            else:
                processed = self._fx_melody(audio, sr, bpm)
        elif track_type == "pad":
            processed = self._fx_pad(audio, sr)
        elif track_type == "fx":
            processed = self._fx_noise(audio, sr)
        else:
            processed = audio

        # Apply pan
        return _apply_pan(processed.astype(np.float64), pan).astype(np.float32)

    # -- Master processing -----------------------------------------------------

    def _master_process(self, stereo: np.ndarray, sr: int) -> np.ndarray:
        """Master bus: mono-below, compression, limiting."""
        # Mono-collapse sub frequencies
        stereo = mono_below(stereo.astype(np.float32), sr, freq=80.0)

        # Master chain via pedalboard: HP 30 Hz + bus comp + limiter
        chain = master_chain(sr)
        buf = AudioBuffer(data=stereo.astype(np.float32), sample_rate=sr)
        processed = chain.process(buf)
        return processed.data

    # -- Kick extraction for sidechain -----------------------------------------

    def _extract_kick_audio(self, notes: list[Note], total_samples: int,
                            sr: int, bpm: float,
                            kit_path: str | None = None) -> np.ndarray:
        """Render only kick notes (pitch 35/36) for sidechain trigger."""
        kick_notes = [n for n in notes if n.pitch in (35, 36)]
        if not kick_notes:
            return np.zeros(total_samples, dtype=np.float32)
        kit = self._get_kit(sr, kit_path)
        return kit.render_pattern(kick_notes, total_samples, bpm)

    # -- Public API ------------------------------------------------------------

    async def render_section(self, recipe: Recipe, section_id: str) -> RenderResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._pool, self._render_section_sync, recipe, section_id
        )

    async def render_full(self, recipe: Recipe) -> RenderResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._pool, self._render_full_sync, recipe
        )

    async def render_pattern_preview(self, recipe: Recipe, section_id: str,
                                     track_id: str) -> RenderResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._pool, self._render_pattern_sync, recipe, section_id, track_id
        )

    # -- Single pattern preview (instant, no effects) --------------------------

    def _render_pattern_sync(self, recipe: Recipe, section_id: str,
                             track_id: str) -> RenderResult:
        render_id = uuid.uuid4().hex[:12]
        g = recipe.globals
        sr = g.sample_rate
        bpm = g.bpm
        bpb = 4

        section = next((s for s in recipe.sections if s.id == section_id), None)
        if section is None:
            raise ValueError(f"Section not found: {section_id}")

        track = next((t for t in recipe.tracks if t.id == track_id), None)
        if track is None:
            raise ValueError(f"Track not found: {track_id}")

        algo = section.patterns.get(track_id)
        if algo is None:
            raise ValueError(f"No pattern for track {track_id} in section {section_id}")

        # Render at most 4 bars for a quick preview
        preview_bars = min(section.bars, 4)
        total_beats = preview_bars * bpb
        total_samples = int(total_beats * 60.0 / bpm * sr)

        notes = generate_pattern(algo, preview_bars, bpm, bpb, global_seed=g.seed)
        effective_patch = algo.params.get("patch_override") or track.patch
        sp = algo.params.get("sample_path")
        srn = int(algo.params.get("sample_root_note", 60))
        if not notes:
            # Render silence
            audio = np.zeros(total_samples, dtype=np.float32)
        else:
            audio = self._render_track_audio(track.type, effective_patch, notes,
                                             total_samples, sr, bpm, fast=True,
                                             sample_path=sp, sample_root_note=srn,
                                             kit_path=g.drum_kit)
            if audio is None:
                audio = np.zeros(total_samples, dtype=np.float32)

        # Normalize track level before gain staging
        audio = _normalize_track(audio)

        # Apply per-section filter sweep
        cutoff = algo.params.get("cutoff")
        if cutoff:
            audio = _apply_cutoff(audio, cutoff, sr)

        # Apply gain only, no effects
        gain = 10 ** (track.gain_db / 20.0)
        audio = audio * gain

        # Normalize
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio * (0.9 / peak)

        # Write mono WAV
        file_name = f"recipe_{render_id}.wav"
        file_path = OUTPUT_DIR / file_name
        sf.write(str(file_path), audio.astype(np.float32), sr)

        duration_sec = total_samples / sr
        peak_db = float(20 * np.log10(np.max(np.abs(audio)) + 1e-10))
        return RenderResult(render_id, file_path, duration_sec, peak_db)

    # -- Section render (fast preview with effects) ----------------------------

    def _render_section_sync(self, recipe: Recipe, section_id: str) -> RenderResult:
        render_id = uuid.uuid4().hex[:12]
        g = recipe.globals
        sr = g.sample_rate
        bpm = g.bpm
        bpb = 4

        section = None
        for s in recipe.sections:
            if s.id == section_id:
                section = s
                break
        if section is None:
            raise ValueError(f"Section not found: {section_id}")

        total_beats = section.bars * bpb
        total_samples = int(total_beats * 60.0 / bpm * sr)

        track_map = {t.id: t for t in recipe.tracks}
        solo_tracks = {t.id for t in recipe.tracks if t.solo}

        # First pass: render raw audio + collect kick notes for sidechain
        raw_tracks: dict[str, np.ndarray] = {}
        kick_audio = np.zeros(total_samples, dtype=np.float32)

        for track_id, algo in section.patterns.items():
            track = track_map.get(track_id)
            if track is None or track.mute:
                continue
            if solo_tracks and track_id not in solo_tracks:
                continue

            notes = generate_pattern(algo, section.bars, bpm, bpb,
                                        global_seed=g.seed)
            if not notes:
                continue

            effective_patch = algo.params.get("patch_override") or track.patch
            sp = algo.params.get("sample_path")
            srn = int(algo.params.get("sample_root_note", 60))
            audio = self._render_track_audio(track.type, effective_patch, notes,
                                             total_samples, sr, bpm, fast=True,
                                             sample_path=sp, sample_root_note=srn,
                                             kit_path=g.drum_kit)
            if audio is None:
                continue

            # Collect kick for sidechain
            if track.type == "drums":
                kick_audio += self._extract_kick_audio(notes, total_samples, sr, bpm,
                                                       kit_path=g.drum_kit)

            raw_tracks[track_id] = _normalize_track(audio)

            # Apply per-section filter sweep
            cutoff = algo.params.get("cutoff")
            if cutoff:
                raw_tracks[track_id] = _apply_cutoff(raw_tracks[track_id], cutoff, sr)

        # Second pass: apply effects, sidechain, gain, pan, mix to stereo
        mix = np.zeros((2, total_samples), dtype=np.float64)

        for track_id, audio in raw_tracks.items():
            track = track_map[track_id]
            gain = 10 ** (track.gain_db / 20.0)
            audio = audio * gain

            # Sidechain compress bass, pad, melody against kick (Deadmau5 pumping)
            if track.type in ("bass", "pad", "melody") and np.max(np.abs(kick_audio)) > 0.01:
                sc_ratio = 3.0 if track.type == "bass" else 2.0
                audio = _sidechain_compress(audio, kick_audio,
                                            threshold=0.5, ratio=sc_ratio,
                                            attack_samples=int(sr * 0.001),
                                            release_samples=int(sr * 0.15))

            # Apply per-track FX + pan (fast mode: just panning, no spatial)
            stereo = self._apply_track_fx(audio, track.type, sr, bpm,
                                          track.pan, fast=True, patch=track.patch)

            # Ensure correct length
            n = min(stereo.shape[1] if stereo.ndim == 2 else len(stereo), total_samples)
            if stereo.ndim == 2:
                mix[:, :n] += stereo[:, :n].astype(np.float64)
            else:
                mix[0, :n] += stereo[:n].astype(np.float64)
                mix[1, :n] += stereo[:n].astype(np.float64)

        # Normalize
        peak = np.max(np.abs(mix))
        if peak > 0:
            mix = mix * (0.9 / peak)

        # Write stereo WAV
        file_name = f"recipe_{render_id}.wav"
        file_path = OUTPUT_DIR / file_name
        # soundfile expects (N, channels) for writing
        sf.write(str(file_path), mix.astype(np.float32).T, sr)

        duration_sec = total_samples / sr
        peak_db = float(20 * np.log10(np.max(np.abs(mix)) + 1e-10))
        return RenderResult(render_id, file_path, duration_sec, peak_db)

    # -- Full arrangement render (with effects + master) -----------------------

    def _render_full_sync(self, recipe: Recipe) -> RenderResult:
        render_id = uuid.uuid4().hex[:12]
        g = recipe.globals
        sr = g.sample_rate
        bpm = g.bpm
        bpb = 4

        config = EngineConfig(sample_rate=sr, bpm=bpm)

        # Build Arrangement from recipe sections
        arrangement = Arrangement(config)
        for rs in recipe.sections:
            st = (SectionType(rs.section_type)
                  if rs.section_type in SectionType.__members__.values()
                  else SectionType.DROP)
            sec = Section(
                name=rs.id,
                section_type=st,
                bars=rs.bars,
                intensity=rs.intensity,
                tempo_mult=rs.tempo_mult,
            )
            trans = None
            if rs.transition:
                trans = Transition(
                    transition_type=rs.transition.type,
                    duration_beats=rs.transition.duration_beats,
                )
            arrangement.add_section(sec, trans)

        timeline = arrangement.get_timeline()
        section_map = {entry["name"]: entry for entry in timeline}
        total_samples = arrangement.total_samples

        track_map = {t.id: t for t in recipe.tracks}
        solo_tracks = {t.id for t in recipe.tracks if t.solo}

        # Generate patterns per section per track
        track_section_patterns: dict[str, dict[str, list[Note]]] = {}
        for rs in recipe.sections:
            for track_id, algo in rs.patterns.items():
                if track_id not in track_section_patterns:
                    track_section_patterns[track_id] = {}
                notes = generate_pattern(algo, rs.bars, bpm, bpb,
                                            global_seed=g.seed)
                track_section_patterns[track_id][rs.id] = notes

        # Render raw track audio
        raw_tracks: dict[str, np.ndarray] = {}
        kick_audio = np.zeros(total_samples, dtype=np.float32)

        for track_id, section_patterns in track_section_patterns.items():
            track = track_map.get(track_id)
            if track is None or track.mute:
                continue
            if solo_tracks and track_id not in solo_tracks:
                continue

            # Check if any section overrides this track's patch or uses samples
            overrides = {}
            sample_overrides: dict[str, tuple[str, int]] = {}
            for rs in recipe.sections:
                algo = rs.patterns.get(track_id)
                if algo:
                    po = algo.params.get("patch_override")
                    if po and po != track.patch:
                        overrides[rs.id] = po
                    sp = algo.params.get("sample_path")
                    if sp:
                        srn = int(algo.params.get("sample_root_note", 60))
                        sample_overrides[rs.id] = (sp, srn)

            if overrides or sample_overrides:
                # Per-section render with varying patches / sample sources
                audio = np.zeros(total_samples, dtype=np.float32)
                for sec_name, notes in section_patterns.items():
                    entry = section_map.get(sec_name)
                    if entry is None or not notes:
                        continue
                    s, e = entry["start_sample"], entry["end_sample"]
                    sec_samples = e - s
                    eff_patch = overrides.get(sec_name, track.patch)
                    sec_sp, sec_srn = sample_overrides.get(sec_name, (None, 60))
                    render_fn = self._make_section_render_fn(
                        track.type, eff_patch, sr, full_mode=True,
                        sample_path=sec_sp, sample_root_note=sec_srn,
                        kit_path=g.drum_kit)
                    sec_audio = render_fn(notes, sec_samples, bpm)
                    if sec_audio is not None:
                        n = min(len(sec_audio), sec_samples)
                        audio[s:s + n] += sec_audio[:n]
            else:
                render_fn = self._make_section_render_fn(track.type, track.patch,
                                                         sr, full_mode=True,
                                                         kit_path=g.drum_kit)
                audio = render_for_sections(section_map, section_patterns,
                                            render_fn, total_samples, bpm)
            raw_tracks[track_id] = _normalize_track(audio)

            # Apply per-section filter sweeps
            for rs in recipe.sections:
                algo = rs.patterns.get(track_id)
                if algo and algo.params.get("cutoff"):
                    entry = section_map.get(rs.id)
                    if entry:
                        s, e = entry["start_sample"], entry["end_sample"]
                        raw_tracks[track_id][s:e] = _apply_cutoff(
                            raw_tracks[track_id][s:e], algo.params["cutoff"], sr
                        )

            # Extract kick for sidechain
            if track.type == "drums":
                for sec_name, notes in section_patterns.items():
                    kick_notes = [n for n in notes if n.pitch in (35, 36)]
                    if not kick_notes:
                        continue
                    entry = section_map.get(sec_name)
                    if entry is None:
                        continue
                    kit = self._get_kit(sr, g.drum_kit)
                    sec_samples = entry["end_sample"] - entry["start_sample"]
                    s = entry["start_sample"]
                    k = kit.render_pattern(kick_notes, sec_samples, bpm)
                    e = min(s + len(k), total_samples)
                    kick_audio[s:e] += k[:e - s]

        # Apply effects, sidechain, gain, pan — mix to stereo
        mix = np.zeros((2, total_samples), dtype=np.float64)

        for track_id, audio in raw_tracks.items():
            track = track_map[track_id]
            gain = 10 ** (track.gain_db / 20.0)
            audio = audio * gain

            # Sidechain compress bass, pad, melody against kick (Deadmau5 pumping)
            if track.type in ("bass", "pad", "melody") and np.max(np.abs(kick_audio)) > 0.01:
                sc_ratio = 3.0 if track.type == "bass" else 2.0
                audio = _sidechain_compress(audio, kick_audio,
                                            threshold=0.5, ratio=sc_ratio,
                                            attack_samples=int(sr * 0.001),
                                            release_samples=int(sr * 0.15))

            # Full effects processing (spatial, reverb, delay, etc.)
            stereo = self._apply_track_fx(audio, track.type, sr, bpm,
                                          track.pan, fast=False, patch=track.patch)

            n = min(stereo.shape[1] if stereo.ndim == 2 else len(stereo), total_samples)
            if stereo.ndim == 2:
                mix[:, :n] += stereo[:, :n].astype(np.float64)
            else:
                mix[0, :n] += stereo[:n].astype(np.float64)
                mix[1, :n] += stereo[:n].astype(np.float64)

        # Render transitions
        for i, rs in enumerate(recipe.sections):
            if rs.transition and i > 0:
                sec_entry = section_map.get(rs.id)
                if sec_entry is None:
                    continue
                start_sample = sec_entry["start_sample"]
                if rs.transition.type == "riser":
                    riser = render_riser(rs.transition.duration_beats, config)
                    riser_samples = len(riser)
                    riser_start = max(0, start_sample - riser_samples)
                    end = min(riser_start + riser_samples, total_samples)
                    # Pan riser wide
                    riser_stereo = np.stack([
                        riser[:end - riser_start] * 0.3,
                        riser[:end - riser_start] * 0.3,
                    ])
                    mix[:, riser_start:end] += riser_stereo.astype(np.float64)
                elif rs.transition.type == "pitch_riser":
                    pr = render_pitch_riser(rs.transition.duration_beats, config)
                    pr_samples = len(pr)
                    pr_start = max(0, start_sample - pr_samples)
                    end = min(pr_start + pr_samples, total_samples)
                    pr_stereo = pr[:end - pr_start].astype(np.float64) * 0.3
                    mix[0, pr_start:end] += pr_stereo
                    mix[1, pr_start:end] += pr_stereo
                elif rs.transition.type == "impact":
                    impact = render_impact(config)
                    end = min(start_sample + len(impact), total_samples)
                    if start_sample < total_samples:
                        chunk = impact[:end - start_sample].astype(np.float64) * 0.4
                        mix[0, start_sample:end] += chunk
                        mix[1, start_sample:end] += chunk
                elif rs.transition.type == "downlifter":
                    dl = render_downlifter(rs.transition.duration_beats, config)
                    end = min(start_sample + len(dl), total_samples)
                    if start_sample < total_samples:
                        dl_chunk = dl[:end - start_sample].astype(np.float64) * 0.35
                        mix[0, start_sample:end] += dl_chunk
                        mix[1, start_sample:end] += dl_chunk

        # Master processing
        try:
            mix = self._master_process(mix, sr).astype(np.float64)
        except Exception as e:
            log.warning("Master processing failed, using raw mix: %s", e)
            # Fallback: just normalize
            peak = np.max(np.abs(mix))
            if peak > 0:
                mix = mix * (0.9 / peak)

        # Final normalize to -1 dB
        peak = np.max(np.abs(mix))
        if peak > 0:
            target = 10 ** (-1.0 / 20.0)  # -1 dB
            mix = mix * (target / peak)

        file_name = f"recipe_{render_id}.wav"
        file_path = OUTPUT_DIR / file_name
        sf.write(str(file_path), mix.astype(np.float32).T, sr)

        duration_sec = total_samples / sr
        peak_db = float(20 * np.log10(np.max(np.abs(mix)) + 1e-10))
        return RenderResult(render_id, file_path, duration_sec, peak_db)

    # -- Track audio rendering (raw, no FX) ------------------------------------

    def _render_track_audio(
        self, track_type: str, patch: str, notes: list[Note],
        total_samples: int, sr: int, bpm: float, fast: bool = True,
        sample_path: str | None = None, sample_root_note: int = 60,
        kit_path: str | None = None,
    ) -> np.ndarray | None:
        if sample_path:
            return _render_sample_track(sample_path, sample_root_note, notes,
                                        total_samples, sr, bpm)
        if track_type == "drums":
            kit = self._get_kit(sr, kit_path)
            return kit.render_pattern(notes, total_samples, bpm)

        # Registry lookup
        entry = _REGISTRY.get(track_type, patch)
        if entry is not None:
            fn = entry.get_render_fn(fast)
            if fn is not None:
                return fn(notes, total_samples, sr, bpm)

        # Fallback for patches not in registry (trap808 presets, default pad)
        if track_type == "bass":
            if patch == "sub_heavy":
                return preset_sub_heavy(sr).render_pattern(notes, total_samples, bpm)
            return preset_dark_trap(sr).render_pattern(notes, total_samples, bpm)
        elif track_type == "melody":
            # Unknown melody patch — use fast melody with pluck timbre
            timbre = patch if patch in ("pluck", "lead", "sine") else "pluck"
            return _fast_render_melody(notes, total_samples, sr, bpm, timbre=timbre)
        elif track_type == "pad":
            # Default pad
            if not fast:
                return _hq_render_notes(notes, total_samples, sr, bpm, render_dark_pad)
            return _fast_render_pad(notes, total_samples, sr, bpm)
        elif track_type == "fx":
            return _render_noise_sweep(notes, total_samples, sr, bpm)
        return None

    def _make_section_render_fn(self, track_type: str, patch: str,
                                sr: int, full_mode: bool = False,
                                sample_path: str | None = None,
                                sample_root_note: int = 60,
                                kit_path: str | None = None):
        """Return render_fn(notes, num_samples, bpm) for render_for_sections."""
        if sample_path:
            def render_sample(notes, num_samples, bpm):
                return _render_sample_track(sample_path, sample_root_note,
                                            notes, num_samples, sr, bpm)
            return render_sample
        if track_type == "drums":
            kit = self._get_kit(sr, kit_path)
            def render_drums(notes, num_samples, bpm):
                return kit.render_pattern(notes, num_samples, bpm)
            return render_drums

        # Registry lookup
        entry = _REGISTRY.get(track_type, patch)
        if entry is not None:
            fn = entry.get_render_fn(fast=not full_mode)
            if fn is not None:
                def render_from_registry(notes, num_samples, bpm, _fn=fn):
                    return _fn(notes, num_samples, sr, bpm)
                return render_from_registry

        # Fallback for patches not in registry
        if track_type == "bass":
            if patch == "sub_heavy":
                bass_sh = preset_sub_heavy(sr)
                def render_sub_heavy(notes, num_samples, bpm):
                    return bass_sh.render_pattern(notes, num_samples, bpm)
                return render_sub_heavy
            bass = preset_dark_trap(sr)
            def render_bass(notes, num_samples, bpm):
                return bass.render_pattern(notes, num_samples, bpm)
            return render_bass
        elif track_type == "melody":
            timbre = patch if patch in ("pluck", "lead", "sine") else "pluck"
            def render_mel(notes, num_samples, bpm):
                return _fast_render_melody(notes, num_samples, sr, bpm, timbre=timbre)
            return render_mel
        elif track_type == "pad":
            if full_mode:
                def render_p_hq(notes, num_samples, bpm):
                    return _hq_render_notes(notes, num_samples, sr, bpm, render_dark_pad)
                return render_p_hq
            def render_p(notes, num_samples, bpm):
                return _fast_render_pad(notes, num_samples, sr, bpm)
            return render_p
        elif track_type == "fx":
            def render_fx(notes, num_samples, bpm):
                return _render_noise_sweep(notes, num_samples, sr, bpm)
            return render_fx
        def render_silence(notes, num_samples, bpm):
            return np.zeros(num_samples, dtype=np.float32)
        return render_silence

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
