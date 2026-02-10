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
    render_impact,
    render_riser,
)
from engine.core.config import EngineConfig
from engine.core.types import AudioBuffer, Note
from engine.effects.chain import EffectsChain, master_chain
from engine.effects.spatial import Chorus, PlateReverb, StereoDelay, StereoWidener
from engine.mixing.mixer import mono_below
from engine.synthesis.drums import create_heavy_kit, create_sample_kit
from engine.synthesis.oscillators import midi_to_hz, render_fm, render_sine
from engine.synthesis.trap808 import preset_dark_trap
from engine.synthesis.wavetable import WavetableOscillator, wt_basic, wt_warm

from music._render import render_for_sections, render_melody, render_pad

from server.recipe import Recipe, generate_pattern

log = logging.getLogger(__name__)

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
    threshold: float = 0.3,
    ratio: float = 6.0,
    attack_samples: int = 44,
    release_samples: int = 4410,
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

    # Gain reduction (vectorized)
    gain = np.ones_like(env)
    above = env > threshold
    gain[above] = (threshold + (env[above] - threshold) / ratio) / (env[above] + 1e-10)
    gain = np.clip(gain, 0.05, 1.0)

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


class ArrangementRenderer:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._kit = None
        self._kit_sr: int | None = None
        self._sample_kit = None
        self._sample_kit_sr: int | None = None
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def _get_kit(self, sr: int):
        """Get sample-based kit (preferred) or fall back to synthesis kit."""
        if SAMPLE_DIR.exists():
            if self._sample_kit is None or self._sample_kit_sr != sr:
                try:
                    self._sample_kit = create_sample_kit(SAMPLE_DIR, sr)
                    self._sample_kit_sr = sr
                    log.info("Using sample-based drum kit from %s", SAMPLE_DIR)
                except Exception as e:
                    log.warning("Failed to load sample kit, falling back to synthesis: %s", e)
                    return self._get_synth_kit(sr)
            return self._sample_kit
        return self._get_synth_kit(sr)

    def _get_synth_kit(self, sr: int):
        if self._kit is None or self._kit_sr != sr:
            self._kit = create_heavy_kit(sr)
            self._kit_sr = sr
        return self._kit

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
                            sr: int, bpm: float) -> np.ndarray:
        """Render only kick notes (pitch 35/36) for sidechain trigger."""
        kick_notes = [n for n in notes if n.pitch in (35, 36)]
        if not kick_notes:
            return np.zeros(total_samples, dtype=np.float32)
        kit = self._get_kit(sr)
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
        if not notes:
            # Render silence
            audio = np.zeros(total_samples, dtype=np.float32)
        else:
            audio = self._render_track_audio(track.type, track.patch, notes,
                                             total_samples, sr, bpm, fast=True)
            if audio is None:
                audio = np.zeros(total_samples, dtype=np.float32)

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

            audio = self._render_track_audio(track.type, track.patch, notes,
                                             total_samples, sr, bpm, fast=True)
            if audio is None:
                continue

            # Collect kick for sidechain
            if track.type == "drums":
                kick_audio += self._extract_kick_audio(notes, total_samples, sr, bpm)

            raw_tracks[track_id] = audio

        # Second pass: apply effects, sidechain, gain, pan, mix to stereo
        mix = np.zeros((2, total_samples), dtype=np.float64)

        for track_id, audio in raw_tracks.items():
            track = track_map[track_id]
            gain = 10 ** (track.gain_db / 20.0)
            audio = audio * gain

            # Sidechain compress bass, pad, melody against kick (Deadmau5 pumping)
            if track.type in ("bass", "pad", "melody") and np.max(np.abs(kick_audio)) > 0.01:
                sc_ratio = 8.0 if track.type == "bass" else 4.0
                audio = _sidechain_compress(audio, kick_audio,
                                            threshold=0.20, ratio=sc_ratio,
                                            attack_samples=int(sr * 0.001),
                                            release_samples=int(sr * 0.10))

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

            render_fn = self._make_section_render_fn(track.type, track.patch,
                                                     sr, full_mode=True)
            audio = render_for_sections(section_map, section_patterns,
                                        render_fn, total_samples, bpm)
            raw_tracks[track_id] = audio

            # Extract kick for sidechain
            if track.type == "drums":
                for sec_name, notes in section_patterns.items():
                    kick_notes = [n for n in notes if n.pitch in (35, 36)]
                    if not kick_notes:
                        continue
                    entry = section_map.get(sec_name)
                    if entry is None:
                        continue
                    kit = self._get_kit(sr)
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

            # Sidechain compress bass, pad, melody against kick (heavy Deadmau5 pump)
            if track.type in ("bass", "pad", "melody") and np.max(np.abs(kick_audio)) > 0.01:
                sc_ratio = 8.0 if track.type == "bass" else 4.0
                audio = _sidechain_compress(audio, kick_audio,
                                            threshold=0.20, ratio=sc_ratio,
                                            attack_samples=int(sr * 0.001),
                                            release_samples=int(sr * 0.10))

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
                elif rs.transition.type == "impact":
                    impact = render_impact(config)
                    end = min(start_sample + len(impact), total_samples)
                    if start_sample < total_samples:
                        chunk = impact[:end - start_sample].astype(np.float64) * 0.4
                        mix[0, start_sample:end] += chunk
                        mix[1, start_sample:end] += chunk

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
    ) -> np.ndarray | None:
        if track_type == "drums":
            kit = self._get_kit(sr)
            return kit.render_pattern(notes, total_samples, bpm)
        elif track_type == "bass":
            bass = preset_dark_trap(sr)
            return bass.render_pattern(notes, total_samples, bpm)
        elif track_type == "melody":
            if patch == "arp":
                return _fast_render_pluck_arp(notes, total_samples, sr, bpm)
            timbre = patch if patch in ("pluck", "lead", "sine") else "pluck"
            return _fast_render_melody(notes, total_samples, sr, bpm, timbre=timbre)
        elif track_type == "pad":
            # Use fast wavetable render for pads (cached WT, ~50x faster than render_pad)
            return _fast_render_pad(notes, total_samples, sr, bpm)
        elif track_type == "fx":
            return _render_noise_sweep(notes, total_samples, sr, bpm)
        return None

    def _make_section_render_fn(self, track_type: str, patch: str,
                                sr: int, full_mode: bool = False):
        """Return render_fn(notes, num_samples, bpm) for render_for_sections."""
        if track_type == "drums":
            kit = self._get_kit(sr)
            def render_drums(notes, num_samples, bpm):
                return kit.render_pattern(notes, num_samples, bpm)
            return render_drums
        elif track_type == "bass":
            bass = preset_dark_trap(sr)
            def render_bass(notes, num_samples, bpm):
                return bass.render_pattern(notes, num_samples, bpm)
            return render_bass
        elif track_type == "melody":
            if patch == "arp":
                def render_arp(notes, num_samples, bpm):
                    return _fast_render_pluck_arp(notes, num_samples, sr, bpm)
                return render_arp
            timbre = patch if patch in ("pluck", "lead", "sine") else "pluck"
            def render_mel(notes, num_samples, bpm):
                return _fast_render_melody(notes, num_samples, sr, bpm, timbre=timbre)
            return render_mel
        elif track_type == "pad":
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
