"""High-quality drum sample generator using the engine's synthesis primitives.

Pre-renders professional-sounding drum hits by layering multiple synthesis
stages, heavy processing (saturation, filtering, compression), and careful
gain staging.  The results are saved as 24-bit WAV files for use with
:class:`~engine.synthesis.sample_player.SampleDrumKit`.

Run as a CLI to generate a starter 808 kit::

    python -m engine.synthesis.sample_gen
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal

from engine.core.types import AudioArray
from engine.synthesis.oscillators import render_sine, render_white_noise, render_pink_noise
from engine.synthesis.envelope import apply_envelope
from engine.synthesis.waveshaping import tube_saturation, hard_clip, soft_clip


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_SR = 44100  # Render sample rate for all generated samples.


def _exp_decay(num_samples: int, decay_seconds: float, sample_rate: int = _SR) -> AudioArray:
    """Exponential decay from 1.0 to ~-60 dB."""
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)
    if decay_seconds <= 0:
        return np.zeros(num_samples, dtype=np.float32)
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    tau = decay_seconds / 6.9
    return np.exp(-t / tau).astype(np.float32)


def _linear_decay(num_samples: int) -> AudioArray:
    """Linear decay from 1.0 to 0.0."""
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)
    return np.linspace(1.0, 0.0, num_samples, dtype=np.float32)


def _highpass(audio: AudioArray, cutoff_hz: float, order: int = 2,
              sample_rate: int = _SR) -> AudioArray:
    nyq = sample_rate / 2.0
    norm = min(max(cutoff_hz / nyq, 1e-6), 1.0 - 1e-6)
    sos = scipy_signal.butter(order, norm, btype="high", output="sos")
    return scipy_signal.sosfilt(sos, audio).astype(np.float32)


def _lowpass(audio: AudioArray, cutoff_hz: float, order: int = 2,
             sample_rate: int = _SR) -> AudioArray:
    nyq = sample_rate / 2.0
    norm = min(max(cutoff_hz / nyq, 1e-6), 1.0 - 1e-6)
    sos = scipy_signal.butter(order, norm, btype="low", output="sos")
    return scipy_signal.sosfilt(sos, audio).astype(np.float32)


def _bandpass(audio: AudioArray, low_hz: float, high_hz: float,
              order: int = 2, sample_rate: int = _SR) -> AudioArray:
    nyq = sample_rate / 2.0
    low_n = min(max(low_hz / nyq, 1e-6), 1.0 - 1e-6)
    high_n = min(max(high_hz / nyq, 1e-6), 1.0 - 1e-6)
    if low_n >= high_n:
        return audio.copy()
    sos = scipy_signal.butter(order, [low_n, high_n], btype="band", output="sos")
    return scipy_signal.sosfilt(sos, audio).astype(np.float32)


def _pitch_sweep_sine(start_freq: float, end_freq: float, sweep_samples: int,
                      hold_freq: float, total_samples: int,
                      sample_rate: int = _SR) -> AudioArray:
    """Sine wave with exponential pitch sweep via phase integration."""
    if total_samples <= 0:
        return np.empty(0, dtype=np.float32)
    freq_arr = np.empty(total_samples, dtype=np.float64)
    sweep_n = min(max(sweep_samples, 0), total_samples)
    if sweep_n > 0:
        t_norm = np.linspace(0.0, 1.0, sweep_n, endpoint=False, dtype=np.float64)
        ratio = end_freq / max(start_freq, 1e-6)
        freq_arr[:sweep_n] = start_freq * (ratio ** t_norm)
    if sweep_n < total_samples:
        freq_arr[sweep_n:] = hold_freq
    phase_inc = freq_arr / sample_rate
    phase_acc = np.cumsum(phase_inc)
    return np.sin(2.0 * np.pi * phase_acc).astype(np.float32)


def _normalize_peak(audio: AudioArray, target_db: float = -1.0) -> AudioArray:
    """Peak-normalize to target_db (dBFS)."""
    peak = float(np.max(np.abs(audio)))
    if peak == 0.0:
        return audio.copy()
    target_lin = 10.0 ** (target_db / 20.0)
    return (audio * (target_lin / peak)).astype(np.float32)


def _simple_compress(audio: AudioArray, threshold: float = 0.3,
                     ratio: float = 4.0, attack_ms: float = 0.5,
                     release_ms: float = 30.0,
                     sample_rate: int = _SR) -> AudioArray:
    """Simple feed-forward compressor for tightening transients."""
    n = len(audio)
    if n == 0:
        return audio.copy()

    attack_coeff = np.exp(-1.0 / (attack_ms * 0.001 * sample_rate))
    release_coeff = np.exp(-1.0 / (release_ms * 0.001 * sample_rate))

    signal = audio.astype(np.float64)
    abs_signal = np.abs(signal)
    envelope = np.zeros(n, dtype=np.float64)
    env_val = 0.0

    for i in range(n):
        sample = abs_signal[i]
        if sample > env_val:
            env_val = attack_coeff * env_val + (1.0 - attack_coeff) * sample
        else:
            env_val = release_coeff * env_val + (1.0 - release_coeff) * sample
        envelope[i] = env_val

    # Gain computation.
    gain = np.ones(n, dtype=np.float64)
    above = envelope > threshold
    if np.any(above):
        over = envelope[above] / threshold
        compressed = threshold * (over ** (1.0 / ratio))
        gain[above] = compressed / np.maximum(envelope[above], 1e-10)

    return (signal * gain).astype(np.float32)


def _save_wav(audio: AudioArray, path: Path, sample_rate: int = _SR) -> None:
    """Save audio as 24-bit WAV, peak-normalized to -1 dBFS."""
    normalized = _normalize_peak(audio, target_db=-1.0)
    sf.write(str(path), normalized, sample_rate, subtype="PCM_24")


# ---------------------------------------------------------------------------
# Individual drum sample generators
# ---------------------------------------------------------------------------

def _gen_kick_808(sample_rate: int = _SR) -> AudioArray:
    """808 kick: deep sub with pitch sweep, body saturation, long tail.

    Layers: sine fundamental + click transient + sub boom.
    """
    duration = 1.5  # seconds -- long tail
    n = int(duration * sample_rate)

    # --- Layer 1: Main sine body with pitch sweep ---
    sweep_ms = 30.0
    sweep_samples = int(sweep_ms * sample_rate / 1000.0)
    fundamental = 42.0  # Hz -- deep

    body = _pitch_sweep_sine(
        start_freq=fundamental * 10.0,
        end_freq=fundamental,
        sweep_samples=sweep_samples,
        hold_freq=fundamental,
        total_samples=n,
        sample_rate=sample_rate,
    )

    # Body envelope: very fast attack, long exponential decay.
    body_env = _exp_decay(n, 1.0, sample_rate)
    attack_n = max(1, int(0.0003 * sample_rate))
    body_env[:attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    body = apply_envelope(body, body_env)

    # Warm tube saturation on the body.
    body = tube_saturation(body, drive=2.5)

    # --- Layer 2: Click transient ---
    click_n = int(0.004 * sample_rate)
    click_noise = render_white_noise(click_n)
    click_sine, _ = render_sine(3000.0, click_n, sample_rate)
    click = (click_noise * 0.4 + click_sine * 0.6).astype(np.float32)
    click_env = _exp_decay(click_n, 0.002, sample_rate)
    click = click * click_env * 0.5
    click = _highpass(click, 1500.0, order=2, sample_rate=sample_rate)

    # --- Layer 3: Sub boom (pure sine at sub frequency) ---
    sub_sine, _ = render_sine(fundamental * 0.5, n, sample_rate)
    sub_env = _exp_decay(n, 0.6, sample_rate)
    sub_env[:attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    sub = sub_sine * sub_env * 0.3

    # --- Mix layers ---
    out = body * 0.7 + sub
    out[:click_n] += click

    # Highpass at 22 Hz to remove DC.
    out = _highpass(out, 22.0, order=2, sample_rate=sample_rate)

    # Gentle compression to tighten the body.
    out = _simple_compress(out, threshold=0.4, ratio=3.0,
                           attack_ms=1.0, release_ms=80.0,
                           sample_rate=sample_rate)

    # Final saturation pass for harmonics.
    out = soft_clip(out, drive=1.5)

    return _normalize_peak(out, -1.0)


def _gen_kick_punchy(sample_rate: int = _SR) -> AudioArray:
    """Punchy kick: shorter, punchier, more attack.  For layering."""
    duration = 0.3
    n = int(duration * sample_rate)

    # Body: fast pitch sweep.
    sweep_n = int(0.005 * sample_rate)
    body = _pitch_sweep_sine(
        start_freq=4000.0,
        end_freq=60.0,
        sweep_samples=sweep_n,
        hold_freq=60.0,
        total_samples=n,
        sample_rate=sample_rate,
    )

    body_env = _exp_decay(n, 0.10, sample_rate)
    attack_n = max(1, int(0.0002 * sample_rate))
    body_env[:attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    body = apply_envelope(body, body_env)

    # Click transient: noise + high sine.
    click_n = min(int(0.006 * sample_rate), n)
    noise_click = render_white_noise(click_n)
    sine_click, _ = render_sine(4500.0, click_n, sample_rate)
    click = (noise_click * 0.4 + sine_click * 0.6).astype(np.float32)
    click_env = _exp_decay(click_n, 0.002, sample_rate)
    click = click * click_env
    click = hard_clip(click, threshold=0.5)

    # Second transient layer: mid-frequency thump.
    thump_n = min(int(0.010 * sample_rate), n)
    thump = _pitch_sweep_sine(2000.0, 120.0, thump_n, 120.0, thump_n, sample_rate)
    thump_env = _exp_decay(thump_n, 0.008, sample_rate)
    thump = thump * thump_env * 0.4

    # Mix.
    out = body.copy()
    out[:click_n] += click * 0.6
    out[:thump_n] += thump

    out = _highpass(out, 30.0, order=2, sample_rate=sample_rate)

    # Hard compression for punch.
    out = _simple_compress(out, threshold=0.25, ratio=6.0,
                           attack_ms=0.3, release_ms=20.0,
                           sample_rate=sample_rate)

    out = tube_saturation(out, drive=3.0)

    return _normalize_peak(out, -1.0)


def _gen_snare(sample_rate: int = _SR) -> AudioArray:
    """Snare: noise burst + body tone + snap transient, tight compression."""
    duration = 0.5
    n = int(duration * sample_rate)

    # --- Tone layer: pitched body with downward sweep ---
    sweep_n = int(0.012 * sample_rate)
    tone = _pitch_sweep_sine(320.0, 180.0, sweep_n, 180.0, n, sample_rate)
    tone_env = _exp_decay(n, 0.07, sample_rate)
    tone = apply_envelope(tone, tone_env)

    # Second tone partial for body fullness.
    tone2 = _pitch_sweep_sine(500.0, 280.0, sweep_n, 280.0, n, sample_rate)
    tone2_env = _exp_decay(n, 0.05, sample_rate)
    tone2 = apply_envelope(tone2, tone2_env) * 0.3

    # --- Noise layer: filtered, longer tail ---
    noise = render_white_noise(n)
    noise_bp = _bandpass(noise, 1500.0, 9000.0, order=3, sample_rate=sample_rate)
    noise_env = _exp_decay(n, 0.14, sample_rate)
    noise_bp = apply_envelope(noise_bp, noise_env)

    # Pink noise layer for body.
    pink = render_pink_noise(n)
    pink_bp = _bandpass(pink, 800.0, 4000.0, order=2, sample_rate=sample_rate)
    pink_env = _exp_decay(n, 0.10, sample_rate)
    pink_bp = apply_envelope(pink_bp, pink_env) * 0.3

    # --- Snap transient: very short full-bandwidth burst ---
    snap_n = min(int(0.002 * sample_rate), n)
    snap = render_white_noise(snap_n)
    snap_env = _exp_decay(snap_n, 0.0008, sample_rate)
    snap = snap * snap_env
    snap = hard_clip(snap, threshold=0.4)

    snap_full = np.zeros(n, dtype=np.float32)
    snap_full[:snap_n] = snap

    # --- Mix ---
    mix = (tone * 0.35 + tone2 + noise_bp * 0.45 + pink_bp + snap_full * 0.2).astype(np.float32)

    # Tube saturation for aggression.
    mix = tube_saturation(mix, drive=2.0)

    # Tight compression.
    mix = _simple_compress(mix, threshold=0.3, ratio=5.0,
                           attack_ms=0.3, release_ms=40.0,
                           sample_rate=sample_rate)

    # Highpass to clean up.
    mix = _highpass(mix, 80.0, order=2, sample_rate=sample_rate)

    return _normalize_peak(mix, -1.0)


def _gen_clap(sample_rate: int = _SR) -> AudioArray:
    """Clap: multiple offset noise bursts (simulating hands), reverb tail."""
    duration = 0.6
    n = int(duration * sample_rate)
    out = np.zeros(n, dtype=np.float64)

    # --- 5 layered noise bursts with slight timing offsets ---
    num_bursts = 5
    spread_ms = 18.0
    spread_samples = int(spread_ms * sample_rate / 1000.0)
    burst_length = max(1, int(0.003 * sample_rate))

    for i in range(num_bursts):
        if num_bursts > 1:
            offset = int(spread_samples * i / (num_bursts - 1))
        else:
            offset = 0
        # Slight random-ish offset for realism (deterministic).
        offset += int(0.001 * sample_rate * ((i * 7 + 3) % 5) / 5.0)

        burst = render_white_noise(burst_length)
        burst = _bandpass(burst, 900.0, 4000.0, order=2, sample_rate=sample_rate)
        burst_env = _exp_decay(burst_length, 0.001, sample_rate)
        burst = burst * burst_env

        end = min(offset + burst_length, n)
        copy_n = end - offset
        if copy_n > 0 and offset >= 0:
            out[offset:end] += burst[:copy_n].astype(np.float64)

    # --- Reverberant tail: filtered noise ---
    tail_start = spread_samples + int(0.005 * sample_rate)
    tail_length = max(0, n - tail_start)
    if tail_length > 0:
        tail = render_white_noise(tail_length)
        tail = _bandpass(tail, 900.0, 4000.0, order=2, sample_rate=sample_rate)
        tail_env = _exp_decay(tail_length, 0.18, sample_rate)
        tail = tail * tail_env * 0.5
        out[tail_start:] += tail.astype(np.float64)

    # Second tail layer: broader bandwidth.
    if tail_length > 0:
        tail2 = render_pink_noise(tail_length)
        tail2 = _bandpass(tail2, 600.0, 5000.0, order=1, sample_rate=sample_rate)
        tail2_env = _exp_decay(tail_length, 0.25, sample_rate)
        tail2 = tail2 * tail2_env * 0.25
        out[tail_start:] += tail2.astype(np.float64)

    out_f32 = out.astype(np.float32)

    # Bandpass the whole thing for clap character.
    out_bp = _bandpass(out_f32, 800.0, 3500.0, order=1, sample_rate=sample_rate)
    out_f32 = (out_bp * 0.6 + out_f32 * 0.4).astype(np.float32)

    # Compression for punch.
    out_f32 = _simple_compress(out_f32, threshold=0.25, ratio=4.0,
                                attack_ms=0.5, release_ms=50.0,
                                sample_rate=sample_rate)

    # Saturation.
    out_f32 = tube_saturation(out_f32, drive=1.5)

    return _normalize_peak(out_f32, -1.0)


def _gen_hihat_closed(sample_rate: int = _SR) -> AudioArray:
    """Closed hi-hat: bandpassed noise with short envelope, metallic ring."""
    duration = 0.15
    n = int(duration * sample_rate)

    # --- Metallic tone from inharmonic partials ---
    hihat_ratios = [1.0, 1.34, 1.68, 2.0, 2.42, 3.05, 3.76]
    base_freq = 8200.0
    metal = np.zeros(n, dtype=np.float64)
    for ratio in hihat_ratios:
        partial_freq = base_freq * ratio
        if partial_freq >= sample_rate / 2.0:
            continue
        partial, _ = render_sine(partial_freq, n, sample_rate)
        metal += partial.astype(np.float64)
    metal /= len(hihat_ratios)
    metal = metal.astype(np.float32)

    # --- Noise component: highpass filtered ---
    noise = render_white_noise(n)
    noise = _highpass(noise, 6000.0, order=3, sample_rate=sample_rate)

    # Secondary noise layer for body.
    noise2 = render_white_noise(n)
    noise2 = _bandpass(noise2, 4000.0, 12000.0, order=2, sample_rate=sample_rate)

    # Mix metallic + noise.
    mix = (metal * 0.3 + noise * 0.5 + noise2 * 0.2).astype(np.float32)

    # Amplitude envelope: fast attack, very short decay.
    attack_n = max(1, int(0.0002 * sample_rate))
    env = _exp_decay(n, 0.04, sample_rate)
    env[:attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    mix = apply_envelope(mix, env)

    # Highpass for crispness.
    mix = _highpass(mix, 4000.0, order=2, sample_rate=sample_rate)

    # Light saturation for presence.
    mix = soft_clip(mix, drive=2.0)

    return _normalize_peak(mix, -1.0)


def _gen_hihat_open(sample_rate: int = _SR) -> AudioArray:
    """Open hi-hat: same metallic ring but longer decay, more ring."""
    duration = 0.8
    n = int(duration * sample_rate)

    # --- Metallic tone from inharmonic partials ---
    hihat_ratios = [1.0, 1.34, 1.68, 2.0, 2.42, 3.05, 3.76]
    base_freq = 8200.0
    metal = np.zeros(n, dtype=np.float64)
    for ratio in hihat_ratios:
        partial_freq = base_freq * ratio
        if partial_freq >= sample_rate / 2.0:
            continue
        partial, _ = render_sine(partial_freq, n, sample_rate)
        # Each partial gets its own slightly different decay.
        partial_env = _exp_decay(n, 0.25 + ratio * 0.03, sample_rate)
        partial = partial * partial_env
        metal += partial.astype(np.float64)
    metal /= len(hihat_ratios)
    metal = metal.astype(np.float32)

    # --- Noise component ---
    noise = render_white_noise(n)
    noise = _highpass(noise, 3500.0, order=2, sample_rate=sample_rate)
    noise_env = _exp_decay(n, 0.28, sample_rate)
    noise = apply_envelope(noise, noise_env)

    # Wider noise.
    noise2 = render_white_noise(n)
    noise2 = _bandpass(noise2, 3000.0, 14000.0, order=2, sample_rate=sample_rate)
    noise2_env = _exp_decay(n, 0.35, sample_rate)
    noise2 = apply_envelope(noise2, noise2_env) * 0.3

    # Mix.
    mix = (metal * 0.35 + noise * 0.45 + noise2).astype(np.float32)

    # Amplitude envelope: fast attack, longer sustained decay.
    attack_n = max(1, int(0.0003 * sample_rate))
    env = _exp_decay(n, 0.35, sample_rate)
    env[:attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    mix = apply_envelope(mix, env)

    # Highpass.
    mix = _highpass(mix, 2800.0, order=2, sample_rate=sample_rate)

    # Light saturation.
    mix = soft_clip(mix, drive=1.8)

    return _normalize_peak(mix, -1.0)


def _gen_rimshot(sample_rate: int = _SR) -> AudioArray:
    """Rimshot: short tonal click + noise."""
    duration = 0.12
    n = int(duration * sample_rate)

    # Tonal click: sine with fast pitch drop.
    sweep_n = int(0.003 * sample_rate)
    click_tone = _pitch_sweep_sine(2500.0, 800.0, sweep_n, 800.0, n, sample_rate)

    # Secondary tonal partial.
    click2, _ = render_sine(1200.0, n, sample_rate)

    # Noise: bandpassed.
    noise = render_white_noise(n)
    noise = _bandpass(noise, 800.0, 8000.0, order=3, sample_rate=sample_rate)

    # Mix.
    mix = (click_tone * 0.4 + click2 * 0.15 + noise * 0.45).astype(np.float32)

    # Very fast envelope.
    env = _exp_decay(n, 0.025, sample_rate)
    mix = apply_envelope(mix, env)

    # Hard clip for snap.
    mix = hard_clip(mix, threshold=0.5)

    # Highpass.
    mix = _highpass(mix, 250.0, order=2, sample_rate=sample_rate)

    # Compression.
    mix = _simple_compress(mix, threshold=0.3, ratio=4.0,
                           attack_ms=0.2, release_ms=15.0,
                           sample_rate=sample_rate)

    return _normalize_peak(mix, -1.0)


def _gen_tom(pitch: float, decay: float, sample_rate: int = _SR) -> AudioArray:
    """Tom with given pitch and decay.  Used for low/mid/high toms."""
    duration = decay * 3.0
    n = int(duration * sample_rate)

    # Sine body with pitch sweep.
    sweep_n = int(0.015 * sample_rate)
    body = _pitch_sweep_sine(pitch * 2.5, pitch, sweep_n, pitch, n, sample_rate)
    body_env = _exp_decay(n, decay, sample_rate)
    attack_n = max(1, int(0.0004 * sample_rate))
    body_env[:attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    body = apply_envelope(body, body_env)

    # Second harmonic for fullness.
    harm2, _ = render_sine(pitch * 2.0, n, sample_rate)
    harm2_env = _exp_decay(n, decay * 0.5, sample_rate)
    harm2 = harm2 * harm2_env * 0.15

    # Noise attack texture.
    noise_n = min(int(0.008 * sample_rate), n)
    noise = render_white_noise(noise_n)
    noise = _bandpass(noise, 500.0, 3000.0, order=2, sample_rate=sample_rate)
    noise_env = _exp_decay(noise_n, 0.004, sample_rate)
    noise = noise * noise_env * 0.25
    noise_full = np.zeros(n, dtype=np.float32)
    noise_full[:noise_n] = noise

    # Mix.
    mix = (body + harm2 + noise_full).astype(np.float32)
    mix = tube_saturation(mix, drive=2.0)
    mix = _highpass(mix, 35.0, order=2, sample_rate=sample_rate)

    return _normalize_peak(mix, -1.0)


def _gen_cowbell(sample_rate: int = _SR) -> AudioArray:
    """808-style cowbell from two inharmonic oscillators."""
    duration = 0.3
    n = int(duration * sample_rate)

    osc1, _ = render_sine(560.0, n, sample_rate)
    osc2, _ = render_sine(845.0, n, sample_rate)
    mix = (osc1.astype(np.float64) + osc2.astype(np.float64)) * 0.5
    mix_f32 = mix.astype(np.float32)
    mix_f32 = hard_clip(mix_f32, threshold=0.35)

    # Two-stage envelope: initial burst then decay.
    env = _exp_decay(n, 0.12, sample_rate)
    burst_n = min(int(0.012 * sample_rate), n)
    env[:burst_n] = 1.0
    mix_f32 = apply_envelope(mix_f32, env)

    # Bandpass.
    low_cut = min(560.0, 845.0) * 0.6
    high_cut = max(560.0, 845.0) * 1.6
    mix_f32 = _bandpass(mix_f32, low_cut, high_cut, order=2, sample_rate=sample_rate)

    return _normalize_peak(mix_f32, -1.0)


def _gen_perc_metallic(freq: float, decay: float, name: str,
                       sample_rate: int = _SR) -> AudioArray:
    """Generic metallic/tonal percussion hit."""
    duration = decay * 3.0
    n = int(duration * sample_rate)

    # Multiple inharmonic partials.
    ratios = [1.0, 1.5, 2.3, 3.1, 4.7]
    mix = np.zeros(n, dtype=np.float64)
    for i, r in enumerate(ratios):
        pf = freq * r
        if pf >= sample_rate / 2.0:
            continue
        partial, _ = render_sine(pf, n, sample_rate)
        p_env = _exp_decay(n, decay * (1.0 - i * 0.1), sample_rate)
        partial = partial * p_env
        mix += partial.astype(np.float64) / len(ratios)

    mix_f32 = mix.astype(np.float32)

    # Add a tiny noise transient.
    noise_n = min(int(0.003 * sample_rate), n)
    noise = render_white_noise(noise_n)
    noise_env = _exp_decay(noise_n, 0.001, sample_rate)
    noise = noise * noise_env * 0.15
    mix_f32[:noise_n] += noise

    # Envelope.
    env = _exp_decay(n, decay, sample_rate)
    attack_n = max(1, int(0.0002 * sample_rate))
    env[:attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    mix_f32 = apply_envelope(mix_f32, env)

    # Light saturation.
    mix_f32 = soft_clip(mix_f32, drive=1.5)

    return _normalize_peak(mix_f32, -1.0)


# ---------------------------------------------------------------------------
# Kit generator
# ---------------------------------------------------------------------------

def generate_808_kit(output_dir: str | Path, sample_rate: int = _SR) -> Path:
    """Generate a complete 808-style drum kit and save as WAV files.

    Parameters
    ----------
    output_dir:
        Directory in which to write the WAV files.  Created if it does
        not exist.
    sample_rate:
        Sample rate for all generated samples (default 44100).

    Returns
    -------
    Path
        The output directory path.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating 808 kit in {output_dir}/")

    samples: list[tuple[str, AudioArray]] = [
        ("kick_808", _gen_kick_808(sample_rate)),
        ("kick_punchy", _gen_kick_punchy(sample_rate)),
        ("snare", _gen_snare(sample_rate)),
        ("clap", _gen_clap(sample_rate)),
        ("hihat_closed", _gen_hihat_closed(sample_rate)),
        ("hihat_open", _gen_hihat_open(sample_rate)),
        ("rimshot", _gen_rimshot(sample_rate)),
        ("tom_low", _gen_tom(80.0, 0.25, sample_rate)),
        ("tom_mid", _gen_tom(130.0, 0.20, sample_rate)),
        ("tom_high", _gen_tom(190.0, 0.15, sample_rate)),
        ("cowbell", _gen_cowbell(sample_rate)),
        ("perc_metal_1", _gen_perc_metallic(440.0, 0.15, "metal_1", sample_rate)),
        ("perc_metal_2", _gen_perc_metallic(660.0, 0.10, "metal_2", sample_rate)),
        ("perc_metal_3", _gen_perc_metallic(880.0, 0.08, "metal_3", sample_rate)),
    ]

    for name, audio in samples:
        path = output_dir / f"{name}.wav"
        _save_wav(audio, path, sample_rate)
        duration_ms = len(audio) / sample_rate * 1000.0
        print(f"  {name}.wav ({duration_ms:.0f}ms, {len(audio)} samples)")

    # Write an extended-format kit.json mapping file with choke groups.
    import json

    kit_map = {
        "format": "extended",
        "choke_groups": {
            "hihats": [42, 44, 46],
        },
        "samples": {
            "35": {"file": "kick_808.wav", "root_note": None, "gain_db": 0.0},
            "36": {"file": "kick_808.wav", "root_note": None, "gain_db": 0.0},
            "37": {"file": "rimshot.wav", "root_note": None, "gain_db": 0.0},
            "38": {"file": "snare.wav", "root_note": None, "gain_db": 0.0},
            "39": {"file": "clap.wav", "root_note": None, "gain_db": 0.0},
            "40": {"file": "snare.wav", "root_note": None, "gain_db": 0.0},
            "41": {"file": "tom_low.wav", "root_note": None, "gain_db": 0.0},
            "42": {
                "file": "hihat_closed.wav",
                "root_note": None,
                "gain_db": -2.0,
                "choke_group": "hihats",
            },
            "43": {"file": "tom_low.wav", "root_note": None, "gain_db": 0.0},
            "44": {
                "file": "hihat_closed.wav",
                "root_note": None,
                "gain_db": -2.0,
                "choke_group": "hihats",
            },
            "45": {"file": "tom_mid.wav", "root_note": None, "gain_db": 0.0},
            "46": {
                "file": "hihat_open.wav",
                "root_note": None,
                "gain_db": -3.0,
                "decay_ms": 800,
                "choke_group": "hihats",
            },
            "47": {"file": "tom_mid.wav", "root_note": None, "gain_db": 0.0},
            "48": {"file": "tom_high.wav", "root_note": None, "gain_db": 0.0},
            "49": {
                "file": "hihat_open.wav",
                "root_note": None,
                "gain_db": -3.0,
                "decay_ms": 800,
                "choke_group": "hihats",
            },
            "50": {"file": "tom_high.wav", "root_note": None, "gain_db": 0.0},
            "51": {
                "file": "hihat_closed.wav",
                "root_note": None,
                "gain_db": -2.0,
                "choke_group": "hihats",
            },
            "56": {"file": "cowbell.wav", "root_note": None, "gain_db": 0.0},
        },
    }

    kit_json_path = output_dir / "kit.json"
    with open(kit_json_path, "w") as f:
        json.dump(kit_map, f, indent=2)
    print(f"  kit.json (extended format with choke groups)")

    print("Done.")
    return output_dir


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry point: ``python -m engine.synthesis.sample_gen``."""
    if len(sys.argv) > 1:
        output_dir = sys.argv[1]
    else:
        output_dir = "samples/808"

    generate_808_kit(output_dir)


if __name__ == "__main__":
    main()
