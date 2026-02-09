"""Drum synthesis module for heavy electronic and nu-metal production.

Provides sample-accurate, from-scratch drum sound generators covering the
full General MIDI percussion map: 808 kicks, punchy layered kicks, cracking
snares, metallic hi-hats, claps, toms, rimshots, and cowbells.  Every sound
is built from sine oscillators, filtered noise, pitch envelopes, and
waveshaping -- no samples required.

A :class:`DrumKit` maps MIDI note numbers to render functions so that drum
patterns can be sequenced directly from :class:`~engine.core.types.Note`
events.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from scipy import signal as scipy_signal

from engine.core.types import AudioArray, Note
from engine.synthesis.oscillators import render_sine, render_white_noise, render_pink_noise
from engine.synthesis.envelope import apply_envelope
from engine.synthesis.waveshaping import tube_saturation, hard_clip, soft_clip


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _exp_decay(num_samples: int, decay_seconds: float, sample_rate: int) -> AudioArray:
    """Generate an exponential decay envelope from 1.0 to ~0.

    Parameters
    ----------
    num_samples:
        Length of the output array.
    decay_seconds:
        Time constant -- the amplitude drops to ~-60 dB after roughly
        ``decay_seconds`` seconds.
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 array decaying from 1.0.
    """
    if num_samples <= 0:
        return np.empty(0, dtype=np.float32)
    if decay_seconds <= 0:
        return np.zeros(num_samples, dtype=np.float32)
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    # -60 dB ~ exp(-6.9) so tau = decay / 6.9
    tau = decay_seconds / 6.9
    env = np.exp(-t / tau)
    return env.astype(np.float32)


def _highpass(audio: AudioArray, cutoff_hz: float, sample_rate: int,
              order: int = 2) -> AudioArray:
    """Apply a Butterworth highpass filter.

    Parameters
    ----------
    audio:
        Input signal.
    cutoff_hz:
        Cutoff frequency in Hz.
    sample_rate:
        Sample rate in Hz.
    order:
        Filter order.

    Returns
    -------
    AudioArray
        Highpass-filtered signal.
    """
    nyq = sample_rate / 2.0
    norm = min(max(cutoff_hz / nyq, 1e-6), 1.0 - 1e-6)
    sos = scipy_signal.butter(order, norm, btype="high", output="sos")
    return scipy_signal.sosfilt(sos, audio).astype(np.float32)


def _lowpass(audio: AudioArray, cutoff_hz: float, sample_rate: int,
             order: int = 2) -> AudioArray:
    """Apply a Butterworth lowpass filter.

    Parameters
    ----------
    audio:
        Input signal.
    cutoff_hz:
        Cutoff frequency in Hz.
    sample_rate:
        Sample rate in Hz.
    order:
        Filter order.

    Returns
    -------
    AudioArray
        Lowpass-filtered signal.
    """
    nyq = sample_rate / 2.0
    norm = min(max(cutoff_hz / nyq, 1e-6), 1.0 - 1e-6)
    sos = scipy_signal.butter(order, norm, btype="low", output="sos")
    return scipy_signal.sosfilt(sos, audio).astype(np.float32)


def _bandpass(audio: AudioArray, low_hz: float, high_hz: float,
              sample_rate: int, order: int = 2) -> AudioArray:
    """Apply a Butterworth bandpass filter.

    Parameters
    ----------
    audio:
        Input signal.
    low_hz:
        Lower cutoff frequency in Hz.
    high_hz:
        Upper cutoff frequency in Hz.
    sample_rate:
        Sample rate in Hz.
    order:
        Filter order (per band edge).

    Returns
    -------
    AudioArray
        Bandpass-filtered signal.
    """
    nyq = sample_rate / 2.0
    low_norm = min(max(low_hz / nyq, 1e-6), 1.0 - 1e-6)
    high_norm = min(max(high_hz / nyq, 1e-6), 1.0 - 1e-6)
    if low_norm >= high_norm:
        return audio.copy()
    sos = scipy_signal.butter(order, [low_norm, high_norm], btype="band",
                              output="sos")
    return scipy_signal.sosfilt(sos, audio).astype(np.float32)


def _pitch_envelope_phase(start_freq: float, end_freq: float,
                          sweep_samples: int, hold_freq: float,
                          total_samples: int,
                          sample_rate: int) -> AudioArray:
    """Generate a sine wave with an exponential pitch sweep via phase integration.

    The frequency sweeps exponentially from *start_freq* to *end_freq* over
    *sweep_samples*, then holds at *hold_freq* for the remainder.  The phase
    is computed by cumulative summation of the instantaneous frequency for
    correct phase continuity.

    Parameters
    ----------
    start_freq:
        Starting frequency in Hz.
    end_freq:
        Target frequency at the end of the sweep.
    sweep_samples:
        Number of samples over which the sweep occurs.
    hold_freq:
        Frequency to hold after the sweep completes.
    total_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    AudioArray
        ``(total_samples,)`` float32 sine wave with pitch envelope.
    """
    if total_samples <= 0:
        return np.empty(0, dtype=np.float32)

    freq_array = np.empty(total_samples, dtype=np.float64)

    if sweep_samples > 0:
        sweep_n = min(sweep_samples, total_samples)
        t_norm = np.linspace(0.0, 1.0, sweep_n, endpoint=False, dtype=np.float64)
        # Exponential sweep: freq = start * (end/start)^t
        ratio = end_freq / max(start_freq, 1e-6)
        freq_array[:sweep_n] = start_freq * (ratio ** t_norm)
    else:
        sweep_n = 0

    if sweep_n < total_samples:
        freq_array[sweep_n:] = hold_freq

    # Phase integration: cumulative sum of instantaneous phase increments
    phase_inc = freq_array / sample_rate
    phase_acc = np.cumsum(phase_inc)
    audio = np.sin(2.0 * np.pi * phase_acc)
    return audio.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. 808 Kick
# ---------------------------------------------------------------------------


def render_kick_808(
    num_samples: int,
    sample_rate: int,
    pitch: float = 45.0,
    decay: float = 0.5,
    drive: float = 2.0,
    click: float = 0.3,
) -> AudioArray:
    """Render a classic 808 kick drum -- deep, boomy, long sine tail.

    The 808 kick is built from a sine oscillator with an exponential pitch
    envelope that sweeps from ``pitch * 8`` down to ``pitch`` over ~20 ms.
    Phase is integrated from the instantaneous frequency for a smooth sweep.
    A short noise transient adds the initial click, and tube saturation adds
    harmonic warmth to the body.

    Parameters
    ----------
    num_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.
    pitch:
        Fundamental frequency in Hz (default 45 Hz for a deep boom).
    decay:
        Amplitude decay time in seconds.  Longer values = longer tail.
    drive:
        Tube saturation amount applied to the sine body.
    click:
        Click transient intensity (0.0 = no click, 1.0 = prominent click).

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 kick drum signal.
    """
    # -- Pitch-enveloped sine body ------------------------------------------
    sweep_ms = 20.0
    sweep_samples = int(sweep_ms * sample_rate / 1000.0)
    body = _pitch_envelope_phase(
        start_freq=pitch * 8.0,
        end_freq=pitch,
        sweep_samples=sweep_samples,
        hold_freq=pitch,
        total_samples=num_samples,
        sample_rate=sample_rate,
    )

    # -- Amplitude envelope: 0.5 ms attack, exponential decay ---------------
    attack_samples = max(1, int(0.0005 * sample_rate))
    amp_env = _exp_decay(num_samples, decay, sample_rate)
    # Fast linear attack ramp
    attack_ramp = np.linspace(0.0, 1.0, attack_samples, dtype=np.float32)
    amp_env[:attack_samples] *= attack_ramp

    body = apply_envelope(body, amp_env)

    # -- Tube saturation for warmth -----------------------------------------
    if drive > 0.0:
        body = tube_saturation(body, drive=drive)

    # -- Click transient: short noise burst (0-2 ms) ------------------------
    if click > 0.0:
        click_samples = max(1, int(0.002 * sample_rate))
        noise = render_white_noise(click_samples)
        click_env = _exp_decay(click_samples, 0.001, sample_rate)
        click_burst = noise * click_env * float(click)
        # Add click to the start of the body
        end = min(click_samples, num_samples)
        body[:end] = body[:end] + click_burst[:end]

    # -- Highpass at 25 Hz to remove DC -------------------------------------
    body = _highpass(body, 25.0, sample_rate, order=2)

    return body


# ---------------------------------------------------------------------------
# 2. Punchy Kick
# ---------------------------------------------------------------------------


def render_kick_punchy(
    num_samples: int,
    sample_rate: int,
    pitch: float = 55.0,
    click_freq: float = 3500.0,
    body_decay: float = 0.12,
    click_decay: float = 0.003,
) -> AudioArray:
    """Render a punchy acoustic-style kick designed for layering on top of an 808.

    Features a fast pitch sweep from *click_freq* down to *pitch*, a short
    body decay, and a prominent transient click made of noise and a high sine.
    The transient is hard-clipped for extra snap.

    Parameters
    ----------
    num_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.
    pitch:
        Fundamental body frequency in Hz.
    click_freq:
        Starting frequency of the pitch sweep and the click sine.
    body_decay:
        Body amplitude decay in seconds (much shorter than an 808).
    click_decay:
        Click transient decay in seconds.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 punchy kick signal.
    """
    # -- Body: sine with fast pitch sweep -----------------------------------
    sweep_samples = int(click_decay * sample_rate)
    body = _pitch_envelope_phase(
        start_freq=click_freq,
        end_freq=pitch,
        sweep_samples=sweep_samples,
        hold_freq=pitch,
        total_samples=num_samples,
        sample_rate=sample_rate,
    )
    body_env = _exp_decay(num_samples, body_decay, sample_rate)
    # Fast attack (0.3 ms)
    attack_n = max(1, int(0.0003 * sample_rate))
    attack_ramp = np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    body_env[:attack_n] *= attack_ramp
    body = apply_envelope(body, body_env)

    # -- Click transient: noise burst + high sine ---------------------------
    click_n = min(int(0.008 * sample_rate), num_samples)  # up to 8 ms
    noise_click = render_white_noise(click_n)
    sine_click, _ = render_sine(click_freq, click_n, sample_rate)
    click_signal = (noise_click * 0.5 + sine_click * 0.5)
    click_env = _exp_decay(click_n, click_decay, sample_rate)
    click_signal = click_signal * click_env

    # Hard clip the transient for snap
    click_signal = hard_clip(click_signal, threshold=0.6)

    # -- Mix body + click ---------------------------------------------------
    out = body.copy()
    out[:click_n] = out[:click_n] + click_signal * 0.7

    # Highpass to remove DC
    out = _highpass(out, 30.0, sample_rate, order=2)

    # Normalise peak
    peak = np.max(np.abs(out))
    if peak > 0.0:
        out = out / peak

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Snare
# ---------------------------------------------------------------------------


def render_snare(
    num_samples: int,
    sample_rate: int,
    tone_freq: float = 200.0,
    tone_decay: float = 0.08,
    noise_decay: float = 0.15,
    noise_color: str = "white",
    drive: float = 1.5,
) -> AudioArray:
    """Render a layered snare drum with tone body, noise tail, and snap.

    Three layers are mixed together:

    - **Tone layer** (~40%): Sine at *tone_freq* with a slight downward
      pitch sweep (1.5x -> 1x over 10 ms) and short decay.
    - **Noise layer** (~50%): White or pink noise bandpassed at
      1000--8000 Hz with a longer decay tail.
    - **Snap transient** (~10%): 1--2 ms of full-bandwidth noise burst
      for the initial crack.

    Tube saturation is applied for aggression.

    Parameters
    ----------
    num_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.
    tone_freq:
        Fundamental tone frequency in Hz.
    tone_decay:
        Tone body decay in seconds.
    noise_decay:
        Noise tail decay in seconds.
    noise_color:
        ``"white"`` or ``"pink"`` for the noise layer character.
    drive:
        Tube saturation intensity.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 snare signal.
    """
    # -- Tone layer: pitched body with slight sweep -------------------------
    sweep_samples = int(0.010 * sample_rate)  # 10 ms sweep
    tone = _pitch_envelope_phase(
        start_freq=tone_freq * 1.5,
        end_freq=tone_freq,
        sweep_samples=sweep_samples,
        hold_freq=tone_freq,
        total_samples=num_samples,
        sample_rate=sample_rate,
    )
    tone_env = _exp_decay(num_samples, tone_decay, sample_rate)
    tone = apply_envelope(tone, tone_env)

    # -- Noise layer: filtered noise tail -----------------------------------
    if noise_color == "pink":
        noise = render_pink_noise(num_samples)
    else:
        noise = render_white_noise(num_samples)
    noise = _bandpass(noise, 1000.0, 8000.0, sample_rate, order=3)
    noise_env = _exp_decay(num_samples, noise_decay, sample_rate)
    noise = apply_envelope(noise, noise_env)

    # -- Snap transient: full-bandwidth burst (1-2 ms) ----------------------
    snap_samples = min(int(0.0015 * sample_rate), num_samples)  # ~1.5 ms
    snap = render_white_noise(snap_samples)
    snap_env = _exp_decay(snap_samples, 0.001, sample_rate)
    snap = snap * snap_env

    snap_full = np.zeros(num_samples, dtype=np.float32)
    snap_full[:snap_samples] = snap

    # -- Mix: tone 40%, noise 50%, snap 10% ---------------------------------
    mix = (tone * 0.4 + noise * 0.5 + snap_full * 0.1).astype(np.float32)

    # -- Tube saturation for aggression -------------------------------------
    if drive > 0.0:
        mix = tube_saturation(mix, drive=drive)

    # Normalise
    peak = np.max(np.abs(mix))
    if peak > 0.0:
        mix = mix / peak

    return mix.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Closed Hi-hat
# ---------------------------------------------------------------------------

# Inharmonic partial ratios for metallic hi-hat sheen.  Non-integer ratios
# produce the characteristic bell/cymbal metallic quality.
_HIHAT_RATIOS = [1.0, 1.4, 1.7, 2.0, 2.5, 3.1]


def _render_metallic_tone(freq: float, num_samples: int,
                          sample_rate: int) -> AudioArray:
    """Render a metallic tone from summed inharmonic sine partials.

    Parameters
    ----------
    freq:
        Base frequency in Hz.
    num_samples:
        Output length in samples.
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 metallic tone.
    """
    mix = np.zeros(num_samples, dtype=np.float64)
    for ratio in _HIHAT_RATIOS:
        partial_freq = freq * ratio
        # Avoid generating partials above Nyquist
        if partial_freq >= sample_rate / 2.0:
            continue
        partial, _ = render_sine(partial_freq, num_samples, sample_rate)
        mix += partial.astype(np.float64)
    # Normalise by number of partials
    mix /= len(_HIHAT_RATIOS)
    return mix.astype(np.float32)


def render_hihat_closed(
    num_samples: int,
    sample_rate: int,
    freq: float = 8000.0,
    decay: float = 0.05,
    tone_mix: float = 0.3,
) -> AudioArray:
    """Render a closed hi-hat with metallic sheen and filtered noise.

    The metallic character comes from six inharmonic sine partials at
    non-integer frequency ratios.  This is mixed with highpass-filtered
    noise and shaped by a very short exponential decay.

    Parameters
    ----------
    num_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.
    freq:
        Base frequency for metallic partials in Hz.
    decay:
        Amplitude decay in seconds (very short for a tight closed hat).
    tone_mix:
        Balance between metallic tone and noise.  0.0 = all noise,
        1.0 = all metallic tone.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 closed hi-hat signal.
    """
    # -- Metallic tone from inharmonic partials ------------------------------
    metal = _render_metallic_tone(freq, num_samples, sample_rate)

    # -- Noise component: highpass filtered above 5000 Hz -------------------
    noise = render_white_noise(num_samples)
    noise = _highpass(noise, 5000.0, sample_rate, order=3)

    # -- Mix ----------------------------------------------------------------
    mix = (metal * tone_mix + noise * (1.0 - tone_mix)).astype(np.float32)

    # -- Amplitude envelope: fast attack, short exponential decay -----------
    attack_n = max(1, int(0.0003 * sample_rate))  # 0.3 ms attack
    env = _exp_decay(num_samples, decay, sample_rate)
    attack_ramp = np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    env[:attack_n] *= attack_ramp
    mix = apply_envelope(mix, env)

    # -- Final highpass above 3000 Hz for crispness -------------------------
    mix = _highpass(mix, 3000.0, sample_rate, order=2)

    # Normalise
    peak = np.max(np.abs(mix))
    if peak > 0.0:
        mix = mix / peak

    return mix.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Open Hi-hat
# ---------------------------------------------------------------------------


def render_hihat_open(
    num_samples: int,
    sample_rate: int,
    freq: float = 8000.0,
    decay: float = 0.3,
    tone_mix: float = 0.3,
) -> AudioArray:
    """Render an open hi-hat with sustained sizzle.

    Same metallic tone generation as the closed hi-hat but with a much
    longer decay for the characteristic sustained wash.  The noise layer
    uses a wider bandwidth (above 3000 Hz) for a more open, airy character.

    Parameters
    ----------
    num_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.
    freq:
        Base frequency for metallic partials in Hz.
    decay:
        Amplitude decay in seconds (longer than closed for sustained sizzle).
    tone_mix:
        Balance between metallic tone and noise.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 open hi-hat signal.
    """
    # -- Metallic tone from inharmonic partials ------------------------------
    metal = _render_metallic_tone(freq, num_samples, sample_rate)

    # -- Noise: wider bandwidth (above 3000 Hz) for open character ----------
    noise = render_white_noise(num_samples)
    noise = _highpass(noise, 3000.0, sample_rate, order=2)

    # -- Mix ----------------------------------------------------------------
    mix = (metal * tone_mix + noise * (1.0 - tone_mix)).astype(np.float32)

    # -- Amplitude envelope: fast attack, longer exponential decay ----------
    attack_n = max(1, int(0.0003 * sample_rate))
    env = _exp_decay(num_samples, decay, sample_rate)
    attack_ramp = np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    env[:attack_n] *= attack_ramp
    mix = apply_envelope(mix, env)

    # -- Highpass above 2500 Hz ---------------------------------------------
    mix = _highpass(mix, 2500.0, sample_rate, order=2)

    # Normalise
    peak = np.max(np.abs(mix))
    if peak > 0.0:
        mix = mix / peak

    return mix.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Hand Clap
# ---------------------------------------------------------------------------


def render_clap(
    num_samples: int,
    sample_rate: int,
    num_layers: int = 4,
    spread_ms: float = 15.0,
    decay: float = 0.15,
    tone_freq: float = 1200.0,
) -> AudioArray:
    """Render a hand clap from layered noise bursts with a reverberant tail.

    Multiple short noise bursts are spread over *spread_ms* milliseconds to
    simulate multiple hands clapping.  A longer filtered noise tail provides
    the reverberant sustain typical of classic drum machine claps.

    Parameters
    ----------
    num_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.
    num_layers:
        Number of short noise bursts (simulating individual hands).
    spread_ms:
        Total time spread of the bursts in milliseconds.
    decay:
        Reverberant tail decay in seconds.
    tone_freq:
        Centre frequency for the bandpass filter shaping the clap body.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 clap signal.
    """
    out = np.zeros(num_samples, dtype=np.float64)

    # -- Layered noise bursts -----------------------------------------------
    spread_samples = int(spread_ms * sample_rate / 1000.0)
    burst_length = max(1, int(0.002 * sample_rate))  # ~2 ms per burst

    for i in range(num_layers):
        # Evenly space bursts across the spread window
        if num_layers > 1:
            offset = int(spread_samples * i / (num_layers - 1))
        else:
            offset = 0

        burst = render_white_noise(burst_length)
        burst = _bandpass(burst, 800.0, 3500.0, sample_rate, order=2)
        burst_env = _exp_decay(burst_length, 0.001, sample_rate)
        burst = burst * burst_env

        end = min(offset + burst_length, num_samples)
        copy_n = end - offset
        if copy_n > 0:
            out[offset:end] += burst[:copy_n].astype(np.float64)

    # -- Reverberant tail: filtered noise with longer decay -----------------
    tail_start = spread_samples
    tail_length = max(0, num_samples - tail_start)
    if tail_length > 0:
        tail_noise = render_white_noise(tail_length)
        tail_noise = _bandpass(tail_noise, 800.0, 3500.0, sample_rate, order=2)
        tail_env = _exp_decay(tail_length, decay, sample_rate)
        tail_noise = tail_noise * tail_env
        out[tail_start:] += tail_noise.astype(np.float64) * 0.6

    # -- Body bandpass around 1000-2500 Hz ----------------------------------
    out_f32 = out.astype(np.float32)
    out_f32 = _bandpass(out_f32, 1000.0, 2500.0, sample_rate, order=1)

    # Blend filtered with original for presence
    out_f32 = (out_f32 * 0.6 + out.astype(np.float32) * 0.4).astype(np.float32)

    # Normalise
    peak = np.max(np.abs(out_f32))
    if peak > 0.0:
        out_f32 = out_f32 / peak

    return out_f32.astype(np.float32)


# ---------------------------------------------------------------------------
# 7. Tom
# ---------------------------------------------------------------------------


def render_tom(
    num_samples: int,
    sample_rate: int,
    pitch: float = 100.0,
    decay: float = 0.2,
    drive: float = 1.5,
) -> AudioArray:
    """Render a tom drum with pitch envelope and tube saturation.

    A sine body sweeps from ``pitch * 2`` down to *pitch* over 15 ms,
    followed by a moderate exponential decay.  A light noise component adds
    attack texture.  Tube saturation provides warmth.  Varying *pitch*
    produces low toms (~80 Hz), mid toms (~120 Hz), and high toms (~180 Hz).

    Parameters
    ----------
    num_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.
    pitch:
        Fundamental frequency in Hz.
    decay:
        Amplitude decay in seconds.
    drive:
        Tube saturation amount.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 tom signal.
    """
    # -- Sine body with pitch sweep -----------------------------------------
    sweep_samples = int(0.015 * sample_rate)  # 15 ms
    body = _pitch_envelope_phase(
        start_freq=pitch * 2.0,
        end_freq=pitch,
        sweep_samples=sweep_samples,
        hold_freq=pitch,
        total_samples=num_samples,
        sample_rate=sample_rate,
    )
    body_env = _exp_decay(num_samples, decay, sample_rate)
    # Fast attack
    attack_n = max(1, int(0.0005 * sample_rate))
    attack_ramp = np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    body_env[:attack_n] *= attack_ramp
    body = apply_envelope(body, body_env)

    # -- Light noise for attack texture -------------------------------------
    noise_n = min(int(0.005 * sample_rate), num_samples)  # 5 ms
    noise = render_white_noise(noise_n)
    noise_env = _exp_decay(noise_n, 0.003, sample_rate)
    noise = noise * noise_env * 0.15

    noise_full = np.zeros(num_samples, dtype=np.float32)
    noise_full[:noise_n] = noise

    # -- Mix and saturate ---------------------------------------------------
    mix = (body + noise_full).astype(np.float32)

    if drive > 0.0:
        mix = tube_saturation(mix, drive=drive)

    # Highpass to remove DC
    mix = _highpass(mix, 30.0, sample_rate, order=2)

    # Normalise
    peak = np.max(np.abs(mix))
    if peak > 0.0:
        mix = mix / peak

    return mix.astype(np.float32)


# ---------------------------------------------------------------------------
# 8. Rimshot
# ---------------------------------------------------------------------------


def render_rimshot(
    num_samples: int,
    sample_rate: int,
    freq: float = 800.0,
    decay: float = 0.03,
) -> AudioArray:
    """Render a rimshot -- a very short, bright, snappy transient.

    Combines bandpassed noise with a sine at *freq*, shaped by an extremely
    fast exponential decay.  Hard clipping adds extra snap.

    Parameters
    ----------
    num_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.
    freq:
        Fundamental click frequency in Hz.
    decay:
        Amplitude decay in seconds (very short).

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 rimshot signal.
    """
    # -- Sine click ---------------------------------------------------------
    sine, _ = render_sine(freq, num_samples, sample_rate)

    # -- Bandpassed noise for texture ---------------------------------------
    noise = render_white_noise(num_samples)
    noise = _bandpass(noise, 500.0, 6000.0, sample_rate, order=3)

    # -- Mix and envelope ---------------------------------------------------
    mix = (sine * 0.5 + noise * 0.5).astype(np.float32)

    env = _exp_decay(num_samples, decay, sample_rate)
    # Instant attack
    mix = apply_envelope(mix, env)

    # -- Hard clip for snap -------------------------------------------------
    mix = hard_clip(mix, threshold=0.5)

    # Highpass
    mix = _highpass(mix, 200.0, sample_rate, order=2)

    # Normalise
    peak = np.max(np.abs(mix))
    if peak > 0.0:
        mix = mix / peak

    return mix.astype(np.float32)


# ---------------------------------------------------------------------------
# 9. Cowbell
# ---------------------------------------------------------------------------


def render_cowbell(
    num_samples: int,
    sample_rate: int,
    freq1: float = 560.0,
    freq2: float = 845.0,
    decay: float = 0.15,
) -> AudioArray:
    """Render an 808-style cowbell from two inharmonic sine oscillators.

    Two sines at *freq1* and *freq2* are summed and hard-clipped to produce
    the characteristic square-ish 808 cowbell timbre.  An exponential decay
    envelope and bandpass filtering shape the result.

    Parameters
    ----------
    num_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.
    freq1:
        First oscillator frequency in Hz.
    freq2:
        Second oscillator frequency in Hz.
    decay:
        Amplitude decay in seconds.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 cowbell signal.
    """
    # -- Two inharmonic sines -----------------------------------------------
    osc1, _ = render_sine(freq1, num_samples, sample_rate)
    osc2, _ = render_sine(freq2, num_samples, sample_rate)
    mix = (osc1.astype(np.float64) + osc2.astype(np.float64)) * 0.5

    # -- Hard clip for the square-ish 808 character -------------------------
    mix_f32 = mix.astype(np.float32)
    mix_f32 = hard_clip(mix_f32, threshold=0.4)

    # -- Exponential decay envelope -----------------------------------------
    env = _exp_decay(num_samples, decay, sample_rate)
    # Two-stage envelope: initial fast dip then slower tail (808-style)
    # Brief initial burst at full level for ~10ms, then decay
    burst_n = min(int(0.010 * sample_rate), num_samples)
    env[:burst_n] = 1.0
    mix_f32 = apply_envelope(mix_f32, env)

    # -- Bandpass around the fundamental frequencies ------------------------
    low_cutoff = min(freq1, freq2) * 0.7
    high_cutoff = max(freq1, freq2) * 1.5
    mix_f32 = _bandpass(mix_f32, low_cutoff, high_cutoff, sample_rate, order=2)

    # Normalise
    peak = np.max(np.abs(mix_f32))
    if peak > 0.0:
        mix_f32 = mix_f32 / peak

    return mix_f32.astype(np.float32)


# ---------------------------------------------------------------------------
# 10. DrumKit -- MIDI note to synthesis mapper
# ---------------------------------------------------------------------------


class DrumKit:
    """Maps MIDI note numbers to drum synthesis functions.

    Follows General MIDI drum map conventions so that patterns authored
    with standard MIDI drum note assignments produce the expected sounds.

    Default mapping
    ---------------
    ======  ==================================
    Note    Sound
    ======  ==================================
    35, 36  Kick (808)
    37      Rimshot
    38, 40  Snare
    41      Low floor tom
    43      High floor tom
    44      Pedal hi-hat (very short closed)
    45      Low tom
    42      Closed hi-hat
    46      Open hi-hat
    47      Low-mid tom
    48      High-mid tom
    49      Crash cymbal (long open hat)
    51      Ride cymbal (long closed hat)
    56      Cowbell
    ======  ==================================

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz for all rendered audio.
    """

    def __init__(self, sample_rate: int = 44100) -> None:
        self._sample_rate = sample_rate
        self._map: dict[int, tuple[Callable[..., AudioArray], dict]] = {}
        self._build_default_map()

    # -- map management ----------------------------------------------------

    def _build_default_map(self) -> None:
        """Populate the default General MIDI drum map."""
        sr = self._sample_rate

        # Kick 808
        kick_808_kw: dict = dict(pitch=45.0, decay=0.5, drive=2.0, click=0.3)
        self._map[35] = (render_kick_808, kick_808_kw)
        self._map[36] = (render_kick_808, kick_808_kw)

        # Rimshot
        self._map[37] = (render_rimshot, dict(freq=800.0, decay=0.03))

        # Snare
        snare_kw: dict = dict(tone_freq=200.0, tone_decay=0.08,
                              noise_decay=0.15, noise_color="white", drive=1.5)
        self._map[38] = (render_snare, snare_kw)
        self._map[40] = (render_snare, snare_kw)

        # Toms (low to high)
        self._map[41] = (render_tom, dict(pitch=80.0, decay=0.25, drive=1.5))
        self._map[43] = (render_tom, dict(pitch=100.0, decay=0.22, drive=1.5))
        self._map[45] = (render_tom, dict(pitch=120.0, decay=0.20, drive=1.5))
        self._map[47] = (render_tom, dict(pitch=150.0, decay=0.18, drive=1.5))
        self._map[48] = (render_tom, dict(pitch=180.0, decay=0.15, drive=1.5))

        # Closed hi-hat
        self._map[42] = (render_hihat_closed, dict(freq=8000.0, decay=0.05,
                                                    tone_mix=0.3))

        # Pedal hi-hat (very short closed)
        self._map[44] = (render_hihat_closed, dict(freq=8000.0, decay=0.02,
                                                    tone_mix=0.3))

        # Open hi-hat
        self._map[46] = (render_hihat_open, dict(freq=8000.0, decay=0.3,
                                                  tone_mix=0.3))

        # Crash cymbal (open hat with longer decay)
        self._map[49] = (render_hihat_open, dict(freq=7000.0, decay=0.8,
                                                  tone_mix=0.4))

        # Ride cymbal (closed hat style with longer decay and lower freq)
        self._map[51] = (render_hihat_closed, dict(freq=6000.0, decay=0.2,
                                                    tone_mix=0.5))

        # Cowbell
        self._map[56] = (render_cowbell, dict(freq1=560.0, freq2=845.0,
                                              decay=0.15))

    def set_sound(self, note: int, render_fn: Callable[..., AudioArray],
                  kwargs: dict | None = None) -> None:
        """Assign a custom render function to a MIDI note number.

        Parameters
        ----------
        note:
            MIDI note number (0--127).
        render_fn:
            A callable with signature
            ``(num_samples, sample_rate, **kwargs) -> AudioArray``.
        kwargs:
            Extra keyword arguments passed to *render_fn*.
        """
        self._map[note] = (render_fn, kwargs or {})

    # -- rendering ---------------------------------------------------------

    def render_hit(self, note: int, velocity: int,
                   num_samples: int) -> AudioArray:
        """Render a single drum hit for the given MIDI note.

        Parameters
        ----------
        note:
            MIDI note number selecting the drum sound.
        velocity:
            Hit velocity (0--127).  Scales the output amplitude linearly
            as ``velocity / 127``.
        num_samples:
            Output buffer length in samples.

        Returns
        -------
        AudioArray
            ``(num_samples,)`` float32 drum hit, or silence for unmapped
            notes.
        """
        if note not in self._map:
            return np.zeros(num_samples, dtype=np.float32)

        render_fn, kwargs = self._map[note]
        audio = render_fn(num_samples=num_samples,
                          sample_rate=self._sample_rate, **kwargs)

        # Velocity scaling
        vel_scale = float(np.clip(velocity, 0, 127)) / 127.0
        audio = audio * vel_scale

        return audio.astype(np.float32)

    def render_pattern(self, notes: list[Note], total_samples: int,
                       bpm: float) -> AudioArray:
        """Render a full drum pattern by placing hits into a buffer.

        Each :class:`~engine.core.types.Note` is interpreted as a drum event:

        - ``pitch`` selects the drum sound via the MIDI note map.
        - ``start`` is the onset time in beats.
        - ``duration`` determines the maximum length of the rendered hit.
        - ``velocity`` scales amplitude.

        Parameters
        ----------
        notes:
            Sequence of drum note events.
        total_samples:
            Length of the output buffer in samples.
        bpm:
            Tempo in beats per minute, used to convert beat positions to
            sample offsets.

        Returns
        -------
        AudioArray
            ``(total_samples,)`` float32 mixed drum pattern.
        """
        out = np.zeros(total_samples, dtype=np.float64)
        beats_to_seconds = 60.0 / bpm

        for n in notes:
            start_sample = int(n.start * beats_to_seconds * self._sample_rate)
            if start_sample >= total_samples:
                continue

            hit_duration_sec = n.duration * beats_to_seconds
            hit_samples = int(hit_duration_sec * self._sample_rate)
            hit_samples = min(hit_samples, total_samples - start_sample)
            if hit_samples <= 0:
                continue

            hit = self.render_hit(n.pitch, n.velocity, hit_samples)
            end_sample = start_sample + len(hit)
            end_sample = min(end_sample, total_samples)
            copy_n = end_sample - start_sample
            if copy_n > 0:
                out[start_sample:end_sample] += hit[:copy_n].astype(np.float64)

        # Soft limit to prevent clipping from overlapping hits
        peak = np.max(np.abs(out))
        if peak > 1.0:
            out = np.tanh(out / peak * 1.5) / np.tanh(1.5)

        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 11. Factory -- aggressive heavy kit
# ---------------------------------------------------------------------------


def create_heavy_kit(sample_rate: int = 44100) -> DrumKit:
    """Create a DrumKit with aggressive settings for metal and dubstep.

    Compared to the default kit, the heavy kit features:

    - Higher drive / saturation on kicks and toms
    - More prominent click transients on kicks
    - Shorter, punchier decays on most sounds
    - Brighter snare with more noise and saturation
    - Tighter hi-hats

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    DrumKit
        A kit tuned for aggressive, heavy production.
    """
    kit = DrumKit(sample_rate=sample_rate)

    # Override with heavier settings

    # Kick: more drive, more click, slightly shorter decay
    heavy_kick_kw: dict = dict(pitch=42.0, decay=0.4, drive=4.0, click=0.7)
    kit.set_sound(35, render_kick_808, heavy_kick_kw)
    kit.set_sound(36, render_kick_808, heavy_kick_kw)

    # Rimshot: brighter, snappier
    kit.set_sound(37, render_rimshot, dict(freq=1000.0, decay=0.02))

    # Snare: more drive, brighter noise, shorter tone for snap
    heavy_snare_kw: dict = dict(tone_freq=220.0, tone_decay=0.06,
                                noise_decay=0.12, noise_color="white",
                                drive=3.0)
    kit.set_sound(38, render_snare, heavy_snare_kw)
    kit.set_sound(40, render_snare, heavy_snare_kw)

    # Toms: more drive, tighter decay
    kit.set_sound(41, render_tom, dict(pitch=75.0, decay=0.18, drive=3.0))
    kit.set_sound(43, render_tom, dict(pitch=95.0, decay=0.16, drive=3.0))
    kit.set_sound(45, render_tom, dict(pitch=115.0, decay=0.14, drive=3.0))
    kit.set_sound(47, render_tom, dict(pitch=145.0, decay=0.12, drive=3.0))
    kit.set_sound(48, render_tom, dict(pitch=175.0, decay=0.10, drive=3.0))

    # Closed hi-hat: tighter
    kit.set_sound(42, render_hihat_closed, dict(freq=9000.0, decay=0.03,
                                                tone_mix=0.35))

    # Pedal hi-hat: extra tight
    kit.set_sound(44, render_hihat_closed, dict(freq=9000.0, decay=0.015,
                                                tone_mix=0.35))

    # Open hi-hat: slightly shorter sizzle
    kit.set_sound(46, render_hihat_open, dict(freq=9000.0, decay=0.2,
                                              tone_mix=0.35))

    # Crash: aggressive
    kit.set_sound(49, render_hihat_open, dict(freq=7500.0, decay=0.6,
                                              tone_mix=0.45))

    # Ride: tighter
    kit.set_sound(51, render_hihat_closed, dict(freq=6500.0, decay=0.15,
                                                tone_mix=0.55))

    # Cowbell: same frequencies, shorter decay
    kit.set_sound(56, render_cowbell, dict(freq1=560.0, freq2=845.0,
                                           decay=0.10))

    return kit


# ---------------------------------------------------------------------------
# 12. Sample-based kit factory
# ---------------------------------------------------------------------------


def create_sample_kit(
    sample_dir: Path | str,
    sample_rate: int = 44100,
) -> "SampleDrumKit":
    """Create a :class:`~engine.synthesis.sample_player.SampleDrumKit` backed
    by WAV files from *sample_dir*.

    This is a convenience factory that makes it easy to swap between the
    synthesised :class:`DrumKit` and sample-based playback.  The returned
    object has the same ``render_hit`` and ``render_pattern`` interface.

    Parameters
    ----------
    sample_dir:
        Path to a directory of WAV files (e.g. ``samples/808``).
        See :meth:`~engine.synthesis.sample_player.SampleDrumKit.from_directory`
        for expected file naming conventions.
    sample_rate:
        Output sample rate in Hz.

    Returns
    -------
    SampleDrumKit
        A drum kit loaded from the sample directory.

    Examples
    --------
    ::

        from engine.synthesis.drums import create_sample_kit

        kit = create_sample_kit("samples/808")
        hit = kit.render_hit(36, velocity=120)
    """
    # Import here to avoid circular imports and keep the synthesised
    # DrumKit importable without soundfile installed.
    from engine.synthesis.sample_player import SampleDrumKit

    return SampleDrumKit.from_directory(
        directory=Path(sample_dir),
        sample_rate=sample_rate,
    )
