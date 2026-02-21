"""Parameterized bass sound design presets for heavy production.

Provides ready-to-use patch functions that combine oscillators, filters,
envelopes, and waveshaping into complete bass timbres inspired by
Korn-era nu-metal and Skrillex-era dubstep/brostep production.

Each ``render_*`` function accepts a fundamental frequency, buffer length,
and sample rate (plus patch-specific parameters) and returns a mono
``AudioArray`` (float32).  The patches are designed to be layered, enveloped,
and mixed via the higher-level :class:`~engine.synthesis.engine.SynthEngine`.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal as scipy_signal

try:
    import numba as nb
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

from engine.core.types import AudioArray
from engine.synthesis.oscillators import (
    render_fm,
    render_lfo,
    render_lfo_tempo_synced,
    render_saw,
    render_sine,
    render_supersaw,
    render_white_noise,
)
from engine.synthesis.wavetable import (
    WavetableOscillator,
    wt_basic,
    wt_vocal,
    wt_warm,
)
from engine.synthesis.waveshaping import (
    foldback_distortion,
    multiband_distortion,
    soft_clip,
    tube_saturation,
)
from engine.effects.spatial import Chorus, PlateReverb
from engine.synthesis.filters import MoogLadder, SVFilter, UnisonEngine


# ---------------------------------------------------------------------------
# Vowel formant table
# ---------------------------------------------------------------------------

VOWEL_FORMANTS: dict[str, list[float]] = {
    "a": [800, 1200, 2500],
    "e": [400, 2000, 2600],
    "i": [300, 2300, 3000],
    "o": [500, 800, 2300],
    "u": [350, 600, 2500],
}
"""Vowel formant centre frequencies (F1, F2, F3) in Hz.

Approximate values for a male vocal tract, useful for growl bass and
talking bass patches that emulate the Skrillex "yah-wah" aesthetic.
"""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _analog_drift(
    num_samples: int,
    sample_rate: int,
    max_cents: float = 2.0,
    rate_hz: float = 3.0,
) -> np.ndarray:
    """Generate slow brownian pitch drift to simulate analog oscillator instability.

    Returns a per-sample frequency multiplier array (centered around 1.0)
    that drifts by up to *max_cents* at a rate below *rate_hz*.

    Parameters
    ----------
    num_samples:
        Length of the output array.
    sample_rate:
        Sample rate in Hz.
    max_cents:
        Maximum drift magnitude in cents.
    rate_hz:
        Maximum drift rate in Hz (brownian noise is lowpassed here).

    Returns
    -------
    np.ndarray
        ``(num_samples,)`` float64 frequency multiplier (1.0 ± drift).
    """
    # Generate white noise then lowpass to get slow brownian movement
    rng = np.random.RandomState(hash(num_samples) & 0xFFFFFFFF)
    noise = rng.randn(num_samples).astype(np.float64)

    # One-pole lowpass at rate_hz
    alpha = 1.0 - math.exp(-2.0 * math.pi * rate_hz / sample_rate)
    filtered = np.empty(num_samples, dtype=np.float64)
    y = 0.0
    for i in range(num_samples):
        y += alpha * (noise[i] - y)
        filtered[i] = y

    # Normalize to [-1, 1] then scale to cents
    peak = np.max(np.abs(filtered))
    if peak > 0:
        filtered /= peak

    cents = filtered * max_cents
    return np.power(2.0, cents / 1200.0)


def _formant_filter(
    audio: AudioArray,
    sample_rate: int,
    formants: list[float],
    bandwidths: list[float] | None = None,
) -> AudioArray:
    """Apply a parallel bank of bandpass filters at vowel formant frequencies.

    Each formant band is rendered independently through a second-order
    Butterworth bandpass filter and the results are summed with a
    -3 dB-per-formant roll-off so that higher formants contribute
    progressively less energy (matching natural vocal resonance curves).

    Parameters
    ----------
    audio:
        Input signal (mono, float32).
    sample_rate:
        Sample rate in Hz.
    formants:
        Centre frequencies for each formant band, e.g. ``[800, 1200, 2500]``.
    bandwidths:
        Per-formant Q factors.  If *None*, a default Q of 8 is used for
        every band.

    Returns
    -------
    AudioArray
        Filtered signal (same length as *audio*).
    """
    nyquist = sample_rate / 2.0
    if bandwidths is None:
        bandwidths = [8.0] * len(formants)

    out = np.zeros(len(audio), dtype=np.float64)
    gain = 1.0  # first formant at unity

    for centre_hz, q in zip(formants, bandwidths):
        # Bandwidth in Hz derived from Q: BW = f_c / Q
        bw = centre_hz / q
        low = (centre_hz - bw / 2.0) / nyquist
        high = (centre_hz + bw / 2.0) / nyquist

        # Clamp to valid Butterworth range (0, 1)
        low = max(low, 1e-6)
        high = min(high, 1.0 - 1e-6)

        if low >= high:
            gain *= 10.0 ** (-3.0 / 20.0)
            continue

        sos = scipy_signal.butter(2, [low, high], btype="band", output="sos")
        filtered = scipy_signal.sosfilt(sos, audio)
        out += filtered * gain

        # -3 dB per successive formant
        gain *= 10.0 ** (-3.0 / 20.0)

    # Peak-normalise to avoid clipping when many bands sum together
    peak = np.max(np.abs(out))
    if peak > 0.0:
        out /= peak

    return out.astype(np.float32)


def _svf_lowpass_loop_py(src, cutoff_arr, res, sample_rate, num_samples):
    """Per-sample SVF lowpass with modulated cutoff — Python fallback."""
    out = np.empty(num_samples, dtype=np.float64)
    lp = 0.0
    bp = 0.0
    q = 1.0 - res
    pi = math.pi
    for i in range(num_samples):
        f = 2.0 * math.sin(pi * cutoff_arr[i] / sample_rate)
        if f > 0.95:
            f = 0.95
        hp = src[i] - lp - q * bp
        bp += f * hp
        lp += f * bp
        hp = src[i] - lp - q * bp
        bp += f * hp
        lp += f * bp
        out[i] = lp
    return out


if _HAS_NUMBA:
    @nb.njit(cache=True)
    def _svf_lowpass_loop_jit(src, cutoff_arr, res, sample_rate, num_samples):
        out = np.empty(num_samples, dtype=np.float64)
        lp = 0.0
        bp = 0.0
        q = 1.0 - res
        pi = math.pi
        for i in range(num_samples):
            f = 2.0 * math.sin(pi * cutoff_arr[i] / sample_rate)
            if f > 0.95:
                f = 0.95
            hp = src[i] - lp - q * bp
            bp += f * hp
            lp += f * bp
            hp = src[i] - lp - q * bp
            bp += f * hp
            lp += f * bp
            out[i] = lp
        return out

    _svf_lowpass_loop = _svf_lowpass_loop_jit
else:
    _svf_lowpass_loop = _svf_lowpass_loop_py


def _one_pole_lowpass(audio: AudioArray, cutoff_hz: float, sample_rate: int) -> AudioArray:
    """Apply a simple one-pole lowpass filter.

    The coefficient is derived from the RC time constant:
    ``alpha = 1 - exp(-2 * pi * cutoff / sr)``.  Cheap but effective for
    gentle high-frequency roll-off on bass patches.

    Parameters
    ----------
    audio:
        Input signal.
    cutoff_hz:
        -3 dB cutoff frequency in Hz.
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    AudioArray
        Low-passed signal.
    """
    alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff_hz / sample_rate)
    out = np.empty(len(audio), dtype=np.float64)
    y = 0.0
    for i in range(len(audio)):
        y += alpha * (float(audio[i]) - y)
        out[i] = y
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Reese bass
# ---------------------------------------------------------------------------


def render_reese(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    detune_cents: float = 15.0,
    lfo_rate: float = 0.3,
) -> AudioArray:
    """Render a rich Reese bass -- detuned saws + wavetable layer + chorus.

    The Reese bass (named after Kevin Saunderson's *"Just Want Another
    Chance"*) is the foundation of drum-and-bass and dubstep sub-bass.
    Two sawtooth oscillators are detuned by *detune_cents* and a slow
    LFO further modulates the second oscillator's pitch to produce the
    characteristic thick, phasing, underwater movement.

    Enhanced with a wavetable layer using slow position modulation for
    timbral evolution and subtle chorus for stereo richness.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz (typically 30--80 Hz for sub-bass).
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    detune_cents:
        Static detune offset for the second oscillator in cents.
    lfo_rate:
        Rate of the slow pitch-modulation LFO in Hz.

    Returns
    -------
    AudioArray
        Mono float32 audio with thick phasing character.
    """
    # Analog drift on both oscillators for natural movement
    drift1 = _analog_drift(num_samples, sample_rate, max_cents=2.0, rate_hz=3.0)
    drift2 = _analog_drift(num_samples, sample_rate, max_cents=2.5, rate_hz=2.5)

    # Primary oscillator with drift
    freq1_arr = freq * drift1
    osc1, _ = render_saw(freq1_arr, num_samples, sample_rate)

    # LFO modulates the second oscillator's pitch around the detuned centre.
    lfo, _ = render_lfo(lfo_rate, num_samples, sample_rate, shape="sine", depth=1.0)
    lfo_cents = detune_cents + lfo * 5.0

    # Convert per-sample cents offset into a frequency array (with drift)
    freq2_arr = freq * np.power(2.0, lfo_cents / 1200.0).astype(np.float64) * drift2

    # Second oscillator -- render_saw accepts a per-sample freq array
    osc2, _ = render_saw(freq2_arr, num_samples, sample_rate)

    # Wavetable layer for timbral depth -- slow position sweep adds
    # spectral movement that raw saws cannot provide.
    wt = wt_warm()
    wt_osc = WavetableOscillator(wt, sample_rate=sample_rate)
    pos_lfo, _ = render_lfo(lfo_rate * 0.7, num_samples, sample_rate, shape="triangle", depth=1.0)
    wt_pos = ((pos_lfo + 1.0) * 0.5 * 0.4).astype(np.float32)  # sweep 0 .. 0.4 (warm zone)
    wt_audio = wt_osc.render(freq, num_samples, position=wt_pos)

    # Three-way mix: saws provide body, wavetable adds harmonic evolution
    mixed = (
        osc1.astype(np.float64) * 0.35
        + osc2.astype(np.float64) * 0.35
        + wt_audio.astype(np.float64) * 0.30
    )

    # Gentle lowpass at ~2500 Hz to remove harsh top end
    mixed_f32 = mixed.astype(np.float32)
    filtered = _one_pole_lowpass(mixed_f32, 2500.0, sample_rate)

    # Tube saturation for warmth
    saturated = tube_saturation(filtered, drive=1.8)

    # Subtle chorus for width and richness (collapse to mono for output)
    chorus = Chorus(sample_rate, num_voices=3, rate_hz=0.6, depth_ms=2.0, delay_ms=6.0, mix=0.25)
    stereo = chorus.process(saturated)
    # Mix down to mono (sum L+R, normalise)
    mono = (stereo[0].astype(np.float64) + stereo[1].astype(np.float64)) * 0.5

    peak = np.max(np.abs(mono))
    if peak > 0.0:
        mono /= peak

    return mono.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Growl bass
# ---------------------------------------------------------------------------


def render_growl(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    vowel: str = "a",
    lfo_rate: float = 3.0,
    lfo_depth: float = 0.8,
) -> AudioArray:
    """Render a Skrillex-style growl bass using formant filtering.

    A harmonically rich source (supersaw + vocal wavetable layer) is
    pushed through a formant filter bank that emulates vowel resonances.
    An LFO crossfades between the target vowel and the next vowel in
    the ``VOWEL_FORMANTS`` table to produce the signature "yah-wah"
    movement.  Multiband distortion adds aggression.

    Enhanced with a vocal wavetable layer for richer harmonic base and
    wider Q formant filters for more resonant filtering.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    vowel:
        Starting vowel character (key into :data:`VOWEL_FORMANTS`).
    lfo_rate:
        Rate of the vowel-morph LFO in Hz.
    lfo_depth:
        Depth of the vowel-morph crossfade (0.0 = static, 1.0 = full morph).

    Returns
    -------
    AudioArray
        Aggressive growl bass audio.

    Raises
    ------
    ValueError
        If *vowel* is not a key in :data:`VOWEL_FORMANTS`.
    """
    if vowel not in VOWEL_FORMANTS:
        raise ValueError(
            f"Unknown vowel {vowel!r}. "
            f"Available: {sorted(VOWEL_FORMANTS)}"
        )

    # Harmonically rich source -- supersaw provides density
    supersaw_audio, _ = render_supersaw(
        freq, num_samples, sample_rate, num_voices=7, detune_amount=0.35
    )

    # Vocal wavetable layer for richer harmonic content
    wt = wt_vocal()
    wt_osc = WavetableOscillator(wt, sample_rate=sample_rate)
    # LFO sweeps through vowel-like spectra in the wavetable
    pos_lfo, _ = render_lfo(lfo_rate * 0.5, num_samples, sample_rate, shape="triangle", depth=1.0)
    wt_pos = ((pos_lfo + 1.0) * 0.5).astype(np.float32)
    wt_audio = wt_osc.render(freq, num_samples, position=wt_pos)

    # Blend supersaw and wavetable for a denser harmonic base
    source = (
        supersaw_audio.astype(np.float64) * 0.6
        + wt_audio.astype(np.float64) * 0.4
    ).astype(np.float32)

    # Pre-distort the source lightly for extra harmonic density
    source = soft_clip(source, drive=2.0)

    # Determine vowel pair for crossfade
    vowel_keys = list(VOWEL_FORMANTS.keys())
    idx_a = vowel_keys.index(vowel)
    idx_b = (idx_a + 1) % len(vowel_keys)
    formants_a = VOWEL_FORMANTS[vowel_keys[idx_a]]
    formants_b = VOWEL_FORMANTS[vowel_keys[idx_b]]

    # Filter source through both vowel positions -- tighter Q for more
    # resonant, vocal-like character
    filtered_a = _formant_filter(source, sample_rate, formants_a, bandwidths=[10.0, 10.0, 8.0])
    filtered_b = _formant_filter(source, sample_rate, formants_b, bandwidths=[10.0, 10.0, 8.0])

    # LFO drives a crossfade between the two vowel shapes.
    lfo, _ = render_lfo(lfo_rate, num_samples, sample_rate, shape="sine", depth=1.0)
    blend = ((lfo + 1.0) * 0.5 * lfo_depth).astype(np.float64)

    mixed = (
        filtered_a.astype(np.float64) * (1.0 - blend)
        + filtered_b.astype(np.float64) * blend
    ).astype(np.float32)

    # Multiband distortion -- heavy on the mids for that brostep aggression
    return multiband_distortion(
        mixed,
        sample_rate,
        sub_drive=1.5,
        mid_drive=12.0,
        top_drive=5.0,
    )


# ---------------------------------------------------------------------------
# 3. Screech bass
# ---------------------------------------------------------------------------


def render_screech(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    mod_index: float = 12.0,
    feedback: float = 0.3,
) -> AudioArray:
    """Render a harsh metallic screech bass via FM synthesis.

    Uses a 3:1 modulator-to-carrier ratio with a very high modulation
    index to produce extreme, inharmonic spectral content.  Foldback
    distortion and aggressive tube saturation pile on additional
    aliasing-like artefacts and harmonic density.

    Parameters
    ----------
    freq:
        Fundamental (carrier) frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    mod_index:
        FM modulation index (beta).  Values above 10 produce extreme
        metallic textures.
    feedback:
        Amount of carrier-to-modulator feedback (0.0--1.0).  Higher
        values add chaotic, noisy character.

    Returns
    -------
    AudioArray
        Metallic screech bass audio.
    """
    # Primary FM tone -- 3:1 ratio for harsh odd harmonics
    fm_audio, _ = render_fm(
        carrier_freq=freq,
        mod_freq=freq * 3.0,
        mod_index=mod_index,
        num_samples=num_samples,
        sample_rate=sample_rate,
    )

    # Simulate operator feedback by adding a second FM pass whose
    # modulator is driven by the first FM output, scaled by feedback.
    if feedback > 0.0:
        t = np.arange(num_samples, dtype=np.float64) / sample_rate
        feedback_mod = fm_audio.astype(np.float64) * feedback * mod_index * 0.5
        carrier_phase = 2.0 * np.pi * freq * t + feedback_mod
        fm_feedback = np.sin(carrier_phase).astype(np.float32)
        # Blend original FM with feedback FM
        fm_audio = (
            fm_audio.astype(np.float64) * 0.6
            + fm_feedback.astype(np.float64) * 0.4
        ).astype(np.float32)

    # Foldback distortion for aliasing-like artifacts
    folded = foldback_distortion(fm_audio, threshold=0.4)

    # Highpass filter at ~200 Hz to remove muddy low end
    nyquist = sample_rate / 2.0
    hp_cutoff = min(200.0 / nyquist, 1.0 - 1e-6)
    sos_hp = scipy_signal.butter(4, hp_cutoff, btype="high", output="sos")
    highpassed = scipy_signal.sosfilt(sos_hp, folded).astype(np.float32)

    # Aggressive tube saturation
    return tube_saturation(highpassed, drive=5.0)


# ---------------------------------------------------------------------------
# 4. Wobble bass
# ---------------------------------------------------------------------------


def render_wobble(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    wobble_rate: float = 2.0,
    resonance: float = 0.7,
) -> AudioArray:
    """Render a classic dubstep wobble bass with LFO-modulated lowpass.

    A supersaw oscillator is filtered through a resonant lowpass whose
    cutoff sweeps between 200 Hz and 4000 Hz at *wobble_rate* Hz.  The
    filter is implemented as a per-sample one-pole lowpass with resonance
    feedback, giving the squelchy, rubbery character that defined early
    dubstep (Caspa, Rusko, early Skrillex).

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    wobble_rate:
        LFO rate in Hz controlling the filter sweep.
    resonance:
        Filter resonance (0.0 = no feedback, 0.95 = self-oscillating).
        Clamped to [0.0, 0.95] for stability.

    Returns
    -------
    AudioArray
        Wobble bass audio with characteristic filter movement.
    """
    # Rich harmonic source
    source, _ = render_supersaw(freq, num_samples, sample_rate, num_voices=7, detune_amount=0.2)

    # Generate LFO to modulate filter cutoff
    lfo, _ = render_lfo(wobble_rate, num_samples, sample_rate, shape="sine", depth=1.0)

    # Map LFO [-1, 1] -> cutoff [200, 4000] Hz (exponential mapping for
    # perceptually even sweep)
    cutoff_min = 200.0
    cutoff_max = 4000.0
    log_min = math.log2(cutoff_min)
    log_max = math.log2(cutoff_max)
    lfo_norm = (lfo.astype(np.float64) + 1.0) * 0.5  # [0, 1]
    cutoff_arr = np.power(2.0, log_min + (log_max - log_min) * lfo_norm)

    # Clamp resonance
    res = float(np.clip(resonance, 0.0, 0.95))

    src = source.astype(np.float64)
    out = _svf_lowpass_loop(src, cutoff_arr, res, sample_rate, num_samples)

    # Peak normalise the filter output
    peak = np.max(np.abs(out))
    if peak > 0.0:
        out /= peak

    filtered = out.astype(np.float32)

    # Post-filter saturation for grit
    return tube_saturation(filtered, drive=2.0)


# ---------------------------------------------------------------------------
# 5. Talking bass
# ---------------------------------------------------------------------------


def render_talking_bass(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    vowel_sequence: str = "aeiou",
    rate: float = 2.0,
) -> AudioArray:
    """Render an animated formant bass that morphs through vowel sounds.

    The same formant-filter approach as :func:`render_growl`, but here the
    bass smoothly cycles through an arbitrary sequence of vowels using
    cosine interpolation between adjacent formant sets.  At *rate* Hz the
    sequence wraps around, producing a continuously talking, vowel-shifting
    bass line.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    vowel_sequence:
        String of vowel characters to cycle through, e.g. ``"aeiou"``
        or ``"aoao"``.  Each character must be a key in
        :data:`VOWEL_FORMANTS`.
    rate:
        Speed at which the sequence is traversed, in full cycles per
        second.

    Returns
    -------
    AudioArray
        Talking bass audio that morphs through the vowel sequence.

    Raises
    ------
    ValueError
        If any character in *vowel_sequence* is not a key in
        :data:`VOWEL_FORMANTS`.
    """
    for ch in vowel_sequence:
        if ch not in VOWEL_FORMANTS:
            raise ValueError(
                f"Unknown vowel {ch!r} in sequence. "
                f"Available: {sorted(VOWEL_FORMANTS)}"
            )

    n_vowels = len(vowel_sequence)
    if n_vowels == 0:
        raise ValueError("vowel_sequence must not be empty")

    # Pre-render the source once
    source, _ = render_supersaw(freq, num_samples, sample_rate, num_voices=7, detune_amount=0.3)

    # Pre-render the formant-filtered source for each unique vowel in the
    # sequence so we can interpolate between them per-sample.
    vowel_filtered: dict[str, AudioArray] = {}
    for ch in set(vowel_sequence):
        vowel_filtered[ch] = _formant_filter(source, sample_rate, VOWEL_FORMANTS[ch])

    # Build a per-sample position that sweeps through the vowel sequence.
    # position goes from 0 to n_vowels over one full cycle of the rate.
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    position = np.mod(t * rate * n_vowels, float(n_vowels))

    # For each sample, determine the two adjacent vowels and a cosine
    # interpolation weight between them.
    idx_floor = np.floor(position).astype(int)
    frac = position - idx_floor
    idx_floor = np.mod(idx_floor, n_vowels)
    idx_ceil = np.mod(idx_floor + 1, n_vowels)

    # Cosine interpolation: smoother transitions than linear
    blend = 0.5 * (1.0 - np.cos(np.pi * frac))

    # Assemble the output by blending pre-filtered vowel audio
    out = np.zeros(num_samples, dtype=np.float64)
    for i in range(n_vowels):
        char_i = vowel_sequence[i]
        audio_i = vowel_filtered[char_i].astype(np.float64)

        # Mask where this vowel is the "floor" vowel
        mask_floor = idx_floor == i
        out[mask_floor] += audio_i[mask_floor] * (1.0 - blend[mask_floor])

        # Mask where this vowel is the "ceil" vowel
        mask_ceil = idx_ceil == i
        out[mask_ceil] += audio_i[mask_ceil] * blend[mask_ceil]

    # Normalise
    peak = np.max(np.abs(out))
    if peak > 0.0:
        out /= peak

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Dark lead -- for trap melodies
# ---------------------------------------------------------------------------


def render_dark_lead(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    attack_ms: float = 5.0,
    decay_ms: float = 300.0,
    brightness: float = 0.7,
) -> AudioArray:
    """Render a dark bell/pluck lead for trap melodies.

    Combines a detuned saw pair with a wavetable layer to create a full,
    harmonically rich tone.  A filter envelope sweeps the cutoff from
    bright to dark over each note, giving the characteristic dark pluck
    attack that decays into warmth.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    attack_ms:
        Filter envelope attack time in milliseconds.
    decay_ms:
        Filter envelope decay time in milliseconds.
    brightness:
        Controls the peak filter cutoff (0.0 = dark, 1.0 = very bright).

    Returns
    -------
    AudioArray
        Mono float32 dark lead audio.
    """
    # --- Layer 1: Detuned saw pair for body (with analog drift) ---
    detune_ratio = 2.0 ** (8.0 / 1200.0)  # 8 cents detune
    drift1 = _analog_drift(num_samples, sample_rate, max_cents=1.5, rate_hz=3.5)
    drift2 = _analog_drift(num_samples, sample_rate, max_cents=2.0, rate_hz=3.0)
    drift3 = _analog_drift(num_samples, sample_rate, max_cents=1.8, rate_hz=2.8)
    saw1, _ = render_saw(freq * drift1, num_samples, sample_rate)
    saw2, _ = render_saw(freq * detune_ratio * drift2, num_samples, sample_rate, phase=0.3)
    saw3, _ = render_saw(freq / detune_ratio * drift3, num_samples, sample_rate, phase=0.6)

    saw_mix = (
        saw1.astype(np.float64) * 0.4
        + saw2.astype(np.float64) * 0.3
        + saw3.astype(np.float64) * 0.3
    )

    # --- Layer 2: Wavetable for spectral character ---
    wt = wt_basic()
    wt_osc = WavetableOscillator(wt, sample_rate=sample_rate)
    # Static position in the triangle->saw zone for a rich, slightly digital texture
    wt_audio = wt_osc.render(freq, num_samples, position=0.45)

    # --- Layer 3: FM bell component for attack transient ---
    fm_audio, _ = render_fm(
        carrier_freq=freq,
        mod_freq=freq * 2.0,  # 2:1 ratio for bell-like harmonics
        mod_index=3.0,
        num_samples=num_samples,
        sample_rate=sample_rate,
    )

    # FM bell gets a fast decay envelope so it only contributes to the attack
    fm_env_samples = int(decay_ms * 2.0 * sample_rate / 1000.0)
    fm_env = np.zeros(num_samples, dtype=np.float64)
    if fm_env_samples > 0:
        t_env = np.linspace(0.0, 1.0, min(fm_env_samples, num_samples), dtype=np.float64)
        fm_env[:len(t_env)] = np.exp(-5.0 * t_env)
    fm_audio = fm_audio.astype(np.float64) * fm_env

    # --- Mix layers ---
    mixed = saw_mix * 0.45 + wt_audio.astype(np.float64) * 0.25 + fm_audio * 0.30

    # --- Filter envelope: bright attack decaying to dark ---
    # Build a per-sample cutoff envelope
    cutoff_peak = 1000.0 + 7000.0 * brightness  # 1000-8000 Hz
    cutoff_floor = 400.0 + 600.0 * brightness    # 400-1000 Hz
    attack_samples = max(1, int(attack_ms * sample_rate / 1000.0))
    decay_samples = max(1, int(decay_ms * sample_rate / 1000.0))

    cutoff_env = np.full(num_samples, cutoff_floor, dtype=np.float64)
    # Attack ramp
    if attack_samples < num_samples:
        cutoff_env[:attack_samples] = np.linspace(cutoff_floor, cutoff_peak, attack_samples)
    # Decay ramp (exponential)
    decay_end = min(attack_samples + decay_samples, num_samples)
    if decay_end > attack_samples:
        t_decay = np.linspace(0.0, 1.0, decay_end - attack_samples, dtype=np.float64)
        decay_curve = cutoff_peak + (cutoff_floor - cutoff_peak) * (1.0 - np.exp(-4.0 * t_decay))
        cutoff_env[attack_samples:decay_end] = decay_curve

    # Apply SVF lowpass with the cutoff envelope
    src = mixed
    out = np.empty(num_samples, dtype=np.float64)
    lp = 0.0
    bp = 0.0
    res = 0.3  # moderate resonance for a vocal quality at the cutoff peak

    for i in range(num_samples):
        fc = cutoff_env[i]
        f = 2.0 * math.sin(math.pi * min(fc, sample_rate * 0.49) / sample_rate)
        f = min(f, 0.95)
        q = 1.0 - res

        hp = src[i] - lp - q * bp
        bp += f * hp
        lp += f * bp

        hp = src[i] - lp - q * bp
        bp += f * hp
        lp += f * bp

        out[i] = lp

    # Amplitude envelope: fast attack, moderate decay, some sustain
    amp_env = np.ones(num_samples, dtype=np.float64)
    att_samp = max(1, int(3.0 * sample_rate / 1000.0))
    dec_samp = max(1, int(200.0 * sample_rate / 1000.0))
    sustain_level = 0.4

    if att_samp < num_samples:
        amp_env[:att_samp] = np.linspace(0.0, 1.0, att_samp)
    dec_end = min(att_samp + dec_samp, num_samples)
    if dec_end > att_samp:
        t_d = np.linspace(0.0, 1.0, dec_end - att_samp, dtype=np.float64)
        amp_env[att_samp:dec_end] = 1.0 + (sustain_level - 1.0) * (1.0 - np.exp(-4.0 * t_d))
    if dec_end < num_samples:
        amp_env[dec_end:] = sustain_level
    # Release tail
    rel_samp = max(1, int(num_samples * 0.15))
    if rel_samp > 0 and num_samples > rel_samp:
        amp_env[-rel_samp:] *= np.linspace(1.0, 0.0, rel_samp)

    out *= amp_env

    # Soft saturation for warmth
    out_f32 = out.astype(np.float32)
    out_f32 = tube_saturation(out_f32, drive=1.5)

    # Normalise
    peak = np.max(np.abs(out_f32))
    if peak > 0.0:
        out_f32 = out_f32 / peak

    return out_f32


# ---------------------------------------------------------------------------
# 7. Dark pad -- thick atmospheric pad for trap
# ---------------------------------------------------------------------------


def render_dark_pad(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    morph_rate: float = 0.15,
    reverb_decay: float = 2.5,
) -> AudioArray:
    """Render a thick atmospheric pad with wavetable morphing and reverb.

    Combines a slowly morphing wavetable with a detuned sine sub layer
    and chorus for width.  A long reverb tail creates the spacious,
    cinematic atmosphere typical of trap and ambient production.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    morph_rate:
        Rate of wavetable position morphing in Hz.
    reverb_decay:
        Reverb tail length in seconds.

    Returns
    -------
    AudioArray
        **Stereo** float32 atmospheric pad audio ``(2, num_samples)``.
    """
    # --- Layer 1: Slowly morphing warm wavetable with analog drift ---
    drift1 = _analog_drift(num_samples, sample_rate, max_cents=1.5, rate_hz=2.0)
    drift2 = _analog_drift(num_samples, sample_rate, max_cents=2.0, rate_hz=1.8)

    wt = wt_warm()
    wt_osc1 = WavetableOscillator(wt, sample_rate=sample_rate)
    # Slow triangle LFO sweeps through the wavetable
    pos_lfo, _ = render_lfo(morph_rate, num_samples, sample_rate, shape="triangle", depth=1.0)
    wt_pos = ((pos_lfo + 1.0) * 0.5).astype(np.float32)
    layer1 = wt_osc1.render(freq * float(np.mean(drift1)), num_samples, position=wt_pos)

    # --- Layer 2: Detuned wavetable copy for thickness ---
    wt_osc2 = WavetableOscillator(wt, sample_rate=sample_rate)
    detune_ratio = 2.0 ** (6.0 / 1200.0)  # 6 cents
    # Slightly different morph rate for decorrelation
    pos_lfo2, _ = render_lfo(morph_rate * 1.3, num_samples, sample_rate, shape="sine", depth=1.0)
    wt_pos2 = ((pos_lfo2 + 1.0) * 0.5 * 0.8 + 0.1).astype(np.float32)
    layer2 = wt_osc2.render(freq * detune_ratio * float(np.mean(drift2)), num_samples, position=wt_pos2)

    # --- Layer 3: Sub sine for weight ---
    sub, _ = render_sine(freq, num_samples, sample_rate)

    # --- Layer 4: Octave-up wavetable for air/shimmer ---
    wt_osc3 = WavetableOscillator(wt_basic(), sample_rate=sample_rate)
    # Morph position in the sine-to-triangle zone for soft overtones
    pos_lfo3, _ = render_lfo(morph_rate * 0.7, num_samples, sample_rate, shape="sine", depth=1.0)
    wt_pos3 = ((pos_lfo3 + 1.0) * 0.5 * 0.25).astype(np.float32)
    layer_air = wt_osc3.render(freq * 2.0, num_samples, position=wt_pos3)

    # --- Mix ---
    mixed = (
        layer1.astype(np.float64) * 0.35
        + layer2.astype(np.float64) * 0.25
        + sub.astype(np.float64) * 0.20
        + layer_air.astype(np.float64) * 0.20
    )

    # Gentle lowpass to keep it dark
    mixed_f32 = mixed.astype(np.float32)
    filtered = _one_pole_lowpass(mixed_f32, 3000.0, sample_rate)

    # Soft saturation for glue
    saturated = tube_saturation(filtered, drive=1.3)

    # Amplitude envelope: slow attack, full sustain, slow release
    amp_env = np.ones(num_samples, dtype=np.float64)
    attack_samp = max(1, int(0.15 * sample_rate))
    release_samp = max(1, int(0.3 * sample_rate))
    if attack_samp < num_samples:
        amp_env[:attack_samp] = np.linspace(0.0, 1.0, attack_samp)
    if release_samp > 0 and num_samples > release_samp:
        amp_env[-release_samp:] *= np.linspace(1.0, 0.0, release_samp)

    enveloped = saturated.astype(np.float64) * amp_env

    # Chorus for stereo width — keep stereo output (2, N)
    chorus = Chorus(sample_rate, num_voices=4, rate_hz=0.4, depth_ms=4.0, delay_ms=8.0, mix=0.35)
    stereo = chorus.process(enveloped.astype(np.float32))

    # Plate reverb for atmosphere (stereo processing)
    reverb = PlateReverb(sample_rate, decay=reverb_decay, damping=0.6, mix=0.30)
    stereo = reverb.process_stereo(stereo)

    # Normalise
    peak = np.max(np.abs(stereo))
    if peak > 0.0:
        stereo = stereo / peak

    return stereo.astype(np.float32)


# ---------------------------------------------------------------------------
# 8. Pluck -- bright attack decaying to warmth
# ---------------------------------------------------------------------------


def render_pluck(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    brightness: float = 0.8,
    decay_ms: float = 400.0,
) -> AudioArray:
    """Render a pluck sound with bright attack that decays to warmth.

    Ideal for arpeggios and counter-melodies.  Combines a wavetable
    oscillator (starting bright, morphing dark) with a saw + FM bell
    transient layer.  A fast filter envelope opens on the attack and
    closes quickly, letting the pluck ring out with warm sustain.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    brightness:
        Peak brightness on the attack (0.0 = muted, 1.0 = very bright).
    decay_ms:
        Pluck decay time in milliseconds.

    Returns
    -------
    AudioArray
        Mono float32 pluck audio.
    """
    # --- Layer 1: Wavetable with position envelope (bright -> warm) ---
    wt = wt_basic()
    wt_osc = WavetableOscillator(wt, sample_rate=sample_rate)
    # Position envelope: start at 0.7 (saw-like, bright) and decay to 0.1 (sine-like, warm)
    pos_start = 0.2 + 0.6 * brightness
    pos_end = 0.05
    pos_env = np.full(num_samples, pos_end, dtype=np.float64)
    decay_samp = max(1, int(decay_ms * sample_rate / 1000.0))
    if decay_samp < num_samples:
        t_pos = np.linspace(0.0, 1.0, decay_samp, dtype=np.float64)
        pos_env[:decay_samp] = pos_start + (pos_end - pos_start) * (1.0 - np.exp(-5.0 * t_pos))
    else:
        t_pos = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
        pos_env = pos_start + (pos_end - pos_start) * (1.0 - np.exp(-5.0 * t_pos))
    wt_audio = wt_osc.render(freq, num_samples, position=pos_env.astype(np.float32))

    # --- Layer 2: Detuned copy for body ---
    wt_osc2 = WavetableOscillator(wt_warm(), sample_rate=sample_rate)
    detune = 2.0 ** (5.0 / 1200.0)
    pos_env2 = pos_env * 0.6  # slightly different morphing
    wt_audio2 = wt_osc2.render(freq * detune, num_samples, position=pos_env2.astype(np.float32))

    # --- Layer 3: FM bell for the transient "ping" ---
    fm_audio, _ = render_fm(
        carrier_freq=freq * 2.0,
        mod_freq=freq * 3.0,
        mod_index=2.5,
        num_samples=num_samples,
        sample_rate=sample_rate,
    )
    # Fast exponential decay on FM
    fm_decay_samp = max(1, int(decay_ms * 0.5 * sample_rate / 1000.0))
    fm_env = np.zeros(num_samples, dtype=np.float64)
    t_fm = np.linspace(0.0, 1.0, min(fm_decay_samp, num_samples), dtype=np.float64)
    fm_env[:len(t_fm)] = np.exp(-8.0 * t_fm)
    fm_shaped = fm_audio.astype(np.float64) * fm_env

    # --- Mix ---
    mixed = (
        wt_audio.astype(np.float64) * 0.45
        + wt_audio2.astype(np.float64) * 0.30
        + fm_shaped * 0.25
    )

    # --- Filter envelope (with key-tracking) ---
    # Scale cutoff relative to note frequency so high notes stay bright
    # and low notes don't get too bright
    base_peak = 2000.0 + 8000.0 * brightness
    cutoff_peak = max(base_peak, freq * 8.0)
    cutoff_floor = max(300.0 + 400.0 * brightness, freq * 2.0)
    filt_decay_samp = max(1, int(decay_ms * 0.8 * sample_rate / 1000.0))

    cutoff_env = np.full(num_samples, cutoff_floor, dtype=np.float64)
    # Very fast attack (2 ms)
    att_samp = max(1, int(2.0 * sample_rate / 1000.0))
    cutoff_env[:att_samp] = np.linspace(cutoff_floor, cutoff_peak, att_samp)
    dec_end = min(att_samp + filt_decay_samp, num_samples)
    if dec_end > att_samp:
        t_d = np.linspace(0.0, 1.0, dec_end - att_samp, dtype=np.float64)
        cutoff_env[att_samp:dec_end] = cutoff_peak + (cutoff_floor - cutoff_peak) * (
            1.0 - np.exp(-6.0 * t_d)
        )

    # Apply SVF lowpass
    src = mixed
    out = np.empty(num_samples, dtype=np.float64)
    lp = 0.0
    bp = 0.0
    res = 0.25

    for i in range(num_samples):
        fc = cutoff_env[i]
        f = 2.0 * math.sin(math.pi * min(fc, sample_rate * 0.49) / sample_rate)
        f = min(f, 0.95)
        q = 1.0 - res

        hp = src[i] - lp - q * bp
        bp += f * hp
        lp += f * bp

        hp = src[i] - lp - q * bp
        bp += f * hp
        lp += f * bp

        out[i] = lp

    # --- Amplitude envelope: pluck shape ---
    amp_env = np.zeros(num_samples, dtype=np.float64)
    amp_att = max(1, int(1.0 * sample_rate / 1000.0))  # 1 ms attack
    amp_dec = max(1, int(decay_ms * 1.5 * sample_rate / 1000.0))

    if amp_att < num_samples:
        amp_env[:amp_att] = np.linspace(0.0, 1.0, amp_att)
    amp_dec_end = min(amp_att + amp_dec, num_samples)
    if amp_dec_end > amp_att:
        t_a = np.linspace(0.0, 1.0, amp_dec_end - amp_att, dtype=np.float64)
        amp_env[amp_att:amp_dec_end] = np.exp(-3.0 * t_a)
    if amp_dec_end < num_samples:
        amp_env[amp_dec_end:] = amp_env[amp_dec_end - 1] if amp_dec_end > 0 else 0.0
    # Fade last 5% to zero
    fade_samp = max(1, int(num_samples * 0.05))
    if fade_samp > 0 and num_samples > fade_samp:
        amp_env[-fade_samp:] *= np.linspace(1.0, 0.0, fade_samp)

    out *= amp_env

    # Gentle saturation
    out_f32 = out.astype(np.float32)
    out_f32 = tube_saturation(out_f32, drive=1.2)

    # Normalise
    peak = np.max(np.abs(out_f32))
    if peak > 0.0:
        out_f32 = out_f32 / peak

    return out_f32


# ---------------------------------------------------------------------------
# Progressive house patches
# ---------------------------------------------------------------------------


def render_proghouse_pad(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    bpm: float = 128.0,
    num_voices: int = 5,
    detune_cents: float = 19.0,
    noise_level: float = 0.8,
    filter_cutoff: float = 0.5,
    lfo_rate_division: str = "1/8",
    lfo_depth: float = 0.15,
) -> AudioArray:
    """deadmau5-style progressive house pad.

    Detuned sawtooth stack with stereo spread, white noise for air, and a
    tempo-synced LFO modulating a Moog-style lowpass filter.  Based on the
    "Faxing Berlin" sound: ~5 voices, 19-cent detune, 100% stereo spread,
    and a saw-shaped LFO at 1/8-note rate modulating filter cutoff.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    bpm:
        Tempo for the LFO sync.
    num_voices:
        Number of unison voices.
    detune_cents:
        Maximum detune spread in cents.
    noise_level:
        Noise oscillator level (0.0 -- 1.0).  Scaled internally so that
        ``1.0`` produces a clearly audible noise layer without masking
        the saws.
    filter_cutoff:
        Base filter cutoff as a fraction (0.0 -- 1.0) of 8 kHz.
    lfo_rate_division:
        Note division for the tempo-synced filter LFO (e.g. ``"1/8"``).
    lfo_depth:
        LFO modulation depth (fraction of base cutoff).

    Returns
    -------
    AudioArray
        **Stereo** float32 output ``(2, num_samples)``.
    """
    # --- Stereo unison saw stack ---
    unison = UnisonEngine(
        num_voices=num_voices,
        detune_cents=detune_cents,
        stereo_spread=0.8,
    )
    left, right = unison.render(freq, num_samples, sample_rate, osc_fn="saw")
    left = left.astype(np.float64)
    right = right.astype(np.float64)

    # --- Noise layer for air ---
    noise = render_white_noise(num_samples).astype(np.float64) * noise_level * 0.1
    left += noise
    right += noise

    # --- Tempo-synced LFO → filter cutoff modulation ---
    lfo_signal, _ = render_lfo_tempo_synced(
        lfo_rate_division,
        num_samples,
        sample_rate,
        bpm=bpm,
        shape="saw",
        depth=1.0,
    )
    lfo_f64 = lfo_signal.astype(np.float64)

    base_cutoff = filter_cutoff * 8000.0
    cutoff_arr = base_cutoff * (1.0 + lfo_f64 * lfo_depth)
    cutoff_arr = np.clip(cutoff_arr, 20.0, sample_rate * 0.49)
    cutoff_f32 = cutoff_arr.astype(np.float32)

    # --- Moog ladder filter (per channel) ---
    filt_l = MoogLadder(sample_rate)
    filt_r = MoogLadder(sample_rate)
    left = filt_l.process(left.astype(np.float32), cutoff_hz=cutoff_f32, resonance=0.3).astype(np.float64)
    right = filt_r.process(right.astype(np.float32), cutoff_hz=cutoff_f32, resonance=0.3).astype(np.float64)

    # --- Amplitude envelope: slow pad shape ---
    att_samp = max(1, int(0.200 * sample_rate))
    dec_samp = max(1, int(0.300 * sample_rate))
    rel_samp = max(1, int(0.800 * sample_rate))
    sustain_level = 0.85

    amp_env = np.zeros(num_samples, dtype=np.float64)

    # Attack
    att_end = min(att_samp, num_samples)
    amp_env[:att_end] = np.linspace(0.0, 1.0, att_end)

    # Decay
    dec_end = min(att_end + dec_samp, num_samples)
    if dec_end > att_end:
        amp_env[att_end:dec_end] = np.linspace(1.0, sustain_level, dec_end - att_end)

    # Sustain
    rel_start = max(dec_end, num_samples - rel_samp)
    if rel_start > dec_end:
        amp_env[dec_end:rel_start] = sustain_level

    # Release
    if rel_start < num_samples:
        amp_env[rel_start:] = np.linspace(
            sustain_level, 0.0, num_samples - rel_start,
        )

    left *= amp_env
    right *= amp_env

    # --- Normalise and return stereo ---
    stereo = np.stack([left, right])
    peak = np.max(np.abs(stereo))
    if peak > 0.0:
        stereo /= peak
    return stereo.astype(np.float32)


def render_proghouse_pluck(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    num_voices: int = 4,
    detune_cents: float = 12.0,
    filter_peak_hz: float = 8000.0,
    filter_floor_hz: float = 200.0,
    filter_decay_ms: float = 50.0,
) -> AudioArray:
    """deadmau5-style progressive house pluck.

    Detuned saw stack with a fast filter envelope (bright attack decaying
    to a dark sustain) and a percussive amplitude envelope.  Designed to
    be used dry -- apply reverb and delay externally via send channels.

    Based on the "I Remember" / "The Veldt" sound: ~4 voices, 12-cent
    detune, filter sweeping 8 kHz → 200 Hz in ~50 ms, instant attack,
    150 ms decay.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    num_voices:
        Number of unison voices.
    detune_cents:
        Maximum detune spread in cents.
    filter_peak_hz:
        Filter cutoff at the start of the note (bright transient).
    filter_floor_hz:
        Filter cutoff after the envelope decays (dark sustain).
    filter_decay_ms:
        Time for the filter cutoff to sweep from peak to floor.

    Returns
    -------
    AudioArray
        Mono float32 output ``(num_samples,)``.
    """
    # --- Oscillator: detuned saw stack ---
    audio, _ = render_supersaw(
        freq,
        num_samples,
        sample_rate,
        num_voices=num_voices,
        detune_amount=detune_cents / 100.0,
    )
    src = audio.astype(np.float64)

    # --- Filter envelope: fast exponential decay (with key-tracking) ---
    # Scale filter cutoff relative to note frequency
    eff_peak = max(filter_peak_hz, freq * 8.0)
    eff_floor = max(filter_floor_hz, freq * 2.0)
    decay_samples = max(1, int(filter_decay_ms * sample_rate / 1000.0))
    cutoff_env = np.full(num_samples, eff_floor, dtype=np.float64)
    dec_end = min(decay_samples, num_samples)
    t = np.linspace(0.0, 1.0, dec_end, dtype=np.float64)
    cutoff_env[:dec_end] = eff_floor + (eff_peak - eff_floor) * np.exp(-5.0 * t)

    # --- SVFilter lowpass with per-sample cutoff ---
    svf = SVFilter(sample_rate)
    filtered = svf.process(
        src.astype(np.float32),
        cutoff_hz=cutoff_env.astype(np.float32),
        resonance=0.2,
        mode="lowpass",
    )
    out = filtered.astype(np.float64)

    # --- Amplitude envelope: instant attack, 150 ms decay, no sustain ---
    amp_att = max(1, int(0.001 * sample_rate))
    amp_dec = max(1, int(0.150 * sample_rate))
    amp_rel = max(1, int(0.050 * sample_rate))

    amp_env = np.zeros(num_samples, dtype=np.float64)

    # Attack
    att_end = min(amp_att, num_samples)
    amp_env[:att_end] = np.linspace(0.0, 1.0, att_end)

    # Decay
    dec_end = min(att_end + amp_dec, num_samples)
    if dec_end > att_end:
        t_d = np.linspace(0.0, 1.0, dec_end - att_end, dtype=np.float64)
        amp_env[att_end:dec_end] = np.exp(-5.0 * t_d)

    # Release tail (fade to zero)
    rel_end = min(dec_end + amp_rel, num_samples)
    if rel_end > dec_end and dec_end > 0:
        tail_start = amp_env[dec_end - 1] if dec_end <= num_samples else 0.0
        amp_env[dec_end:rel_end] = np.linspace(tail_start, 0.0, rel_end - dec_end)

    out *= amp_env

    # --- Normalise ---
    out_f32 = out.astype(np.float32)
    peak = np.max(np.abs(out_f32))
    if peak > 0.0:
        out_f32 /= peak
    return out_f32


def render_proghouse_bass(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    sub_level: float = 0.7,
    mid_level: float = 0.5,
    mid_detune_cents: float = 8.0,
    drive: float = 1.5,
) -> AudioArray:
    """deadmau5-style layered progressive house bass.

    Two-layer architecture: a pure **sub** sine (low-passed at 200 Hz)
    for physical weight, plus a **mid** filtered-saw layer (high-passed
    at 150 Hz, lightly saturated) for audible tone.  Both layers are
    mixed to mono -- sidechain pumping should be applied externally.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    sub_level:
        Linear amplitude of the sub layer.
    mid_level:
        Linear amplitude of the mid layer.
    mid_detune_cents:
        Detune spread for the mid-layer saw stack (cents).
    drive:
        Saturation drive for the mid layer (≥ 0.1).

    Returns
    -------
    AudioArray
        Mono float32 output ``(num_samples,)``.
    """
    # --- Sub layer: sine → lowpass at 200 Hz ---
    sub, _ = render_sine(freq, num_samples, sample_rate)
    sub_f64 = _one_pole_lowpass(sub, 200.0, sample_rate).astype(np.float64)

    # --- Mid layer: supersaw → highpass at 150 Hz → saturation ---
    mid, _ = render_supersaw(
        freq,
        num_samples,
        sample_rate,
        num_voices=3,
        detune_amount=mid_detune_cents / 100.0,
    )

    nyq = sample_rate / 2.0
    hp_cutoff = min(150.0 / nyq, 1.0 - 1e-6)
    sos_hp = scipy_signal.butter(4, hp_cutoff, btype="high", output="sos")
    mid_hp = scipy_signal.sosfilt(sos_hp, mid.astype(np.float64))

    mid_sat = tube_saturation(
        mid_hp.astype(np.float32), drive=max(drive, 0.1),
    ).astype(np.float64)

    # --- Mix layers ---
    mixed = sub_f64 * sub_level + mid_sat * mid_level

    # --- Normalise ---
    out = mixed.astype(np.float32)
    peak = np.max(np.abs(out))
    if peak > 0.0:
        out /= peak
    return out


# ---------------------------------------------------------------------------
# 10. Deep sub — clean minimalist bass
# ---------------------------------------------------------------------------


def render_deep_sub(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    harmonics: float = 0.15,
    saturation: float = 1.3,
) -> AudioArray:
    """Clean deep sub bass — pure sine with gentle harmonic warmth.

    Minimalist bass designed for sparse, deep productions.  A pure sine
    provides the sub weight, with a touch of even-harmonic saturation for
    warmth and speaker audibility.  No modulation, no movement — just
    clean, solid low end.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz (typically 25--60 Hz).
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    harmonics:
        Blend of a triangle wave for subtle odd harmonics (0.0--1.0).
    saturation:
        Tape-style saturation drive (1.0 = clean, 1.5 = warm).
    """
    t = np.arange(num_samples, dtype=np.float64) / sample_rate

    # Pure sine sub
    sub = np.sin(2.0 * np.pi * freq * t)

    # Triangle for faint odd harmonics (audible on small speakers)
    phase = (freq * t) % 1.0
    tri = 2.0 * np.abs(2.0 * phase - 1.0) - 1.0

    mixed = sub * (1.0 - harmonics) + tri * harmonics

    # Gentle tape saturation — adds even harmonics without changing character
    driven = mixed * saturation
    saturated = np.tanh(driven) / np.tanh(saturation)

    # Lowpass at 250 Hz — keep only the fundamental region
    lp_cutoff = max(250.0, freq * 4.0)
    filtered = _one_pole_lowpass(saturated.astype(np.float32), lp_cutoff, sample_rate)

    # Smooth attack/release to avoid clicks
    att = min(int(0.008 * sample_rate), num_samples)
    rel = min(int(0.015 * sample_rate), num_samples)
    env = np.ones(num_samples, dtype=np.float64)
    if att > 0:
        env[:att] = np.linspace(0, 1, att)
    if rel > 0 and num_samples > rel:
        env[-rel:] = np.linspace(1, 0, rel)

    out = (filtered.astype(np.float64) * env).astype(np.float32)
    peak = np.max(np.abs(out))
    if peak > 0.0:
        out /= peak
    return out


# ---------------------------------------------------------------------------
# 11. Minimal pad — sparse, airy, barely-there atmosphere
# ---------------------------------------------------------------------------


def render_minimal_pad(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    cutoff_hz: float = 1800.0,
    reverb_mix: float = 0.45,
) -> AudioArray:
    """Sparse minimal pad — slow-breathing filtered tone with long reverb.

    Designed to sit behind a clean sub bass without competing.  A single
    sine + faint detuned copy, heavy lowpass, very slow attack, and
    drenched in reverb for distance.  No wavetable morphing, no chorus
    thickness — just a ghost of harmony.

    Parameters
    ----------
    freq:
        Fundamental frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sample rate in Hz.
    cutoff_hz:
        Lowpass cutoff — lower = darker, more distant.
    reverb_mix:
        Wet/dry reverb blend (0.0--1.0).
    """
    t = np.arange(num_samples, dtype=np.float64) / sample_rate

    # Primary sine
    osc1 = np.sin(2.0 * np.pi * freq * t)

    # Faint detuned copy — 4 cents up, just enough to soften the purity
    detune = 2.0 ** (4.0 / 1200.0)
    osc2 = np.sin(2.0 * np.pi * freq * detune * t)

    # Octave up, very quiet — adds air without brightness
    osc3 = np.sin(2.0 * np.pi * freq * 2.0 * t)

    mixed = osc1 * 0.55 + osc2 * 0.35 + osc3 * 0.10

    # Heavy lowpass — push it into the background
    filtered = _one_pole_lowpass(mixed.astype(np.float32), cutoff_hz, sample_rate)

    # Very slow attack (800ms), gentle release (500ms)
    att = min(int(0.8 * sample_rate), num_samples)
    rel = min(int(0.5 * sample_rate), num_samples)
    env = np.ones(num_samples, dtype=np.float64)
    if att > 0:
        env[:att] = np.linspace(0, 1, att) ** 1.5  # concave curve — slow bloom
    if rel > 0 and num_samples > rel:
        env[-rel:] = np.linspace(1, 0, rel) ** 0.7

    enveloped = filtered.astype(np.float64) * env

    # Long reverb for distance — stereo output
    reverb = PlateReverb(sample_rate, decay=3.5, damping=0.7, mix=reverb_mix,
                         pre_delay_ms=30.0, room_size=1.0)
    mono_f32 = enveloped.astype(np.float32)
    stereo = reverb.process_stereo(np.stack([mono_f32, mono_f32]))

    peak = np.max(np.abs(stereo))
    if peak > 0.0:
        stereo = stereo / peak

    return stereo.astype(np.float32)
