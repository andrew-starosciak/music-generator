"""Numpy-based oscillator bank for bass music synthesis.

All render functions produce mono audio blocks as ``(num_samples,)`` float32
numpy arrays and return ``(audio, final_phase)`` so that oscillators can be
seamlessly chained across successive buffer blocks.

Phase is always tracked in float64 internally for accumulation precision; the
output audio is cast to float32 before returning.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np
from numpy.typing import NDArray

try:
    import numba as nb
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

from engine.core.types import AudioArray

# ---------------------------------------------------------------------------
# Type shorthand
# ---------------------------------------------------------------------------

FreqParam = Union[float, NDArray]
"""Frequency can be a scalar Hz value or a per-sample array for glide/modulation."""


# ---------------------------------------------------------------------------
# MIDI utility
# ---------------------------------------------------------------------------

def midi_to_hz(note: int) -> float:
    """Convert a MIDI note number to frequency in Hz (A4 = 440 Hz).

    Parameters
    ----------
    note:
        MIDI note number (0--127).

    Returns
    -------
    float
        Frequency in Hz.
    """
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


# ---------------------------------------------------------------------------
# polyBLEP anti-aliasing helper
# ---------------------------------------------------------------------------

def _poly_blep(t: float, dt: float) -> float:
    """Compute the polynomial Band-Limited stEP correction.

    This residual is *subtracted* from the naive waveform value at
    discontinuities (phase wraps and pulse-width transitions) to suppress
    aliasing energy above the Nyquist frequency.

    Parameters
    ----------
    t:
        Current phase position in [0, 1).
    dt:
        Phase increment per sample (freq / sample_rate).

    Returns
    -------
    float
        Correction value.  Subtract this from the naive sample.
    """
    if t < dt:
        # Discontinuity within the current sample interval (rising edge).
        t_norm = t / dt
        return t_norm + t_norm - t_norm * t_norm - 1.0
    elif t > 1.0 - dt:
        # Discontinuity within the previous sample interval (falling edge).
        t_norm = (t - 1.0) / dt
        return t_norm * t_norm + t_norm + t_norm + 1.0
    return 0.0


def _render_saw_loop(dt_arr: np.ndarray, phase: float, num_samples: int) -> tuple[np.ndarray, float]:
    """Per-sample polyBLEP saw loop — pure Python fallback."""
    out = np.empty(num_samples, dtype=np.float64)
    p = phase
    for i in range(num_samples):
        dt = dt_arr[i]
        p += dt
        p -= math.floor(p)
        sample = 2.0 * p - 1.0
        sample -= _poly_blep(p, dt)
        out[i] = sample
    return out, p


if _HAS_NUMBA:
    @nb.njit(cache=True)
    def _render_saw_loop_jit(dt_arr, phase, num_samples):
        out = np.empty(num_samples, dtype=np.float64)
        p = phase
        for i in range(num_samples):
            dt = dt_arr[i]
            p += dt
            p -= math.floor(p)
            sample = 2.0 * p - 1.0
            # inline polyBLEP
            if p < dt:
                t_norm = p / dt
                sample -= t_norm + t_norm - t_norm * t_norm - 1.0
            elif p > 1.0 - dt:
                t_norm = (p - 1.0) / dt
                sample -= t_norm * t_norm + t_norm + t_norm + 1.0
            out[i] = sample
        return out, p

    _saw_loop = _render_saw_loop_jit
else:
    _saw_loop = _render_saw_loop


def _render_square_loop(dt_arr: np.ndarray, phase: float, num_samples: int, pw: float) -> tuple[np.ndarray, float]:
    """Per-sample polyBLEP square loop — pure Python fallback."""
    out = np.empty(num_samples, dtype=np.float64)
    p = phase
    for i in range(num_samples):
        dt = dt_arr[i]
        p += dt
        p -= math.floor(p)
        sample = 1.0 if p < pw else -1.0
        sample += _poly_blep(p, dt)
        pw_phase = (p - pw) % 1.0
        sample -= _poly_blep(pw_phase, dt)
        out[i] = sample
    return out, p


if _HAS_NUMBA:
    @nb.njit(cache=True)
    def _render_square_loop_jit(dt_arr, phase, num_samples, pw):
        out = np.empty(num_samples, dtype=np.float64)
        p = phase
        for i in range(num_samples):
            dt = dt_arr[i]
            p += dt
            p -= math.floor(p)
            sample = 1.0 if p < pw else -1.0
            # inline polyBLEP at rising edge (phase wrap)
            if p < dt:
                t_norm = p / dt
                sample += t_norm + t_norm - t_norm * t_norm - 1.0
            elif p > 1.0 - dt:
                t_norm = (p - 1.0) / dt
                sample += t_norm * t_norm + t_norm + t_norm + 1.0
            # inline polyBLEP at falling edge (pulse width crossing)
            pw_phase = p - pw
            if pw_phase < 0.0:
                pw_phase += 1.0
            if pw_phase < dt:
                t_norm = pw_phase / dt
                sample -= t_norm + t_norm - t_norm * t_norm - 1.0
            elif pw_phase > 1.0 - dt:
                t_norm = (pw_phase - 1.0) / dt
                sample -= t_norm * t_norm + t_norm + t_norm + 1.0
            out[i] = sample
        return out, p

    _square_loop = _render_square_loop_jit
else:
    _square_loop = _render_square_loop


# ---------------------------------------------------------------------------
# Helper: prepare per-sample frequency & dt arrays
# ---------------------------------------------------------------------------

def _prepare_freq_arrays(
    freq: FreqParam,
    num_samples: int,
    sample_rate: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(freq_array, dt_array)`` of shape ``(num_samples,)`` in float64.

    If *freq* is a scalar it is broadcast; if it is an array it is validated
    and cast.
    """
    if isinstance(freq, np.ndarray):
        if freq.shape[0] != num_samples:
            raise ValueError(
                f"freq array length ({freq.shape[0]}) must equal "
                f"num_samples ({num_samples})"
            )
        freq_arr = freq.astype(np.float64)
    else:
        freq_arr = np.full(num_samples, float(freq), dtype=np.float64)
    dt_arr = freq_arr / sample_rate
    return freq_arr, dt_arr


# ---------------------------------------------------------------------------
# 1. Sine oscillator
# ---------------------------------------------------------------------------

def render_sine(
    freq: FreqParam,
    num_samples: int,
    sample_rate: int = 44100,
    phase: float = 0.0,
) -> tuple[AudioArray, float]:
    """Render a pure sine wave.

    Parameters
    ----------
    freq:
        Frequency in Hz.  May be a float or a per-sample float array for
        pitch modulation / glide.
    num_samples:
        Number of output samples.
    sample_rate:
        Sampling rate in Hz.
    phase:
        Initial phase in [0, 1).

    Returns
    -------
    (audio, final_phase)
        *audio* is a ``(num_samples,)`` float32 array in [-1, 1].
        *final_phase* can be fed back into the next call for seamless
        block chaining.
    """
    _, dt_arr = _prepare_freq_arrays(freq, num_samples, sample_rate)

    # Cumulative phase via float64 accumulation.
    phase_acc = np.cumsum(dt_arr)
    phase_acc += phase  # add initial phase offset
    phase_acc = np.mod(phase_acc, 1.0)

    audio = np.sin(2.0 * np.pi * phase_acc).astype(np.float32)
    final_phase = float(phase_acc[-1]) if num_samples > 0 else phase
    return audio, final_phase


# ---------------------------------------------------------------------------
# 2. Sawtooth oscillator (anti-aliased via polyBLEP)
# ---------------------------------------------------------------------------

def render_saw(
    freq: FreqParam,
    num_samples: int,
    sample_rate: int = 44100,
    phase: float = 0.0,
) -> tuple[AudioArray, float]:
    """Render an anti-aliased sawtooth wave using polyBLEP correction.

    The naive sawtooth is ``2 * phase - 1`` (rising ramp from -1 to +1 with a
    discontinuity at phase = 0 / 1).  The polyBLEP residual is applied
    sample-by-sample at the wrap point to band-limit the discontinuity.

    Parameters
    ----------
    freq:
        Frequency in Hz (scalar or per-sample array).
    num_samples:
        Number of output samples.
    sample_rate:
        Sampling rate in Hz.
    phase:
        Initial phase in [0, 1).

    Returns
    -------
    (audio, final_phase)
    """
    _, dt_arr = _prepare_freq_arrays(freq, num_samples, sample_rate)

    out, p = _saw_loop(dt_arr, float(phase), num_samples)

    audio = out.astype(np.float32)
    return audio, float(p)


# ---------------------------------------------------------------------------
# 3. Square / pulse oscillator (anti-aliased via polyBLEP)
# ---------------------------------------------------------------------------

def render_square(
    freq: FreqParam,
    num_samples: int,
    sample_rate: int = 44100,
    phase: float = 0.0,
    pulse_width: float = 0.5,
) -> tuple[AudioArray, float]:
    """Render an anti-aliased square (pulse) wave using polyBLEP correction.

    Two discontinuities per cycle are corrected:
    * Rising edge at phase = 0 (wrap).
    * Falling edge at phase = *pulse_width*.

    Variable *pulse_width* enables pulse-width modulation (PWM) effects.

    Parameters
    ----------
    freq:
        Frequency in Hz (scalar or per-sample array).
    num_samples:
        Number of output samples.
    sample_rate:
        Sampling rate in Hz.
    phase:
        Initial phase in [0, 1).
    pulse_width:
        Duty cycle in (0, 1).  0.5 = symmetric square.

    Returns
    -------
    (audio, final_phase)
    """
    _, dt_arr = _prepare_freq_arrays(freq, num_samples, sample_rate)

    pw = float(np.clip(pulse_width, 0.01, 0.99))

    out, p = _square_loop(dt_arr, float(phase), num_samples, pw)

    audio = out.astype(np.float32)
    return audio, float(p)


# ---------------------------------------------------------------------------
# 4. Triangle oscillator
# ---------------------------------------------------------------------------

def render_triangle(
    freq: FreqParam,
    num_samples: int,
    sample_rate: int = 44100,
    phase: float = 0.0,
) -> tuple[AudioArray, float]:
    """Render a band-limited triangle wave.

    Uses the leaky-integrator method: integrate a polyBLEP-corrected square
    wave and scale the result.  This inherits the band-limiting of the square
    and produces a clean triangle with minimal aliasing.

    Parameters
    ----------
    freq:
        Frequency in Hz (scalar or per-sample array).
    num_samples:
        Number of output samples.
    sample_rate:
        Sampling rate in Hz.
    phase:
        Initial phase in [0, 1).

    Returns
    -------
    (audio, final_phase)
    """
    _, dt_arr = _prepare_freq_arrays(freq, num_samples, sample_rate)

    out = np.empty(num_samples, dtype=np.float64)
    p = float(phase)
    integrator = 0.0

    for i in range(num_samples):
        dt = dt_arr[i]
        p += dt
        p -= math.floor(p)

        # polyBLEP square (same logic as render_square with pw=0.5)
        sq = 1.0 if p < 0.5 else -1.0
        sq += _poly_blep(p, dt)
        pw_phase = (p - 0.5) % 1.0
        sq -= _poly_blep(pw_phase, dt)

        # Leaky integrator to form triangle from square.
        # Multiply by 4*dt to get correct amplitude scaling.
        integrator += sq * 4.0 * dt
        # Slight DC leak to prevent drift on long runs.
        integrator *= 0.999
        out[i] = integrator

    # Normalise peak to [-1, 1]
    peak = np.max(np.abs(out))
    if peak > 0.0:
        out /= peak

    audio = out.astype(np.float32)
    return audio, float(p)


# ---------------------------------------------------------------------------
# 5. SuperSaw (Roland JP-8000 detuned unison)
# ---------------------------------------------------------------------------

def render_supersaw(
    freq: float,
    num_samples: int,
    sample_rate: int = 44100,
    num_voices: int = 7,
    detune_amount: float = 0.3,
    mix: float = 0.75,
    phase: float = 0.0,
) -> tuple[AudioArray, float]:
    """Render a JP-8000-style supersaw: multiple detuned sawtooth oscillators.

    Parameters
    ----------
    freq:
        Centre frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sampling rate in Hz.
    num_voices:
        Total number of unison voices (should be odd for a centre voice).
    detune_amount:
        Maximum detune spread in semitones for the outermost voice pair.
    mix:
        Blend between centre voice and detuned voices.
        0.0 = centre only, 1.0 = all voices equal amplitude.
    phase:
        Initial phase of the centre oscillator (detuned voices receive
        deterministic random offsets seeded from their voice index for
        reproducibility).

    Returns
    -------
    (audio, final_phase)
        *final_phase* corresponds to the centre oscillator.
    """
    num_pairs = (num_voices - 1) // 2
    centre_has_voice = True  # always include a centre voice

    # Build per-voice frequencies and initial phases.
    voice_freqs: list[float] = []
    voice_phases: list[float] = []

    # Centre voice
    voice_freqs.append(freq)
    voice_phases.append(phase)

    # Detuned pairs spread symmetrically
    for pair_idx in range(1, num_pairs + 1):
        # Linear spread: innermost pair gets smallest detune
        spread_semitones = detune_amount * pair_idx / max(num_pairs, 1)
        ratio = 2.0 ** (spread_semitones / 12.0)
        voice_freqs.append(freq * ratio)
        voice_freqs.append(freq / ratio)

        # Deterministic pseudo-random phase offsets seeded from voice index
        rng_up = np.random.RandomState(seed=pair_idx * 2)
        rng_dn = np.random.RandomState(seed=pair_idx * 2 + 1)
        voice_phases.append(rng_up.random())
        voice_phases.append(rng_dn.random())

    # If num_voices is even, add one more detuned voice
    if num_voices > 1 and len(voice_freqs) < num_voices:
        spread_semitones = detune_amount
        ratio = 2.0 ** (spread_semitones / 12.0)
        voice_freqs.append(freq * ratio)
        rng_extra = np.random.RandomState(seed=num_voices)
        voice_phases.append(rng_extra.random())

    # Compute amplitude weights.
    #   centre_weight: the centre voice amplitude
    #   detune_weight: each detuned voice amplitude
    # mix=0 -> centre only (detune silent); mix=1 -> all equal
    centre_weight = 1.0 - mix * (1.0 - 1.0 / max(len(voice_freqs), 1))
    detune_weight = mix / max(len(voice_freqs) - 1, 1) if len(voice_freqs) > 1 else 0.0

    # Render each voice as an anti-aliased saw.
    mix_buf = np.zeros(num_samples, dtype=np.float64)
    centre_final_phase = phase

    for v_idx, (vf, vp) in enumerate(zip(voice_freqs, voice_phases)):
        voice_audio, vfp = render_saw(vf, num_samples, sample_rate, vp)
        weight = centre_weight if v_idx == 0 else detune_weight
        mix_buf += voice_audio.astype(np.float64) * weight
        if v_idx == 0:
            centre_final_phase = vfp

    # Normalise by sqrt(num_voices) to keep RMS roughly constant
    mix_buf /= math.sqrt(len(voice_freqs))

    audio = mix_buf.astype(np.float32)
    return audio, centre_final_phase


# ---------------------------------------------------------------------------
# 6. FM Synthesis
# ---------------------------------------------------------------------------

def render_fm(
    carrier_freq: float,
    mod_freq: float,
    mod_index: float,
    num_samples: int,
    sample_rate: int = 44100,
    phase: float = 0.0,
) -> tuple[AudioArray, float]:
    """Render a two-operator FM synthesis tone.

    ``y(t) = sin(2*pi*fc*t + beta * sin(2*pi*fm*t))``

    Parameters
    ----------
    carrier_freq:
        Carrier frequency in Hz.
    mod_freq:
        Modulator frequency in Hz.
    mod_index:
        Modulation index (beta).  Controls harmonic richness.
        Low values (0.5--2) give subtle timbral variation; high values
        (5--20) produce metallic / growling textures typical of aggressive
        bass sound design (Skrillex, Korn, etc.).
    num_samples:
        Number of output samples.
    sample_rate:
        Sampling rate in Hz.
    phase:
        Initial carrier phase in [0, 1).

    Returns
    -------
    (audio, final_phase)
        *final_phase* is the carrier phase for block chaining.
    """
    t = np.arange(num_samples, dtype=np.float64) / sample_rate

    # Modulator signal (full sine)
    modulator = np.sin(2.0 * np.pi * mod_freq * t)

    # Carrier phase: linearly increasing + modulation offset
    carrier_phase = 2.0 * np.pi * carrier_freq * t + phase * 2.0 * np.pi
    carrier_phase += mod_index * modulator

    audio = np.sin(carrier_phase).astype(np.float32)

    # Compute final carrier phase in [0, 1) for chaining (without modulator
    # contribution, so the next block starts cleanly).
    total_carrier_phase = carrier_freq * num_samples / sample_rate + phase
    final_phase = total_carrier_phase % 1.0

    return audio, float(final_phase)


# ---------------------------------------------------------------------------
# 7. Noise generators
# ---------------------------------------------------------------------------

def render_white_noise(
    num_samples: int,
    seed: int | None = None,
) -> AudioArray:
    """Render white noise uniformly distributed in [-1, 1].

    Parameters
    ----------
    num_samples:
        Number of output samples.
    seed:
        Optional RNG seed for reproducibility.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 array.
    """
    rng = np.random.RandomState(seed)
    return (rng.uniform(-1.0, 1.0, size=num_samples)).astype(np.float32)


def render_pink_noise(
    num_samples: int,
    seed: int | None = None,
) -> AudioArray:
    """Render pink (1/f) noise using the Voss-McCartney algorithm.

    Pink noise has equal energy per octave and is useful for adding grit,
    presence, and air to bass layers.

    The algorithm maintains a bank of random generators that update at
    octave-spaced intervals.  Their sum approximates a -3 dB/octave rolloff.

    Parameters
    ----------
    num_samples:
        Number of output samples.
    seed:
        Optional RNG seed for reproducibility.

    Returns
    -------
    AudioArray
        ``(num_samples,)`` float32 array, peak-normalised to [-1, 1].
    """
    rng = np.random.RandomState(seed)

    # Number of octave-band generators (16 covers full audible range and then
    # some).
    num_rows = 16
    max_key = (1 << num_rows) - 1  # bitmask range

    # Pre-allocate rows of random values; each row updates at its own rate.
    rows = rng.uniform(-1.0, 1.0, size=num_rows)
    running_sum = float(np.sum(rows))

    out = np.empty(num_samples, dtype=np.float64)

    for i in range(num_samples):
        # Determine which rows to update using trailing-zero count of index.
        # This gives octave-spaced update rates.
        key = i & max_key
        if key == 0:
            # Update all rows (rare, happens every 2^num_rows samples)
            for r in range(num_rows):
                old = rows[r]
                new_val = rng.uniform(-1.0, 1.0)
                running_sum += new_val - old
                rows[r] = new_val
        else:
            # Find the lowest set bit -> determines which single row to update.
            # The number of trailing zeros gives the octave index.
            changed_bit = (key ^ (key - 1)).bit_length() - 1
            if changed_bit < num_rows:
                old = rows[changed_bit]
                new_val = rng.uniform(-1.0, 1.0)
                running_sum += new_val - old
                rows[changed_bit] = new_val

        # Add a white noise component for the highest-octave energy.
        white = rng.uniform(-1.0, 1.0)
        out[i] = (running_sum + white) / (num_rows + 1)

    # Peak-normalise to [-1, 1]
    peak = np.max(np.abs(out))
    if peak > 0.0:
        out /= peak

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 8. LFO (Low Frequency Oscillator)
# ---------------------------------------------------------------------------

_LFO_SHAPES = frozenset({"sine", "saw", "square", "triangle", "sample_hold"})


def render_lfo(
    rate_hz: float,
    num_samples: int,
    sample_rate: int = 44100,
    shape: str = "sine",
    phase: float = 0.0,
    depth: float = 1.0,
) -> tuple[AudioArray, float]:
    """Render a low-frequency oscillator signal.

    The output is in the range ``[-depth, +depth]``.  It is typically used to
    modulate filter cutoff, amplitude, pitch, or other synthesis parameters.

    Parameters
    ----------
    rate_hz:
        LFO frequency in Hz.
    num_samples:
        Number of output samples.
    sample_rate:
        Sampling rate in Hz.
    shape:
        Waveform shape.  One of ``"sine"``, ``"saw"``, ``"square"``,
        ``"triangle"``, ``"sample_hold"`` (random step per LFO cycle).
    phase:
        Initial phase in [0, 1).
    depth:
        Output amplitude scaling.

    Returns
    -------
    (lfo_signal, final_phase)
    """
    if shape not in _LFO_SHAPES:
        raise ValueError(
            f"Unknown LFO shape {shape!r}. Must be one of {sorted(_LFO_SHAPES)}"
        )

    dt = rate_hz / sample_rate
    phase_arr = np.arange(num_samples, dtype=np.float64) * dt + phase
    phase_arr = np.mod(phase_arr, 1.0)

    if shape == "sine":
        out = np.sin(2.0 * np.pi * phase_arr)

    elif shape == "saw":
        # Rising ramp from -1 to +1
        out = 2.0 * phase_arr - 1.0

    elif shape == "square":
        out = np.where(phase_arr < 0.5, 1.0, -1.0)

    elif shape == "triangle":
        out = 2.0 * np.abs(2.0 * phase_arr - 1.0) - 1.0

    elif shape == "sample_hold":
        # Generate one random value per LFO cycle.  A new value is latched
        # each time the phase wraps past zero.
        out = np.empty(num_samples, dtype=np.float64)
        rng = np.random.RandomState(seed=42)
        current_value = rng.uniform(-1.0, 1.0)
        prev_phase = phase

        for i in range(num_samples):
            p = phase_arr[i]
            # Detect wrap (new cycle) when phase decreases relative to previous
            if p < prev_phase and i > 0:
                current_value = rng.uniform(-1.0, 1.0)
            out[i] = current_value
            prev_phase = p

    else:
        # Should not reach here due to the check above.
        raise AssertionError(f"Unhandled shape: {shape}")

    out = out * depth

    final_phase = float(phase_arr[-1]) if num_samples > 0 else phase
    return out.astype(np.float32), final_phase


# ---------------------------------------------------------------------------
# 8b. Tempo-synced LFO
# ---------------------------------------------------------------------------

# Note-division lookup: maps division string to fraction of a whole note.
_NOTE_DIVISIONS: dict[str, float] = {
    "1/1": 1.0,       # whole note
    "1/2": 0.5,       # half note
    "1/3": 1.0 / 3,   # whole-note triplet
    "1/4": 0.25,      # quarter note
    "1/6": 1.0 / 6,   # eighth-note triplet
    "1/8": 0.125,     # eighth note
    "1/16": 0.0625,   # sixteenth note
}


def render_lfo_tempo_synced(
    division: str,
    num_samples: int,
    sample_rate: int = 44100,
    bpm: float = 140.0,
    shape: str = "sine",
    phase: float = 0.0,
    depth: float = 1.0,
) -> tuple[AudioArray, float]:
    """Render a tempo-synchronised LFO.

    Converts a musical note division and BPM into an LFO rate in Hz, then
    delegates to :func:`render_lfo`.

    Parameters
    ----------
    division:
        Note division string, e.g. ``"1/4"`` (quarter note), ``"1/8"``,
        ``"1/16"``, ``"1/2"``, ``"1/1"``, ``"1/3"`` (triplet quarter),
        ``"1/6"`` (triplet eighth).
    num_samples:
        Number of output samples.
    sample_rate:
        Sampling rate in Hz.
    bpm:
        Tempo in beats per minute.
    shape:
        LFO waveform shape (see :func:`render_lfo`).
    phase:
        Initial phase in [0, 1).
    depth:
        Output amplitude scaling.

    Returns
    -------
    (lfo_signal, final_phase)

    Raises
    ------
    ValueError
        If *division* is not recognised.
    """
    if division not in _NOTE_DIVISIONS:
        raise ValueError(
            f"Unknown note division {division!r}. "
            f"Must be one of {sorted(_NOTE_DIVISIONS.keys())}"
        )

    # Duration of one whole note in seconds = 4 beats / (bpm / 60)
    whole_note_seconds = 4.0 * 60.0 / bpm
    # Duration of the chosen division in seconds
    division_seconds = whole_note_seconds * _NOTE_DIVISIONS[division]
    # LFO rate = one cycle per division
    rate_hz = 1.0 / division_seconds

    return render_lfo(
        rate_hz=rate_hz,
        num_samples=num_samples,
        sample_rate=sample_rate,
        shape=shape,
        phase=phase,
        depth=depth,
    )
