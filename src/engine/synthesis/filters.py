"""Reusable resonant filters, portamento, sub-harmonic generation, and unison engine.

Provides sample-accurate filter implementations (Moog ladder, state variable,
comb), frequency glide generators, sub-harmonic synthesis, and a configurable
unison voice engine -- the core toolkit for deep, warm, and wide bass sounds.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import signal as scipy_signal

from engine.core.types import AudioArray, Note
from engine.synthesis.oscillators import (
    midi_to_hz,
    render_saw,
    render_sine,
    render_square,
)


# ---------------------------------------------------------------------------
# 1. MoogLadder -- Moog-style 4-pole resonant ladder filter
# ---------------------------------------------------------------------------


class MoogLadder:
    """Moog-style 4-pole (24 dB/oct) resonant lowpass ladder filter.

    Based on the Huovilainen improved non-linear Moog ladder model.
    Supports per-sample cutoff modulation for filter sweeps.

    The classic Moog ladder sound comes from four cascaded one-pole
    sections with ``tanh`` saturation at each stage and a resonance
    feedback path from the fourth stage back to the input.  This
    produces the characteristically warm, fat, and slightly compressed
    tone that defines analogue-style bass synthesis.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.

    Examples
    --------
    ::

        filt = MoogLadder(sample_rate=44100)
        filtered = filt.process(saw_audio, cutoff_hz=800.0, resonance=0.6)
    """

    def __init__(self, sample_rate: int = 44100) -> None:
        self._sample_rate = sample_rate
        # Four cascaded one-pole stage states (float64 for precision).
        self._stage: list[float] = [0.0, 0.0, 0.0, 0.0]
        # One-sample delay per stage for the Huovilainen model.
        self._delay: list[float] = [0.0, 0.0, 0.0, 0.0]

    def process(
        self,
        audio: AudioArray,
        cutoff_hz: float | AudioArray,
        resonance: float = 0.5,
    ) -> AudioArray:
        """Process audio through the ladder filter.

        Parameters
        ----------
        audio:
            Input signal (mono float32).
        cutoff_hz:
            Filter cutoff frequency.  May be a scalar (static cutoff) or a
            per-sample float array of the same length as *audio* for
            modulated filter sweeps (e.g. from an LFO or envelope).
        resonance:
            Resonance amount in [0.0, 1.0].  0.0 produces no resonance;
            1.0 drives the filter to self-oscillation.

        Returns
        -------
        AudioArray
            Filtered signal with the same length as *audio*.

        Notes
        -----
        Uses the Huovilainen model per sample:

        * Compute normalised frequency ``f = 2.0 * cutoff / sample_rate``.
        * Compute feedback gain ``k = 4.0 * resonance``.
        * For each of four stages:
          ``stage[i] += f * (tanh(input) - tanh(stage[i]))``
          where the input to the first stage is ``x - k * delay[3]``
          (the delayed fourth-stage output feeds back to the input).
        * ``tanh`` saturation at each stage provides the characteristic
          non-linear warmth.
        * Output = ``stage[3]`` (the 24 dB/oct lowpass output).
        """
        n = len(audio)
        if n == 0:
            return audio.copy()

        # Prepare per-sample cutoff array.
        if isinstance(cutoff_hz, np.ndarray):
            if cutoff_hz.shape[0] != n:
                raise ValueError(
                    f"cutoff_hz array length ({cutoff_hz.shape[0]}) must equal "
                    f"audio length ({n})"
                )
            cutoff_arr = cutoff_hz.astype(np.float64)
        else:
            cutoff_arr = np.full(n, float(cutoff_hz), dtype=np.float64)

        resonance = float(np.clip(resonance, 0.0, 1.0))
        k = 4.0 * resonance

        sr = float(self._sample_rate)
        signal = audio.astype(np.float64)
        out = np.empty(n, dtype=np.float64)

        # Local references for the inner loop.
        stage = self._stage
        delay = self._delay
        _tanh = math.tanh

        for i in range(n):
            # Normalised cutoff frequency, clamped to safe range.
            fc = cutoff_arr[i]
            f = 2.0 * fc / sr
            f = max(0.0, min(f, 0.99))

            # Input with resonance feedback (from delayed 4th stage output).
            x = signal[i] - k * delay[3]

            # Four cascaded one-pole stages with tanh saturation.
            stage[0] += f * (_tanh(x) - _tanh(stage[0]))
            delay[0] = stage[0]

            stage[1] += f * (_tanh(stage[0]) - _tanh(stage[1]))
            delay[1] = stage[1]

            stage[2] += f * (_tanh(stage[1]) - _tanh(stage[2]))
            delay[2] = stage[2]

            stage[3] += f * (_tanh(stage[2]) - _tanh(stage[3]))
            delay[3] = stage[3]

            out[i] = stage[3]

        return out.astype(np.float32)

    def reset(self) -> None:
        """Reset filter state to zero."""
        self._stage = [0.0, 0.0, 0.0, 0.0]
        self._delay = [0.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# 2. SVFilter -- State Variable Filter
# ---------------------------------------------------------------------------


class SVFilter:
    """State variable filter with simultaneous lowpass, highpass, bandpass, and notch outputs.

    Supports per-sample cutoff modulation with stable behaviour.  The
    appropriate output is selected via the *mode* parameter.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.

    Examples
    --------
    ::

        svf = SVFilter(sample_rate=44100)
        lp_out = svf.process(audio, cutoff_hz=1200.0, resonance=0.7, mode="lowpass")
        svf.reset()
        bp_out = svf.process(audio, cutoff_hz=1200.0, resonance=0.7, mode="bandpass")
    """

    _VALID_MODES = frozenset({"lowpass", "highpass", "bandpass", "notch"})

    def __init__(self, sample_rate: int = 44100) -> None:
        self._sample_rate = sample_rate
        self._lp: float = 0.0
        self._bp: float = 0.0

    def process(
        self,
        audio: AudioArray,
        cutoff_hz: float | AudioArray,
        resonance: float = 0.5,
        mode: str = "lowpass",
    ) -> AudioArray:
        """Process audio through the state variable filter.

        Parameters
        ----------
        audio:
            Input signal (mono float32).
        cutoff_hz:
            Filter cutoff frequency.  Scalar or per-sample array.
        resonance:
            Resonance in [0.0, 1.0].  0.0 is wide/flat, 1.0 is sharp
            and approaching self-oscillation.
        mode:
            Filter output to return.  One of ``"lowpass"``, ``"highpass"``,
            ``"bandpass"``, ``"notch"``.

        Returns
        -------
        AudioArray
            Filtered signal with the same length as *audio*.

        Notes
        -----
        SVF equations per sample::

            f  = 2 * sin(pi * cutoff / sample_rate)
            q  = 1.0 - resonance          (damping coefficient)
            hp = x - lp - q * bp
            bp += f * hp
            lp += f * bp
            notch = hp + lp
        """
        if mode not in self._VALID_MODES:
            raise ValueError(
                f"Unknown mode {mode!r}. Must be one of {sorted(self._VALID_MODES)}"
            )

        n = len(audio)
        if n == 0:
            return audio.copy()

        # Prepare per-sample cutoff.
        if isinstance(cutoff_hz, np.ndarray):
            if cutoff_hz.shape[0] != n:
                raise ValueError(
                    f"cutoff_hz array length ({cutoff_hz.shape[0]}) must equal "
                    f"audio length ({n})"
                )
            cutoff_arr = cutoff_hz.astype(np.float64)
        else:
            cutoff_arr = np.full(n, float(cutoff_hz), dtype=np.float64)

        resonance = float(np.clip(resonance, 0.0, 1.0))
        q = 1.0 - resonance  # damping

        sr = float(self._sample_rate)
        signal = audio.astype(np.float64)
        out = np.empty(n, dtype=np.float64)

        lp = self._lp
        bp = self._bp

        for i in range(n):
            fc = cutoff_arr[i]
            # Clamp to a safe range to prevent instability.
            fc = max(1.0, min(fc, sr * 0.49))
            f = 2.0 * math.sin(math.pi * fc / sr)

            hp = signal[i] - lp - q * bp
            bp += f * hp
            lp += f * bp

            if mode == "lowpass":
                out[i] = lp
            elif mode == "highpass":
                out[i] = hp
            elif mode == "bandpass":
                out[i] = bp
            else:  # notch
                out[i] = hp + lp

        self._lp = lp
        self._bp = bp

        return out.astype(np.float32)

    def reset(self) -> None:
        """Reset filter state."""
        self._lp = 0.0
        self._bp = 0.0


# ---------------------------------------------------------------------------
# 3. CombFilter -- feedback comb filter
# ---------------------------------------------------------------------------


class CombFilter:
    """Feedback comb filter for metallic resonance and Karplus-Strong-like sounds.

    A delay line with a feedback path creates a series of evenly spaced
    spectral peaks (a comb).  A one-pole lowpass in the feedback loop
    adds damping so higher harmonics decay faster -- the basis of
    plucked-string and metallic percussion synthesis.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    max_delay_ms:
        Maximum delay time in milliseconds.  Determines the internal
        buffer size.

    Examples
    --------
    ::

        comb = CombFilter(sample_rate=44100, max_delay_ms=50.0)
        metallic = comb.process(noise_burst, delay_ms=5.0, feedback=0.9, damping=0.4)
    """

    def __init__(self, sample_rate: int = 44100, max_delay_ms: float = 50.0) -> None:
        self._sample_rate = sample_rate
        self._max_delay_samples = int(max_delay_ms * sample_rate / 1000.0) + 1
        self._buffer = np.zeros(self._max_delay_samples, dtype=np.float64)
        self._write_pos: int = 0
        # One-pole lowpass state for the damping filter in the feedback loop.
        self._damp_state: float = 0.0

    def process(
        self,
        audio: AudioArray,
        delay_ms: float,
        feedback: float = 0.5,
        damping: float = 0.3,
    ) -> AudioArray:
        """Process audio through the feedback comb filter.

        Parameters
        ----------
        audio:
            Input signal (mono float32).
        delay_ms:
            Delay time in milliseconds.  Controls the pitch of the
            resonance (f = 1000 / delay_ms Hz).
        feedback:
            Feedback amount in [0.0, 0.99].  Higher values produce longer
            resonance and more metallic character.
        damping:
            One-pole lowpass coefficient for the feedback path in [0.0, 1.0].
            0.0 = no damping (all harmonics ring equally), 1.0 = heavy
            damping (higher harmonics die out quickly, softer tone).

        Returns
        -------
        AudioArray
            Comb-filtered signal.
        """
        n = len(audio)
        if n == 0:
            return audio.copy()

        feedback = float(np.clip(feedback, 0.0, 0.99))
        damping = float(np.clip(damping, 0.0, 1.0))

        delay_samples = delay_ms * self._sample_rate / 1000.0
        delay_samples = max(1.0, min(delay_samples, self._max_delay_samples - 1))

        # Integer and fractional parts for linear interpolation.
        delay_int = int(math.floor(delay_samples))
        delay_frac = delay_samples - delay_int

        signal = audio.astype(np.float64)
        out = np.empty(n, dtype=np.float64)
        buf = self._buffer
        buf_size = self._max_delay_samples
        wp = self._write_pos
        damp = self._damp_state

        for i in range(n):
            # Read from circular buffer with linear interpolation.
            read_pos_0 = (wp - delay_int) % buf_size
            read_pos_1 = (wp - delay_int - 1) % buf_size
            delayed = buf[read_pos_0] * (1.0 - delay_frac) + buf[read_pos_1] * delay_frac

            # One-pole lowpass damping in the feedback path.
            damp = damp * damping + delayed * (1.0 - damping)

            # Write input + damped feedback into the buffer.
            buf[wp] = signal[i] + damp * feedback
            wp = (wp + 1) % buf_size

            # Output is the delayed signal.
            out[i] = delayed

        self._write_pos = wp
        self._damp_state = damp

        return out.astype(np.float32)

    def reset(self) -> None:
        """Reset buffer and filter state."""
        self._buffer[:] = 0.0
        self._write_pos = 0
        self._damp_state = 0.0


# ---------------------------------------------------------------------------
# 4. portamento -- frequency glide generator
# ---------------------------------------------------------------------------


def portamento(
    notes: Sequence[Note],
    glide_time: float,
    total_samples: int,
    sample_rate: int,
    bpm: float,
    curve: str = "exponential",
) -> AudioArray:
    """Generate a per-sample frequency array with portamento between notes.

    Converts a sequence of :class:`~engine.core.types.Note` events into a
    continuous frequency curve that glides smoothly between pitches.  The
    resulting array can be passed directly to ``render_saw(freq_array, ...)``
    or ``render_sine(freq_array, ...)`` for gliding bass lines.

    Parameters
    ----------
    notes:
        List of Note objects, sorted by start time (in beats).
    glide_time:
        Glide time in seconds between consecutive notes.
    total_samples:
        Total output length in samples.
    sample_rate:
        Sample rate in Hz.
    bpm:
        Tempo in beats per minute (used to convert beat positions to
        sample positions).
    curve:
        ``"exponential"`` for log-frequency interpolation (perceptually
        even pitch glide) or ``"linear"`` for linear Hz interpolation.

    Returns
    -------
    AudioArray
        Per-sample frequency array (float32) of length *total_samples*.
    """
    if total_samples <= 0:
        return np.empty(0, dtype=np.float32)

    if not notes:
        return np.zeros(total_samples, dtype=np.float32)

    # Sort notes by start time.
    sorted_notes = sorted(notes, key=lambda n: n.start)

    # Conversion factor: beats to samples.
    beats_to_samples = (60.0 / bpm) * sample_rate
    glide_samples = int(glide_time * sample_rate)

    freq_out = np.zeros(total_samples, dtype=np.float64)

    # Build per-note frequency regions.
    note_regions: list[tuple[int, int, float]] = []
    for note in sorted_notes:
        start_sample = int(note.start * beats_to_samples)
        end_sample = int(note.end * beats_to_samples)
        freq = midi_to_hz(note.pitch)
        note_regions.append((start_sample, end_sample, freq))

    # Fill constant frequency for each note region.
    for start_s, end_s, freq in note_regions:
        s = max(0, start_s)
        e = min(total_samples, end_s)
        if s < e:
            freq_out[s:e] = freq

    # Apply glide between consecutive notes.
    for idx in range(1, len(note_regions)):
        _, _, prev_freq = note_regions[idx - 1]
        curr_start, _, curr_freq = note_regions[idx]

        if glide_samples <= 0 or curr_start <= 0:
            continue

        # Glide region ends at the start of the current note.
        glide_end = min(curr_start, total_samples)
        glide_begin = max(0, glide_end - glide_samples)

        if glide_begin >= glide_end:
            continue

        glide_len = glide_end - glide_begin
        t = np.linspace(0.0, 1.0, glide_len, endpoint=False, dtype=np.float64)

        if curve == "exponential" and prev_freq > 0.0 and curr_freq > 0.0:
            # Interpolate in log-frequency space for perceptually even glide.
            log_prev = math.log(prev_freq)
            log_curr = math.log(curr_freq)
            freq_out[glide_begin:glide_end] = np.exp(
                log_prev + (log_curr - log_prev) * t
            )
        else:
            # Linear Hz interpolation.
            freq_out[glide_begin:glide_end] = prev_freq + (curr_freq - prev_freq) * t

    # Hold the last note's frequency past its end until the buffer ends.
    if note_regions:
        last_start, last_end, last_freq = note_regions[-1]
        hold_start = min(total_samples, last_end)
        if hold_start < total_samples:
            freq_out[hold_start:total_samples] = last_freq

    return freq_out.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. generate_sub_harmonic -- sub-bass generator
# ---------------------------------------------------------------------------


def generate_sub_harmonic(
    audio: AudioArray,
    sample_rate: int,
    octaves_down: int = 1,
    mix: float = 0.5,
) -> AudioArray:
    """Generate sub-harmonics below the input signal.

    Detects the fundamental frequency of the input via zero-crossing
    analysis, then synthesises a sine wave at a sub-octave (or lower)
    of that frequency.  The sub is lowpass-filtered to keep it clean
    and mixed with the original signal.

    For bass music, this adds sub-bass weight to any sound -- thickening
    saw basses, adding rumble to reese patches, and filling out the
    30--60 Hz range on club systems.

    Parameters
    ----------
    audio:
        Input signal (mono float32).
    sample_rate:
        Sample rate in Hz.
    octaves_down:
        Number of octaves below the detected fundamental to generate.
        1 = one octave down (half the frequency), 2 = two octaves down
        (quarter frequency), etc.
    mix:
        Dry/wet balance in [0.0, 1.0].  0.0 = fully dry (original only),
        1.0 = fully wet (sub only).

    Returns
    -------
    AudioArray
        Mixed signal (original + sub-harmonic) as float32.

    Notes
    -----
    Implementation approach:

    1. Detect positive-going zero crossings in the input.
    2. Measure the period (in samples) between consecutive crossings.
    3. Smooth the period measurement with a one-pole lowpass to avoid
       glitches from noisy signals.
    4. Generate a sine wave at ``1 / (2^octaves_down)`` of the detected
       frequency.
    5. Lowpass filter the generated sub at 100 Hz for cleanness.
    6. Mix with the original signal.
    """
    n = len(audio)
    if n == 0:
        return audio.copy()

    mix = float(np.clip(mix, 0.0, 1.0))
    octaves_down = max(1, int(octaves_down))
    divisor = 2 ** octaves_down

    signal = audio.astype(np.float64)

    # --- detect zero crossings (positive-going) ---
    # A positive-going crossing occurs when sample[i-1] <= 0 and sample[i] > 0.
    crossings: list[int] = []
    for i in range(1, n):
        if signal[i - 1] <= 0.0 < signal[i]:
            crossings.append(i)

    if len(crossings) < 2:
        # Not enough crossings to detect a period -- return original.
        return audio.copy()

    # --- build per-sample frequency via smoothed period tracking ---
    sub_signal = np.zeros(n, dtype=np.float64)
    phase = 0.0
    current_period = float(crossings[1] - crossings[0])
    smoothing = 0.95  # one-pole lowpass coefficient for period tracking
    crossing_idx = 1

    for i in range(n):
        # Advance to the next crossing if we have passed the current one.
        while crossing_idx < len(crossings) - 1 and i >= crossings[crossing_idx]:
            crossing_idx += 1
            raw_period = float(crossings[crossing_idx] - crossings[crossing_idx - 1])
            # Smooth the period to prevent glitches.
            current_period = smoothing * current_period + (1.0 - smoothing) * raw_period

        if current_period > 0.0:
            # Frequency of the detected fundamental.
            freq = float(sample_rate) / current_period
            # Sub-harmonic frequency.
            sub_freq = freq / divisor
            # Accumulate phase for the sub sine wave.
            phase += sub_freq / float(sample_rate)
            phase -= math.floor(phase)

        sub_signal[i] = math.sin(2.0 * math.pi * phase)

    # --- lowpass filter the sub at 100 Hz ---
    nyq = sample_rate / 2.0
    sub_cutoff = min(100.0, nyq * 0.9)
    norm_cutoff = sub_cutoff / nyq
    if norm_cutoff < 1.0:
        sos = scipy_signal.butter(4, norm_cutoff, btype="low", output="sos")
        sub_signal = scipy_signal.sosfilt(sos, sub_signal)

    # --- mix ---
    out = signal * (1.0 - mix) + sub_signal * mix

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. UnisonEngine -- configurable unison voice engine
# ---------------------------------------------------------------------------


class UnisonEngine:
    """Configurable unison voice engine for thick bass sounds.

    Generates multiple detuned copies of an oscillator with stereo
    spread and configurable voice count.  Each voice is panned across
    the stereo field using equal-power panning for a wide, immersive
    sound.

    Parameters
    ----------
    num_voices:
        Total number of unison voices (should be odd for a centre voice).
    detune_cents:
        Maximum detune spread in cents for the outermost voice pair.
    stereo_spread:
        Stereo width in [0.0, 1.0].  0.0 = all voices centre-panned,
        1.0 = maximum stereo separation.

    Examples
    --------
    ::

        unison = UnisonEngine(num_voices=7, detune_cents=20.0, stereo_spread=0.8)
        left, right = unison.render(freq=55.0, num_samples=44100, sample_rate=44100)
    """

    # Map from oscillator name to render function.
    _OSC_MAP = {
        "saw": render_saw,
        "square": render_square,
        "sine": render_sine,
    }

    def __init__(
        self,
        num_voices: int = 5,
        detune_cents: float = 15.0,
        stereo_spread: float = 0.7,
    ) -> None:
        self.num_voices = max(1, int(num_voices))
        self.detune_cents = float(detune_cents)
        self.stereo_spread = float(np.clip(stereo_spread, 0.0, 1.0))

    def render(
        self,
        freq: float,
        num_samples: int,
        sample_rate: int,
        osc_fn: str = "saw",
    ) -> tuple[AudioArray, AudioArray]:
        """Render unison voices and return a stereo pair.

        Parameters
        ----------
        freq:
            Base frequency in Hz.
        num_samples:
            Number of output samples.
        sample_rate:
            Sample rate in Hz.
        osc_fn:
            Oscillator type per voice: ``"saw"``, ``"square"``, or ``"sine"``.

        Returns
        -------
        (left_channel, right_channel)
            Two mono float32 arrays forming a stereo pair.

        Notes
        -----
        * The centre voice is rendered at the exact *freq*.
        * Remaining voices are arranged in symmetric detuned pairs up
          to *detune_cents* apart.
        * Each voice receives a deterministic phase offset (seeded from
          voice index) for consistent results.
        * Voices are distributed across the stereo field: the centre
          voice is panned centre, detuned pairs are panned symmetrically
          towards left/right scaled by *stereo_spread*.
        * Equal-power panning is used:
          ``left_gain = cos(pan * pi/4 + pi/4)``,
          ``right_gain = sin(pan * pi/4 + pi/4)``
          where *pan* ranges from -1 (left) to +1 (right).
        * Output is normalised by ``sqrt(num_voices)`` for consistent level.
        """
        if osc_fn not in self._OSC_MAP:
            raise ValueError(
                f"Unknown osc_fn {osc_fn!r}. Must be one of {sorted(self._OSC_MAP)}"
            )

        render_func = self._OSC_MAP[osc_fn]
        nv = self.num_voices

        # Build voice parameters: (frequency, pan_position, phase_offset).
        voices: list[tuple[float, float, float]] = []

        # Centre voice.
        rng_centre = np.random.RandomState(seed=0)
        voices.append((freq, 0.0, rng_centre.random()))

        # Detuned pairs.
        num_pairs = (nv - 1) // 2
        for pair_idx in range(1, num_pairs + 1):
            # Linearly spaced detune from 0 to detune_cents.
            cents = self.detune_cents * pair_idx / max(num_pairs, 1)
            ratio = 2.0 ** (cents / 1200.0)

            # Pan positions spread symmetrically.
            pan = self.stereo_spread * pair_idx / max(num_pairs, 1)

            # Deterministic phase offsets.
            rng_up = np.random.RandomState(seed=pair_idx * 2)
            rng_dn = np.random.RandomState(seed=pair_idx * 2 + 1)

            voices.append((freq * ratio, -pan, rng_up.random()))
            voices.append((freq / ratio, pan, rng_dn.random()))

        # If num_voices is even, add one more detuned voice.
        if nv > 1 and len(voices) < nv:
            cents = self.detune_cents
            ratio = 2.0 ** (cents / 1200.0)
            pan = self.stereo_spread
            rng_extra = np.random.RandomState(seed=nv)
            voices.append((freq * ratio, -pan, rng_extra.random()))

        # Render each voice and accumulate into stereo channels.
        left_acc = np.zeros(num_samples, dtype=np.float64)
        right_acc = np.zeros(num_samples, dtype=np.float64)

        for v_freq, v_pan, v_phase in voices:
            voice_audio, _ = render_func(v_freq, num_samples, sample_rate, v_phase)
            voice_f64 = voice_audio.astype(np.float64)

            # Equal-power panning.
            # pan in [-1, +1] maps to angle in [0, pi/2].
            angle = v_pan * (math.pi / 4.0) + (math.pi / 4.0)
            left_gain = math.cos(angle)
            right_gain = math.sin(angle)

            left_acc += voice_f64 * left_gain
            right_acc += voice_f64 * right_gain

        # Normalise by sqrt(num_voices) for consistent level.
        norm = math.sqrt(len(voices))
        left_acc /= norm
        right_acc /= norm

        return left_acc.astype(np.float32), right_acc.astype(np.float32)

    def render_with_glide(
        self,
        freq_array: AudioArray,
        num_samples: int,
        sample_rate: int,
        osc_fn: str = "saw",
    ) -> tuple[AudioArray, AudioArray]:
        """Render unison with per-sample frequency for portamento.

        Each voice receives the *freq_array* with its appropriate detune
        offset applied as a multiplicative ratio, then rendered through
        the selected oscillator.

        Parameters
        ----------
        freq_array:
            Per-sample frequency array (e.g. from :func:`portamento`).
        num_samples:
            Number of output samples.
        sample_rate:
            Sample rate in Hz.
        osc_fn:
            Oscillator type: ``"saw"``, ``"square"``, or ``"sine"``.

        Returns
        -------
        (left_channel, right_channel)
            Two mono float32 arrays forming a stereo pair.
        """
        if osc_fn not in self._OSC_MAP:
            raise ValueError(
                f"Unknown osc_fn {osc_fn!r}. Must be one of {sorted(self._OSC_MAP)}"
            )

        render_func = self._OSC_MAP[osc_fn]
        nv = self.num_voices

        freq_f64 = freq_array.astype(np.float64)

        # Build voice parameters: (detune_ratio, pan_position, phase_offset).
        voices: list[tuple[float, float, float]] = []

        rng_centre = np.random.RandomState(seed=0)
        voices.append((1.0, 0.0, rng_centre.random()))

        num_pairs = (nv - 1) // 2
        for pair_idx in range(1, num_pairs + 1):
            cents = self.detune_cents * pair_idx / max(num_pairs, 1)
            ratio = 2.0 ** (cents / 1200.0)
            pan = self.stereo_spread * pair_idx / max(num_pairs, 1)

            rng_up = np.random.RandomState(seed=pair_idx * 2)
            rng_dn = np.random.RandomState(seed=pair_idx * 2 + 1)

            voices.append((ratio, -pan, rng_up.random()))
            voices.append((1.0 / ratio, pan, rng_dn.random()))

        if nv > 1 and len(voices) < nv:
            cents = self.detune_cents
            ratio = 2.0 ** (cents / 1200.0)
            pan = self.stereo_spread
            rng_extra = np.random.RandomState(seed=nv)
            voices.append((ratio, -pan, rng_extra.random()))

        left_acc = np.zeros(num_samples, dtype=np.float64)
        right_acc = np.zeros(num_samples, dtype=np.float64)

        for v_ratio, v_pan, v_phase in voices:
            # Apply detune ratio to the entire frequency array.
            detuned_freq = (freq_f64 * v_ratio).astype(np.float32)
            voice_audio, _ = render_func(detuned_freq, num_samples, sample_rate, v_phase)
            voice_f64 = voice_audio.astype(np.float64)

            angle = v_pan * (math.pi / 4.0) + (math.pi / 4.0)
            left_gain = math.cos(angle)
            right_gain = math.sin(angle)

            left_acc += voice_f64 * left_gain
            right_acc += voice_f64 * right_gain

        norm = math.sqrt(len(voices))
        left_acc /= norm
        right_acc /= norm

        return left_acc.astype(np.float32), right_acc.astype(np.float32)


# ---------------------------------------------------------------------------
# 7. pitch_envelope -- frequency sweep generator
# ---------------------------------------------------------------------------


def pitch_envelope(
    start_freq: float,
    end_freq: float,
    duration_samples: int,
    sample_rate: int,
    curve: str = "exponential",
) -> AudioArray:
    """Generate a per-sample frequency sweep from *start_freq* to *end_freq*.

    Useful for kick drum pitch drops (e.g. 200 Hz -> 40 Hz), risers,
    impacts, and any synthesis that needs a time-varying pitch.

    Parameters
    ----------
    start_freq:
        Starting frequency in Hz.
    end_freq:
        Ending frequency in Hz.
    duration_samples:
        Length of the sweep in samples.
    sample_rate:
        Sample rate in Hz (documented for API consistency; not used
        in the computation since the output is already in samples).
    curve:
        ``"exponential"`` sweeps in log-frequency space (perceptually
        even pitch change); ``"linear"`` sweeps in Hz linearly.

    Returns
    -------
    AudioArray
        Float32 array of per-sample frequencies with length
        *duration_samples*.
    """
    if duration_samples <= 0:
        return np.empty(0, dtype=np.float32)

    t = np.linspace(0.0, 1.0, duration_samples, endpoint=True, dtype=np.float64)

    if curve == "exponential" and start_freq > 0.0 and end_freq > 0.0:
        # Interpolate in log-frequency space for perceptually even sweep.
        log_start = math.log(start_freq)
        log_end = math.log(end_freq)
        freq_arr = np.exp(log_start + (log_end - log_start) * t)
    else:
        # Linear Hz sweep.
        freq_arr = start_freq + (end_freq - start_freq) * t

    return freq_arr.astype(np.float32)
