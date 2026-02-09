"""Digital effects processors for aggressive bass music production.

Provides bitcrushing, ring modulation, frequency shifting, phasing,
flanging, decimation, and wavefolding -- the essential toolkit for
harsh digital textures, metallic resonances, and lo-fi grit in
dubstep, riddim, and neurofunk sound design.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal

from engine.core.types import AudioArray


# ---------------------------------------------------------------------------
# Bitcrushing
# ---------------------------------------------------------------------------


def bitcrush(
    audio: AudioArray,
    bit_depth: int = 8,
    sample_rate_reduction: int = 1,
) -> AudioArray:
    """Bit depth reduction and sample rate decimation for lo-fi digital grit.

    Combines two independent degradation stages:

    1. **Bit depth reduction** -- quantises the signal to a reduced number
       of amplitude levels, producing staircase-like waveforms with
       harsh quantisation noise.
    2. **Sample rate reduction** -- holds every *N*-th sample (zero-order
       hold), discarding inter-sample detail for that characteristic
       crunchy aliased texture.

    Parameters
    ----------
    audio:
        Input signal (mono float32).
    bit_depth:
        Target bit depth for quantisation. 16 is CD quality, 8 is
        classic chiptune, 4 is extreme destruction. Must be >= 1.
    sample_rate_reduction:
        Zero-order hold factor. 1 = no change, 4 = only every 4th
        sample is kept (rest are held). Must be >= 1.

    Returns
    -------
    AudioArray
        Crushed signal clamped to [-1, 1].
    """
    if audio.size == 0:
        return audio.copy()

    bit_depth = max(1, int(bit_depth))
    sample_rate_reduction = max(1, int(sample_rate_reduction))

    # -- bit depth reduction -------------------------------------------------
    levels = 2.0 ** (bit_depth - 1)
    out = np.floor(audio * levels) / levels

    # -- sample rate reduction (zero-order hold) -----------------------------
    if sample_rate_reduction > 1:
        factor = sample_rate_reduction
        # Downsample then repeat to hold values.
        decimated = out[::factor]
        out = np.repeat(decimated, factor)
        # Trim or pad to match original length.
        if len(out) > len(audio):
            out = out[: len(audio)]
        elif len(out) < len(audio):
            out = np.pad(out, (0, len(audio) - len(out)), mode="edge")

    return np.clip(out, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Ring modulation
# ---------------------------------------------------------------------------


def ring_modulate(
    audio: AudioArray,
    carrier_freq: float,
    sample_rate: int,
    mix: float = 1.0,
) -> AudioArray:
    """Ring modulation -- multiply signal by a sine-wave carrier.

    Ring modulation produces sum and difference frequencies of every
    spectral component in the input and the carrier, creating metallic,
    inharmonic, robotic tones.  Setting the carrier in the 50--500 Hz
    range on bass sounds yields aggressive, transformer-like textures
    common in neurofunk and riddim.

    Parameters
    ----------
    audio:
        Input signal (mono float32).
    carrier_freq:
        Carrier oscillator frequency in Hz.
    sample_rate:
        Sample rate in Hz.
    mix:
        Dry/wet balance. 0.0 = fully dry, 1.0 = fully ring-modulated.

    Returns
    -------
    AudioArray
        Ring-modulated signal.
    """
    if audio.size == 0:
        return audio.copy()

    mix = float(np.clip(mix, 0.0, 1.0))
    t = np.arange(len(audio), dtype=np.float64) / sample_rate
    carrier = np.sin(2.0 * np.pi * carrier_freq * t)

    wet = audio.astype(np.float64) * carrier
    out = wet * mix + audio.astype(np.float64) * (1.0 - mix)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Frequency shifting (single-sideband)
# ---------------------------------------------------------------------------


def frequency_shift(
    audio: AudioArray,
    shift_hz: float,
    sample_rate: int,
) -> AudioArray:
    """Single-sideband frequency shift via the Hilbert transform.

    Unlike pitch shifting (which preserves harmonic ratios), frequency
    shifting adds a constant offset to every spectral component.  This
    breaks harmonic relationships, creating eerie detuned textures --
    useful for evolving pads or metallic bass design.

    A positive *shift_hz* shifts upward (upper sideband); negative
    shifts downward.

    Parameters
    ----------
    audio:
        Input signal (mono float32).
    shift_hz:
        Frequency shift amount in Hz (positive = up, negative = down).
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    AudioArray
        Frequency-shifted signal.
    """
    if audio.size == 0:
        return audio.copy()

    # Analytic signal via Hilbert transform.
    analytic = scipy_signal.hilbert(audio.astype(np.float64))

    t = np.arange(len(audio), dtype=np.float64) / sample_rate
    shift_carrier = np.exp(1j * 2.0 * np.pi * shift_hz * t)

    shifted = analytic * shift_carrier
    return np.real(shifted).astype(np.float32)


# ---------------------------------------------------------------------------
# Phaser
# ---------------------------------------------------------------------------


class Phaser:
    """Multi-stage allpass phaser with LFO modulation.

    Chains *num_stages* first-order allpass filters whose coefficients
    are swept by a sine LFO, producing the characteristic phaser
    notch-sweep.  A feedback path deepens the effect for more
    pronounced comb-filter resonances.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    num_stages:
        Number of cascaded allpass stages. More stages = more notches.
    rate_hz:
        LFO rate in Hz.
    depth:
        LFO depth (0.0--1.0). Controls how far the notches sweep.
    feedback:
        Feedback coefficient (-1.0 to 1.0). Higher absolute values
        produce sharper, more resonant notches.
    min_freq:
        Minimum allpass centre frequency in Hz.
    max_freq:
        Maximum allpass centre frequency in Hz.
    """

    def __init__(
        self,
        sample_rate: int,
        num_stages: int = 6,
        rate_hz: float = 0.5,
        depth: float = 0.8,
        feedback: float = 0.5,
        min_freq: float = 200.0,
        max_freq: float = 4000.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.num_stages = max(1, int(num_stages))
        self.rate_hz = rate_hz
        self.depth = float(np.clip(depth, 0.0, 1.0))
        self.feedback = float(np.clip(feedback, -1.0, 1.0))
        self.min_freq = min_freq
        self.max_freq = max_freq

        # Per-stage state: previous input and output for the allpass filter.
        self._x_prev = np.zeros(self.num_stages, dtype=np.float64)
        self._y_prev = np.zeros(self.num_stages, dtype=np.float64)
        self._feedback_sample: float = 0.0
        self._lfo_phase: float = 0.0

    def _allpass_coefficient(self, fc: float) -> float:
        """Compute the first-order allpass coefficient for centre frequency *fc*.

        The standard bilinear-transform allpass formula:
        ``a = (1 - tan(pi * fc / sr)) / (1 + tan(pi * fc / sr))``
        """
        # Guard against extreme frequencies that would blow up tan().
        fc = max(1.0, min(fc, self.sample_rate * 0.49))
        tan_val = np.tan(np.pi * fc / self.sample_rate)
        return (1.0 - tan_val) / (1.0 + tan_val)

    def process(self, audio: AudioArray) -> AudioArray:
        """Process *audio* through the phaser chain.

        Parameters
        ----------
        audio:
            Input signal (mono float32).

        Returns
        -------
        AudioArray
            Phased signal (dry + wet mix producing notch cancellation).
        """
        if audio.size == 0:
            return audio.copy()

        n = len(audio)
        out = np.empty(n, dtype=np.float64)
        signal = audio.astype(np.float64)

        lfo_inc = 2.0 * np.pi * self.rate_hz / self.sample_rate

        for i in range(n):
            # --- LFO ----------------------------------------------------------
            lfo = (np.sin(self._lfo_phase) + 1.0) * 0.5  # 0..1
            self._lfo_phase += lfo_inc
            if self._lfo_phase >= 2.0 * np.pi:
                self._lfo_phase -= 2.0 * np.pi

            # Map LFO to frequency range, scaled by depth.
            fc = self.min_freq + (self.max_freq - self.min_freq) * lfo * self.depth
            coeff = self._allpass_coefficient(fc)

            # --- feed input with feedback -------------------------------------
            x = signal[i] + self._feedback_sample * self.feedback

            # --- cascade of allpass filters -----------------------------------
            for s in range(self.num_stages):
                y = -coeff * x + self._x_prev[s] + coeff * self._y_prev[s]
                self._x_prev[s] = x
                self._y_prev[s] = y
                x = y  # feed into next stage

            self._feedback_sample = x

            # Mix dry + wet (allpass output) -- their combination creates
            # the characteristic notch cancellation.
            out[i] = (signal[i] + x) * 0.5

        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Flanger
# ---------------------------------------------------------------------------


class Flanger:
    """Short modulated delay flanger effect.

    A short delay line (typically 0.5--5 ms) is modulated by a sine
    LFO, creating comb-filter interference patterns that sweep through
    the spectrum.  With high feedback the metallic, jet-engine resonance
    intensifies -- perfect for aggressive bass sound design.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    rate_hz:
        LFO rate in Hz.
    depth:
        LFO depth (0.0--1.0). Controls the width of the delay sweep.
    feedback:
        Feedback coefficient (-1.0 to 1.0).
    min_delay_ms:
        Minimum delay time in milliseconds.
    max_delay_ms:
        Maximum delay time in milliseconds.
    """

    def __init__(
        self,
        sample_rate: int,
        rate_hz: float = 0.3,
        depth: float = 0.5,
        feedback: float = 0.5,
        min_delay_ms: float = 0.5,
        max_delay_ms: float = 5.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.rate_hz = rate_hz
        self.depth = float(np.clip(depth, 0.0, 1.0))
        self.feedback = float(np.clip(feedback, -1.0, 1.0))
        self.min_delay_ms = min_delay_ms
        self.max_delay_ms = max_delay_ms

        # Circular buffer -- large enough for the maximum delay plus margin.
        max_delay_samples = int(self.max_delay_ms * sample_rate / 1000.0) + 2
        self._buffer_size = max_delay_samples + 1
        self._buffer = np.zeros(self._buffer_size, dtype=np.float64)
        self._write_pos: int = 0
        self._lfo_phase: float = 0.0

    def _read_interpolated(self, delay_samples: float) -> float:
        """Read from the circular buffer with linear interpolation."""
        read_pos = self._write_pos - delay_samples
        idx0 = int(np.floor(read_pos))
        frac = read_pos - idx0

        idx0 = idx0 % self._buffer_size
        idx1 = (idx0 + 1) % self._buffer_size

        return self._buffer[idx0] * (1.0 - frac) + self._buffer[idx1] * frac

    def process(self, audio: AudioArray) -> AudioArray:
        """Process *audio* through the flanger.

        Parameters
        ----------
        audio:
            Input signal (mono float32).

        Returns
        -------
        AudioArray
            Flanged signal (dry + wet summed).
        """
        if audio.size == 0:
            return audio.copy()

        n = len(audio)
        out = np.empty(n, dtype=np.float64)
        signal = audio.astype(np.float64)

        lfo_inc = 2.0 * np.pi * self.rate_hz / self.sample_rate
        min_delay_samp = self.min_delay_ms * self.sample_rate / 1000.0
        max_delay_samp = self.max_delay_ms * self.sample_rate / 1000.0

        for i in range(n):
            # --- LFO (unipolar 0..1) ------------------------------------------
            lfo = (np.sin(self._lfo_phase) + 1.0) * 0.5
            self._lfo_phase += lfo_inc
            if self._lfo_phase >= 2.0 * np.pi:
                self._lfo_phase -= 2.0 * np.pi

            # Current delay in samples, modulated by LFO and depth.
            delay_samp = min_delay_samp + (
                (max_delay_samp - min_delay_samp) * lfo * self.depth
            )

            # Read delayed sample with linear interpolation.
            delayed = self._read_interpolated(delay_samp)

            # Write input + feedback into the buffer.
            self._buffer[self._write_pos] = signal[i] + delayed * self.feedback
            self._write_pos = (self._write_pos + 1) % self._buffer_size

            # Output = dry + wet.
            out[i] = signal[i] + delayed

        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Decimation
# ---------------------------------------------------------------------------


def decimate(
    audio: AudioArray,
    factor: int,
    sample_rate: int,
) -> AudioArray:
    """Aggressive sample decimation without anti-aliasing.

    Reduces the effective sample rate by *factor* using zero-order hold
    (no pre-filtering), intentionally allowing aliased frequencies to
    fold back into the audible range.  This produces the harsh, brittle
    digital sound distinct from :func:`bitcrush`, which targets
    amplitude quantisation.

    Parameters
    ----------
    audio:
        Input signal (mono float32).
    factor:
        Decimation factor. 2 = half the effective sample rate, etc.
        Must be >= 1.
    sample_rate:
        Original sample rate in Hz (documented for API consistency;
        not used in the computation since we intentionally skip
        anti-aliasing).

    Returns
    -------
    AudioArray
        Decimated signal at the original length (zero-order held).
    """
    if audio.size == 0:
        return audio.copy()

    factor = max(1, int(factor))
    if factor == 1:
        return audio.copy()

    # Zero-order hold: keep every factor-th sample, repeat the rest.
    decimated = audio[::factor]
    out = np.repeat(decimated, factor)

    # Match original length.
    if len(out) > len(audio):
        out = out[: len(audio)]
    elif len(out) < len(audio):
        # Pad with the last held value.
        out = np.pad(out, (0, len(audio) - len(out)), mode="edge")

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Wavefolding
# ---------------------------------------------------------------------------


def wavefold(
    audio: AudioArray,
    threshold: float = 0.5,
    stages: int = 3,
) -> AudioArray:
    """Multi-stage wavefolding for dense harmonic generation.

    Each stage reflects the signal back when it exceeds *threshold*,
    progressively creating denser and more complex harmonic spectra
    from simple input waveforms.  Unlike the single-pass
    :func:`~engine.synthesis.waveshaping.foldback_distortion`, this
    function applies a controlled number of discrete folding passes
    and normalises the output to prevent runaway gain.

    Parameters
    ----------
    audio:
        Input signal (mono float32).
    threshold:
        Fold boundary. Lower values produce more aggressive folding
        for the same input level. Must be > 0.
    stages:
        Number of sequential folding passes. Each pass increases
        harmonic density. Must be >= 1.

    Returns
    -------
    AudioArray
        Wavefolded signal normalised to [-1, 1].
    """
    if audio.size == 0:
        return audio.copy()

    threshold = max(1e-6, float(threshold))
    stages = max(1, int(stages))

    out = audio.astype(np.float64)

    for _ in range(stages):
        # Reflect signal at +/- threshold boundary.
        # Map into a space where folding is a modular arithmetic operation:
        #   shift so that 0 corresponds to -threshold
        #   fold within [0, 2*threshold] using triangle-wave wrapping
        shifted = out + threshold  # now range of interest is [0, 2*threshold]
        period = 2.0 * threshold
        # Triangle wave fold: use modular position within one period.
        mod = np.mod(shifted, period)
        # Determine which half of the period we're in for reflection.
        cycle = np.floor(np.mod(shifted / period, 2.0))
        # Even cycles: ascending; odd cycles: descending (reflected).
        folded = np.where(cycle == 0, mod, period - mod)
        out = folded - threshold  # shift back to [-threshold, +threshold]

    # Normalise to [-1, 1] to prevent excessive gain buildup.
    peak = np.max(np.abs(out))
    if peak > 0.0:
        out = out / peak

    return out.astype(np.float32)
