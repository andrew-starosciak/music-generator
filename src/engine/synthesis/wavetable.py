"""Wavetable oscillator with morphing and anti-aliased playback.

Provides single-cycle wavetable storage, interpolating playback with
position modulation for timbral evolution, and factory functions that
generate musically useful wavetable sets (basic waveforms, vocal
formants, digital textures, warm analogue-style shapes).

All audio output is mono float32.  Position envelopes allow smooth
sweeps through the wavetable frames over time, producing the spectral
movement that makes wavetable synthesis sound rich and alive compared
to static single-waveform oscillators.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from engine.core.types import AudioArray


# ---------------------------------------------------------------------------
# Wavetable -- stores a collection of single-cycle waveforms
# ---------------------------------------------------------------------------


class Wavetable:
    """A collection of single-cycle waveforms arranged as a 2-D array.

    Parameters
    ----------
    frames:
        2-D float32 array of shape ``(num_frames, frame_size)``.
        Each row is one single-cycle waveform.

    Attributes
    ----------
    num_frames : int
        Number of waveform frames in the table.
    frame_size : int
        Number of samples per frame (single cycle).
    data : NDArray[np.float32]
        The raw wavetable data.
    """

    def __init__(self, frames: NDArray[np.float32]) -> None:
        if frames.ndim != 2:
            raise ValueError(
                f"Expected 2-D array (num_frames, frame_size), got shape {frames.shape}"
            )
        self.data: NDArray[np.float32] = frames.astype(np.float32)
        self.num_frames: int = frames.shape[0]
        self.frame_size: int = frames.shape[1]

    def get_frame(self, index: int) -> NDArray[np.float32]:
        """Return a single frame by integer index (clamped to valid range)."""
        idx = max(0, min(index, self.num_frames - 1))
        return self.data[idx]

    def get_interpolated_frame(self, position: float) -> NDArray[np.float32]:
        """Return a frame at a fractional position via linear interpolation.

        Parameters
        ----------
        position:
            Position in [0.0, 1.0] where 0.0 is the first frame and
            1.0 is the last frame.

        Returns
        -------
        NDArray[np.float32]
            Interpolated single-cycle waveform of length ``frame_size``.
        """
        pos = float(np.clip(position, 0.0, 1.0))
        # Map [0,1] to frame index range [0, num_frames - 1]
        scaled = pos * (self.num_frames - 1)
        idx_lo = int(math.floor(scaled))
        idx_hi = min(idx_lo + 1, self.num_frames - 1)
        frac = scaled - idx_lo

        frame_lo = self.data[idx_lo].astype(np.float64)
        frame_hi = self.data[idx_hi].astype(np.float64)
        return (frame_lo * (1.0 - frac) + frame_hi * frac).astype(np.float32)


# ---------------------------------------------------------------------------
# WavetableOscillator -- plays back a wavetable with position modulation
# ---------------------------------------------------------------------------


_BL_CACHE: dict[tuple[int, int], NDArray] = {}
_BL_CACHE_MAX = 64


class WavetableOscillator:
    """Plays back a wavetable with anti-aliased, position-modulated output.

    The oscillator reads through single-cycle frames at the requested
    frequency while the *position* parameter selects (and interpolates
    between) different frames in the wavetable.  This position can be
    modulated over time by an LFO, envelope, or any per-sample control
    signal to create timbral evolution.

    Anti-aliasing is achieved by band-limiting each frame in the
    frequency domain: harmonics above Nyquist are zeroed before
    playback.  A set of mip-mapped (pre-bandlimited) frames is built
    at construction time for the given sample rate.

    Parameters
    ----------
    wavetable:
        The :class:`Wavetable` to play back.
    sample_rate:
        Sample rate in Hz.
    """

    def __init__(self, wavetable: Wavetable, sample_rate: int = 44100) -> None:
        self._wt = wavetable
        self._sr = sample_rate
        self._phase: float = 0.0

    # -----------------------------------------------------------------
    # Band-limiting helper
    # -----------------------------------------------------------------

    def _bandlimit_frame(
        self, frame: NDArray[np.float64], max_harmonic: int
    ) -> NDArray[np.float64]:
        """Zero harmonics above *max_harmonic* in the frequency domain."""
        spectrum = np.fft.rfft(frame)
        if max_harmonic + 1 < len(spectrum):
            spectrum[max_harmonic + 1 :] = 0.0
        return np.fft.irfft(spectrum, n=len(frame))

    # -----------------------------------------------------------------
    # Core render
    # -----------------------------------------------------------------

    def render(
        self,
        freq: float,
        num_samples: int,
        position: float | NDArray[np.float32] | None = None,
        sample_rate: int | None = None,
    ) -> AudioArray:
        """Render audio from the wavetable.

        Parameters
        ----------
        freq:
            Playback frequency in Hz.
        num_samples:
            Number of output samples.
        position:
            Wavetable position in [0.0, 1.0].  Can be:
            - ``None`` -- defaults to 0.5 (middle of the table).
            - A scalar float -- static position for the entire render.
            - A per-sample float32 array of length *num_samples* for
              time-varying timbral modulation.
        sample_rate:
            Override sample rate (uses oscillator default if ``None``).

        Returns
        -------
        AudioArray
            Mono float32 audio of length *num_samples*.
        """
        sr = sample_rate if sample_rate is not None else self._sr
        fs = self._wt.frame_size

        # Build per-sample position array.
        if position is None:
            pos_arr = np.full(num_samples, 0.5, dtype=np.float64)
        elif isinstance(position, np.ndarray):
            if position.shape[0] != num_samples:
                raise ValueError(
                    f"position array length ({position.shape[0]}) must equal "
                    f"num_samples ({num_samples})"
                )
            pos_arr = np.clip(position.astype(np.float64), 0.0, 1.0)
        else:
            pos_arr = np.full(num_samples, float(np.clip(position, 0.0, 1.0)), dtype=np.float64)

        # Maximum harmonic that fits below Nyquist for the given frequency.
        max_harm = max(1, int(math.floor(sr / (2.0 * max(freq, 1.0)))))

        # Phase increment per sample.
        dt = freq / sr

        # We process the entire block.  For efficiency we pre-compute
        # the two bounding frames for groups of samples that share the
        # same frame pair, but for simplicity (and because frame
        # interpolation is cheap on pre-computed band-limited data) we
        # just compute per-sample.

        out = np.empty(num_samples, dtype=np.float64)
        phase = self._phase
        nf = self._wt.num_frames

        # Pre-bandlimit all frames at the current pitch (cached).
        cache_key = (id(self._wt), max_harm)
        bl_frames = _BL_CACHE.get(cache_key)
        if bl_frames is None:
            bl_frames = np.empty((nf, fs), dtype=np.float64)
            for fi in range(nf):
                bl_frames[fi] = self._bandlimit_frame(
                    self._wt.data[fi].astype(np.float64), max_harm
                )
            if len(_BL_CACHE) >= _BL_CACHE_MAX:
                _BL_CACHE.clear()
            _BL_CACHE[cache_key] = bl_frames

        # Vectorised phase accumulation.
        phase_arr = np.cumsum(np.full(num_samples, dt, dtype=np.float64))
        phase_arr += phase
        phase_arr = np.mod(phase_arr, 1.0)

        # Convert phase to fractional sample index within the frame.
        sample_idx = phase_arr * fs  # [0, frame_size)
        idx_lo = np.floor(sample_idx).astype(np.int64)
        frac_s = sample_idx - idx_lo
        idx_lo = np.mod(idx_lo, fs)
        idx_hi = np.mod(idx_lo + 1, fs)

        # For each sample, determine the two bounding frames and blend.
        scaled_pos = pos_arr * (nf - 1)
        frame_lo = np.floor(scaled_pos).astype(np.int64)
        frame_hi = np.minimum(frame_lo + 1, nf - 1)
        frac_f = scaled_pos - frame_lo
        frame_lo = np.clip(frame_lo, 0, nf - 1)

        # Read four corner values and bilinearly interpolate:
        #   frame axis (position) x sample axis (phase).
        v00 = bl_frames[frame_lo, idx_lo]  # frame_lo, sample_lo
        v01 = bl_frames[frame_lo, idx_hi]  # frame_lo, sample_hi
        v10 = bl_frames[frame_hi, idx_lo]  # frame_hi, sample_lo
        v11 = bl_frames[frame_hi, idx_hi]  # frame_hi, sample_hi

        # Interpolate along sample axis first, then frame axis.
        interp_lo = v00 * (1.0 - frac_s) + v01 * frac_s
        interp_hi = v10 * (1.0 - frac_s) + v11 * frac_s
        out = interp_lo * (1.0 - frac_f) + interp_hi * frac_f

        # Update stored phase for block chaining.
        self._phase = float(phase_arr[-1]) if num_samples > 0 else phase

        return out.astype(np.float32)

    def reset_phase(self, phase: float = 0.0) -> None:
        """Reset the oscillator phase."""
        self._phase = phase


# ---------------------------------------------------------------------------
# Helper: build a single bandlimited frame from a harmonic series
# ---------------------------------------------------------------------------


def _build_frame_from_harmonics(
    harmonic_amps: list[float] | NDArray,
    frame_size: int = 2048,
) -> NDArray[np.float64]:
    """Synthesise a single-cycle waveform from a list of harmonic amplitudes.

    ``harmonic_amps[0]`` is the fundamental, ``harmonic_amps[1]`` is the
    2nd harmonic, etc.  The resulting waveform is normalised to [-1, 1].
    """
    n = frame_size
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float64)
    wave = np.zeros(n, dtype=np.float64)
    for k, amp in enumerate(harmonic_amps):
        if amp != 0.0:
            wave += amp * np.sin((k + 1) * t)
    peak = np.max(np.abs(wave))
    if peak > 0.0:
        wave /= peak
    return wave


def _build_frame_direct(
    func,
    frame_size: int = 2048,
) -> NDArray[np.float64]:
    """Build a frame by evaluating a function over [0, 2*pi)."""
    t = np.linspace(0.0, 2.0 * np.pi, frame_size, endpoint=False, dtype=np.float64)
    wave = func(t)
    peak = np.max(np.abs(wave))
    if peak > 0.0:
        wave /= peak
    return wave


# ---------------------------------------------------------------------------
# Factory: wt_basic -- sine -> triangle -> saw -> square
# ---------------------------------------------------------------------------


def wt_basic(num_frames: int = 128, frame_size: int = 2048) -> Wavetable:
    """Generate a wavetable morphing from sine to triangle to saw to square.

    The table is divided into three equal zones:
    - Zone 1 (frames 0 -- 1/3): sine morphs to triangle
    - Zone 2 (frames 1/3 -- 2/3): triangle morphs to saw
    - Zone 3 (frames 2/3 -- 1): saw morphs to square

    Each frame is built from an additive harmonic series with amplitudes
    interpolated between the two endpoint waveform spectra.

    Parameters
    ----------
    num_frames:
        Number of frames in the wavetable.
    frame_size:
        Samples per frame.

    Returns
    -------
    Wavetable
    """
    max_harmonics = frame_size // 4  # plenty for audible content

    # Define harmonic amplitude functions for each waveform type.
    def sine_amps(n: int) -> NDArray[np.float64]:
        a = np.zeros(n, dtype=np.float64)
        a[0] = 1.0
        return a

    def triangle_amps(n: int) -> NDArray[np.float64]:
        a = np.zeros(n, dtype=np.float64)
        for k in range(n):
            h = k + 1  # harmonic number (1-based)
            if h % 2 == 1:  # odd harmonics only
                a[k] = ((-1.0) ** ((h - 1) // 2)) / (h * h)
        return a

    def saw_amps(n: int) -> NDArray[np.float64]:
        a = np.zeros(n, dtype=np.float64)
        for k in range(n):
            h = k + 1
            a[k] = ((-1.0) ** (h + 1)) / h
        return a

    def square_amps(n: int) -> NDArray[np.float64]:
        a = np.zeros(n, dtype=np.float64)
        for k in range(n):
            h = k + 1
            if h % 2 == 1:  # odd harmonics only
                a[k] = 1.0 / h
        return a

    nh = min(max_harmonics, 256)
    amp_sine = sine_amps(nh)
    amp_tri = triangle_amps(nh)
    amp_saw = saw_amps(nh)
    amp_square = square_amps(nh)

    frames = np.empty((num_frames, frame_size), dtype=np.float64)

    zone_size = num_frames / 3.0

    for i in range(num_frames):
        if i < zone_size:
            # Sine -> Triangle
            t = i / zone_size
            amps = amp_sine * (1.0 - t) + amp_tri * t
        elif i < 2.0 * zone_size:
            # Triangle -> Saw
            t = (i - zone_size) / zone_size
            amps = amp_tri * (1.0 - t) + amp_saw * t
        else:
            # Saw -> Square
            t = (i - 2.0 * zone_size) / zone_size
            t = min(t, 1.0)
            amps = amp_saw * (1.0 - t) + amp_square * t

        frames[i] = _build_frame_from_harmonics(list(amps), frame_size)

    return Wavetable(frames.astype(np.float32))


# ---------------------------------------------------------------------------
# Factory: wt_vocal -- formant-like shapes for vowel-ish sounds
# ---------------------------------------------------------------------------


def wt_vocal(num_frames: int = 128, frame_size: int = 2048) -> Wavetable:
    """Generate a wavetable with formant-like spectral shapes.

    Morphs through five vowel-inspired spectra (A, E, I, O, U) with
    smooth transitions.  Each vowel is synthesised by boosting harmonics
    near three formant frequencies (F1, F2, F3) using Gaussian spectral
    envelopes, producing a choir/vocal quality when swept.

    Parameters
    ----------
    num_frames:
        Number of frames.
    frame_size:
        Samples per frame.

    Returns
    -------
    Wavetable
    """
    # Formant frequencies (F1, F2, F3) for a fundamental around ~100 Hz
    # so that harmonic numbers map reasonably to formant peaks.
    vowel_formants = {
        "a": [8, 12, 25],     # F1~800, F2~1200, F3~2500
        "e": [4, 20, 26],
        "i": [3, 23, 30],
        "o": [5, 8, 23],
        "u": [3.5, 6, 25],
    }
    vowel_order = ["a", "e", "i", "o", "u"]
    n_vowels = len(vowel_order)
    nh = 64  # number of harmonics

    def formant_spectrum(formant_harmonics: list[float], n_harmonics: int) -> NDArray[np.float64]:
        """Build a harmonic amplitude array with Gaussian peaks at formants."""
        amps = np.zeros(n_harmonics, dtype=np.float64)
        for k in range(n_harmonics):
            h = k + 1
            val = 0.0
            for fh in formant_harmonics:
                # Gaussian peak with Q proportional to formant frequency
                bw = max(fh * 0.15, 1.0)
                val += math.exp(-0.5 * ((h - fh) / bw) ** 2)
            amps[k] = val
        # Ensure fundamental has some presence
        amps[0] = max(amps[0], 0.5)
        return amps

    vowel_spectra = {
        v: formant_spectrum(vowel_formants[v], nh) for v in vowel_order
    }

    frames = np.empty((num_frames, frame_size), dtype=np.float64)
    frames_per_vowel = num_frames / n_vowels

    for i in range(num_frames):
        # Determine which two vowels we're between.
        pos = i / max(num_frames - 1, 1) * (n_vowels - 1)
        idx_lo = int(math.floor(pos))
        idx_hi = min(idx_lo + 1, n_vowels - 1)
        frac = pos - idx_lo

        spec_lo = vowel_spectra[vowel_order[idx_lo]]
        spec_hi = vowel_spectra[vowel_order[idx_hi]]
        blended = spec_lo * (1.0 - frac) + spec_hi * frac

        frames[i] = _build_frame_from_harmonics(list(blended), frame_size)

    return Wavetable(frames.astype(np.float32))


# ---------------------------------------------------------------------------
# Factory: wt_digital -- harsh digital textures
# ---------------------------------------------------------------------------


def wt_digital(num_frames: int = 128, frame_size: int = 2048) -> Wavetable:
    """Generate a wavetable with harsh digital textures.

    Morphs through three zones:
    - Zone 1: PWM (pulse width from 50% down to 5%)
    - Zone 2: sync-like (phase-reset harmonics creating metallic tones)
    - Zone 3: bit-reduced / quantised waveforms

    Parameters
    ----------
    num_frames:
        Number of frames.
    frame_size:
        Samples per frame.

    Returns
    -------
    Wavetable
    """
    frames = np.empty((num_frames, frame_size), dtype=np.float64)
    t = np.linspace(0.0, 1.0, frame_size, endpoint=False, dtype=np.float64)

    zone = num_frames // 3

    for i in range(num_frames):
        if i < zone:
            # Zone 1: PWM -- pulse width from 0.5 down to 0.05
            pw = 0.5 - 0.45 * (i / max(zone - 1, 1))
            wave = np.where(t < pw, 1.0, -1.0).astype(np.float64)
        elif i < 2 * zone:
            # Zone 2: Sync-like -- a saw with increasing "slave" frequency
            # ratio creating the hard-sync sweep effect.
            ratio = 1.0 + 7.0 * ((i - zone) / max(zone - 1, 1))
            slave_phase = np.mod(t * ratio, 1.0)
            wave = 2.0 * slave_phase - 1.0
        else:
            # Zone 3: Bit-reduced -- quantise a saw to fewer and fewer levels
            frac = (i - 2 * zone) / max(num_frames - 2 * zone - 1, 1)
            levels = max(2, int(64 * (1.0 - frac * 0.95)))
            saw = 2.0 * t - 1.0
            wave = np.round(saw * levels) / levels

        # Normalise
        peak = np.max(np.abs(wave))
        if peak > 0.0:
            wave /= peak
        frames[i] = wave

    return Wavetable(frames.astype(np.float32))


# ---------------------------------------------------------------------------
# Factory: wt_warm -- sine -> soft saturated sine -> warm saw
# ---------------------------------------------------------------------------


def wt_warm(num_frames: int = 128, frame_size: int = 2048) -> Wavetable:
    """Generate a warm wavetable good for pads and leads.

    Morphs through three zones:
    - Zone 1: pure sine gradually gains soft even harmonics (warm saturation)
    - Zone 2: saturated sine gains odd harmonics, evolving toward a
      mellow saw-like shape
    - Zone 3: warm saw with progressively brighter harmonic content
      (gentle high-end rolloff)

    Parameters
    ----------
    num_frames:
        Number of frames.
    frame_size:
        Samples per frame.

    Returns
    -------
    Wavetable
    """
    frames = np.empty((num_frames, frame_size), dtype=np.float64)
    t = np.linspace(0.0, 2.0 * np.pi, frame_size, endpoint=False, dtype=np.float64)

    zone = num_frames // 3

    for i in range(num_frames):
        if i < zone:
            # Zone 1: Sine -> soft saturated sine
            # Increase saturation drive from 1.0 (pure sine) to 4.0
            frac = i / max(zone - 1, 1)
            drive = 1.0 + 3.0 * frac
            wave = np.tanh(drive * np.sin(t)) / np.tanh(drive)
        elif i < 2 * zone:
            # Zone 2: Saturated sine -> mellow saw
            # Crossfade from heavily saturated sine to a soft saw
            frac = (i - zone) / max(zone - 1, 1)
            saturated = np.tanh(4.0 * np.sin(t)) / np.tanh(4.0)
            # Build a mellow saw with harmonic rolloff
            nh = 32
            saw = np.zeros(frame_size, dtype=np.float64)
            for k in range(1, nh + 1):
                # Rolloff: amplitude decreases as 1/(k * (1 + 0.5*k))
                amp = 1.0 / (k * (1.0 + 0.3 * k))
                saw += amp * np.sin(k * t)
            peak = np.max(np.abs(saw))
            if peak > 0.0:
                saw /= peak
            wave = saturated * (1.0 - frac) + saw * frac
        else:
            # Zone 3: Mellow saw -> brighter saw
            frac = (i - 2 * zone) / max(num_frames - 2 * zone - 1, 1)
            # Increase number of harmonics and reduce rolloff
            nh = int(32 + 96 * frac)  # 32 -> 128 harmonics
            rolloff = 0.3 * (1.0 - frac * 0.8)  # less rolloff = brighter
            saw = np.zeros(frame_size, dtype=np.float64)
            for k in range(1, nh + 1):
                amp = 1.0 / (k * (1.0 + rolloff * k))
                saw += amp * np.sin(k * t)
            peak = np.max(np.abs(saw))
            if peak > 0.0:
                saw /= peak
            wave = saw

        # Normalise
        peak = np.max(np.abs(wave))
        if peak > 0.0:
            wave /= peak
        frames[i] = wave

    return Wavetable(frames.astype(np.float32))
