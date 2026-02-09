"""Waveshaping distortion engine with oversampling for heavy bass sound design.

Provides a suite of transfer functions (soft clip, hard clip, tube saturation,
wavefolding, Chebyshev harmonics), an oversampling wrapper to suppress aliasing,
and a multiband distortion processor for surgical per-band destruction.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import signal as scipy_signal

from engine.core.types import AudioArray


# ---------------------------------------------------------------------------
# Transfer functions (element-wise on numpy arrays)
# ---------------------------------------------------------------------------


def soft_clip(x: AudioArray, drive: float = 1.0) -> AudioArray:
    """Warm tube-style saturation using tanh.

    ``tanh(x * drive) / tanh(drive)`` -- the normalisation by ``tanh(drive)``
    preserves unity gain at low levels so quiet signals pass through
    unchanged while loud signals are gently compressed.

    Parameters
    ----------
    x:
        Input signal array.
    drive:
        Saturation amount. 1.0 is subtle warmth, 20.0 is heavy saturation.

    Returns
    -------
    AudioArray
        Saturated signal with the same shape as *x*.
    """
    return np.tanh(x * drive) / np.tanh(drive)


def hard_clip(x: AudioArray, threshold: float = 0.8) -> AudioArray:
    """Digital hard clipping.

    ``np.clip(x, -threshold, threshold)`` -- everything above the
    threshold is flattened, creating harsh odd-order harmonics.  This is
    the aggressive, digital distortion sound.

    Parameters
    ----------
    x:
        Input signal array.
    threshold:
        Clipping ceiling (and floor, symmetrically).

    Returns
    -------
    AudioArray
        Hard-clipped signal.
    """
    return np.clip(x, -threshold, threshold)


def tube_saturation(x: AudioArray, drive: float = 2.0) -> AudioArray:
    """Asymmetric tube-style saturation via arctan.

    ``(2 / pi) * arctan(x * drive)`` -- the arctangent waveshaper adds
    even harmonics (2nd, 4th, ...) which warm up the sub bass and help it
    translate to small speakers.  The ``2 / pi`` factor keeps the output
    within [-1, 1].

    Parameters
    ----------
    x:
        Input signal array.
    drive:
        Saturation intensity.

    Returns
    -------
    AudioArray
        Saturated signal.
    """
    return (2.0 / np.pi) * np.arctan(x * drive)


def foldback_distortion(x: AudioArray, threshold: float = 0.6) -> AudioArray:
    """Wavefolding distortion.

    When the signal exceeds *threshold* it is reflected back, creating
    rich, complex harmonic content.  The fold is applied iteratively
    (up to 10 passes) so deeply overdriven signals fold multiple times.

    Parameters
    ----------
    x:
        Input signal array.
    threshold:
        Fold boundary.  Lower values produce more folds for the same
        input level.

    Returns
    -------
    AudioArray
        Folded signal.
    """
    x = np.array(x, dtype=np.float64, copy=True)
    for _ in range(10):
        mask = np.abs(x) > threshold
        if not np.any(mask):
            break
        x[mask] = 2.0 * threshold * np.sign(x[mask]) - x[mask]
    return x.astype(np.float32)


def chebyshev_harmonic(x: AudioArray, order: int = 3) -> AudioArray:
    """Generate a specific harmonic using Chebyshev polynomials.

    Chebyshev polynomials of the first kind (T_n) map a cosine input to
    its *n*-th harmonic: if ``x = cos(theta)`` then ``T_n(x) =
    cos(n * theta)``.  This lets you surgically inject a single harmonic
    -- e.g. order 2 on a sub-bass note makes it audible on laptop
    speakers without changing the fundamental.

    Uses the recurrence T_0 = 1, T_1 = x, T_n = 2*x*T_{n-1} - T_{n-2}.

    Parameters
    ----------
    x:
        Input signal array (ideally normalised to [-1, 1]).
    order:
        Chebyshev polynomial order.  2 = 2nd harmonic, 3 = 3rd, etc.

    Returns
    -------
    AudioArray
        Signal containing the requested harmonic.
    """
    if order < 0:
        raise ValueError(f"order must be non-negative, got {order}")

    t_prev2: AudioArray = np.ones_like(x)   # T_0
    if order == 0:
        return t_prev2

    t_prev1: AudioArray = x.copy()           # T_1
    if order == 1:
        return t_prev1

    t_n = t_prev1  # keeps the linter happy; overwritten on first iteration
    for _ in range(2, order + 1):
        t_n = 2.0 * x * t_prev1 - t_prev2
        t_prev2 = t_prev1
        t_prev1 = t_n

    return t_n


# ---------------------------------------------------------------------------
# Oversampling wrapper
# ---------------------------------------------------------------------------


def oversample_process(
    audio: AudioArray,
    process_fn: Callable[[AudioArray], AudioArray],
    factor: int = 4,
    sample_rate: int = 44100,
) -> AudioArray:
    """Apply a waveshaping function at a higher sample rate to suppress aliasing.

    Non-linear waveshapers create new harmonics that can exceed the
    Nyquist frequency and fold back as aliasing artefacts.  By
    up-sampling first, shaping, low-pass filtering, and down-sampling we
    keep the new harmonics clean.

    Parameters
    ----------
    audio:
        Input signal at *sample_rate*.
    process_fn:
        Any waveshaping callable (e.g. ``soft_clip``, ``tube_saturation``).
    factor:
        Oversampling factor (2, 4, 8 ...).
    sample_rate:
        Original sample rate in Hz.

    Returns
    -------
    AudioArray
        Processed signal at the original sample rate and length.
    """
    # --- upsample -----------------------------------------------------------
    upsampled = scipy_signal.resample_poly(audio, up=factor, down=1).astype(
        np.float32
    )

    # --- apply waveshaping at the higher rate --------------------------------
    shaped = process_fn(upsampled)

    # --- anti-alias lowpass at original Nyquist -----------------------------
    nyquist = sample_rate / 2.0
    oversampled_rate = sample_rate * factor
    normalised_cutoff = nyquist / (oversampled_rate / 2.0)

    sos = scipy_signal.butter(8, normalised_cutoff, btype="low", output="sos")
    filtered = scipy_signal.sosfilt(sos, shaped).astype(np.float32)

    # --- downsample back to original rate -----------------------------------
    downsampled = scipy_signal.resample_poly(filtered, up=1, down=factor).astype(
        np.float32
    )

    # Ensure output length matches input length (resample_poly can differ by
    # a sample due to rounding).
    if len(downsampled) > len(audio):
        downsampled = downsampled[: len(audio)]
    elif len(downsampled) < len(audio):
        downsampled = np.pad(
            downsampled, (0, len(audio) - len(downsampled)), mode="constant"
        ).astype(np.float32)

    return downsampled


# ---------------------------------------------------------------------------
# Multiband distortion
# ---------------------------------------------------------------------------


def _linkwitz_riley_split(
    audio: AudioArray,
    cutoff: float,
    sample_rate: int,
) -> tuple[AudioArray, AudioArray]:
    """Split *audio* into low and high bands at *cutoff* Hz.

    Uses a Linkwitz-Riley 4th-order (LR4 / 24 dB/oct) crossover:
    a 2nd-order Butterworth applied twice (forward only via sosfilt).
    """
    normalised = cutoff / (sample_rate / 2.0)
    # Clamp to valid range for the digital filter.
    normalised = min(max(normalised, 1e-6), 1.0 - 1e-6)

    sos_lp = scipy_signal.butter(2, normalised, btype="low", output="sos")
    sos_hp = scipy_signal.butter(2, normalised, btype="high", output="sos")

    # Apply twice for LR4 (24 dB/oct, flat summed magnitude).
    low = scipy_signal.sosfilt(sos_lp, audio)
    low = scipy_signal.sosfilt(sos_lp, low).astype(np.float32)

    high = scipy_signal.sosfilt(sos_hp, audio)
    high = scipy_signal.sosfilt(sos_hp, high).astype(np.float32)

    return low, high


# Maps user-facing type strings to (function, kwarg-name-for-drive) pairs.
_DIST_TYPE_MAP: dict[str, tuple[Callable[..., AudioArray], str]] = {
    "soft_clip": (soft_clip, "drive"),
    "hard_clip": (hard_clip, "threshold"),
    "tube": (tube_saturation, "drive"),
    "foldback": (foldback_distortion, "threshold"),
}


def multiband_distortion(
    audio: AudioArray,
    sample_rate: int = 44100,
    sub_drive: float = 1.5,
    mid_drive: float = 8.0,
    top_drive: float = 4.0,
    sub_type: str = "tube",
    mid_type: str = "soft_clip",
    top_type: str = "hard_clip",
    crossover_low: float = 80.0,
    crossover_high: float = 400.0,
) -> AudioArray:
    """Three-band distortion with independent type and drive per band.

    Splits the signal at *crossover_low* and *crossover_high* Hz using
    Linkwitz-Riley crossovers and applies a different distortion
    algorithm to each band before summing them back together.

    Default settings are tuned for heavy dubstep bass: gentle tube
    saturation on the sub to add audible harmonics without muddying,
    heavy soft-clip on the mids for the aggressive growl, and moderate
    hard-clip on the top for presence and bite.

    Parameters
    ----------
    audio:
        Input signal.
    sample_rate:
        Sample rate in Hz.
    sub_drive, mid_drive, top_drive:
        Drive / threshold amount for each band.
    sub_type, mid_type, top_type:
        Distortion algorithm name for each band (see ``apply_distortion``).
    crossover_low:
        Low crossover frequency in Hz (sub | mid boundary).
    crossover_high:
        High crossover frequency in Hz (mid | top boundary).

    Returns
    -------
    AudioArray
        Distorted signal.
    """
    # --- split into three bands ---------------------------------------------
    low, high = _linkwitz_riley_split(audio, crossover_low, sample_rate)
    mid, top = _linkwitz_riley_split(high, crossover_high, sample_rate)

    # --- per-band distortion ------------------------------------------------
    def _apply_band(band: AudioArray, dist_type: str, amount: float) -> AudioArray:
        fn, kwarg = _DIST_TYPE_MAP[dist_type]
        return fn(band, **{kwarg: amount})

    sub_out = _apply_band(low, sub_type, sub_drive)
    mid_out = _apply_band(mid, mid_type, mid_drive)
    top_out = _apply_band(top, top_type, top_drive)

    # --- recombine ----------------------------------------------------------
    return (sub_out + mid_out + top_out).astype(np.float32)


# ---------------------------------------------------------------------------
# Distortion type dispatcher
# ---------------------------------------------------------------------------

# Extended map including Chebyshev shortcuts.
_DISPATCH_MAP: dict[str, Callable[[AudioArray, float], AudioArray]] = {
    "soft_clip": lambda x, d: soft_clip(x, drive=d),
    "hard_clip": lambda x, d: hard_clip(x, threshold=d),
    "tube": lambda x, d: tube_saturation(x, drive=d),
    "foldback": lambda x, d: foldback_distortion(x, threshold=d),
    "chebyshev_3": lambda x, _d: chebyshev_harmonic(x, order=3),
    "chebyshev_5": lambda x, _d: chebyshev_harmonic(x, order=5),
}


def cascade_distortion(
    audio: AudioArray,
    sample_rate: int = 44100,
    stages: int = 3,
) -> AudioArray:
    """Cascaded multi-stage distortion for extreme heaviness.

    Each stage applies a different distortion algorithm with increasing
    aggression, separated by band-splitting so the sub stays clean while
    the mids and tops get progressively destroyed.  This is the sound of
    a Korn guitar tone or a Skrillex bass drop -- multiple gain stages
    stacked until the signal is a wall of harmonics.

    Parameters
    ----------
    audio:
        Input signal.
    sample_rate:
        Sample rate in Hz.
    stages:
        Number of distortion passes (1--5).  Each stage adds more
        harmonic density.  3 = heavy, 5 = absolutely crushed.

    Returns
    -------
    AudioArray
        Extremely distorted signal.
    """
    stages = max(1, min(stages, 5))
    x = audio.astype(np.float64)

    for s in range(stages):
        # Progressive drive: each stage hits harder
        drive_mult = 1.0 + s * 1.5

        # Split into bands so sub stays clean
        low, high = _linkwitz_riley_split(x.astype(np.float32), 100.0, sample_rate)
        mid, top = _linkwitz_riley_split(high, 500.0, sample_rate)

        # Sub: gentle tube warmth only
        sub_out = tube_saturation(low, drive=1.5)

        # Mids: alternate between soft_clip and foldback each stage
        if s % 2 == 0:
            mid_out = soft_clip(mid * float(drive_mult * 3.0), drive=8.0 + s * 4.0)
        else:
            mid_out = foldback_distortion(mid * float(drive_mult * 2.0), threshold=0.3)

        # Tops: hard clip for presence and sizzle
        top_out = hard_clip(top * float(drive_mult * 2.0), threshold=0.4 - s * 0.05)

        # Recombine with mid emphasis
        x = (
            sub_out.astype(np.float64) * 0.9
            + mid_out.astype(np.float64) * 1.3
            + top_out.astype(np.float64) * 0.8
        )

        # Inter-stage saturation to glue it together
        x = np.tanh(x * 1.5) / np.tanh(1.5)

    return x.astype(np.float32)


def apply_distortion(
    audio: AudioArray,
    dist_type: str = "soft_clip",
    drive: float = 4.0,
    oversample: int = 4,
    sample_rate: int = 44100,
) -> AudioArray:
    """Apply a named distortion type with oversampling.

    Parameters
    ----------
    audio:
        Input signal.
    dist_type:
        One of ``"soft_clip"``, ``"hard_clip"``, ``"tube"``,
        ``"foldback"``, ``"chebyshev_3"``, ``"chebyshev_5"``.
    drive:
        Drive / threshold amount forwarded to the chosen algorithm.
    oversample:
        Oversampling factor (1 = no oversampling).
    sample_rate:
        Original sample rate in Hz.

    Returns
    -------
    AudioArray
        Distorted signal at the original sample rate.

    Raises
    ------
    ValueError
        If *dist_type* is not recognised.
    """
    if dist_type not in _DISPATCH_MAP:
        raise ValueError(
            f"Unknown distortion type {dist_type!r}. "
            f"Available: {sorted(_DISPATCH_MAP)}"
        )

    dist_fn = _DISPATCH_MAP[dist_type]
    process_fn: Callable[[AudioArray], AudioArray] = lambda x: dist_fn(x, drive)

    if oversample > 1:
        return oversample_process(audio, process_fn, factor=oversample, sample_rate=sample_rate)

    return process_fn(audio)
