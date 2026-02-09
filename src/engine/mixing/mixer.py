"""NumPy-based multi-track mixer with gain staging and sidechain compression.

Provides a :class:`Mixer` that accumulates :class:`Track` objects and
renders them to a stereo :class:`AudioBuffer` using equal-power panning,
solo/mute logic, and optional sidechain compression.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal

from engine.core.config import EngineConfig
from engine.core.types import AudioArray, AudioBuffer


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def db_to_linear(db: float) -> float:
    """Convert a decibel value to a linear amplitude multiplier.

    >>> db_to_linear(0.0)
    1.0
    """
    return 10.0 ** (db / 20.0)


def linear_to_db(linear: float) -> float:
    """Convert a linear amplitude multiplier to decibels.

    Returns ``-inf`` when *linear* is zero.

    >>> linear_to_db(1.0)
    0.0
    """
    if linear <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(linear)


def normalize(audio: AudioBuffer, target_db: float = -1.0) -> AudioBuffer:
    """Peak-normalize *audio* so the loudest sample reaches *target_db*.

    Parameters
    ----------
    audio:
        The audio buffer to normalize.
    target_db:
        Desired peak level in dBFS (default ``-1.0``).

    Returns
    -------
    AudioBuffer
        A new buffer with normalized audio data.
    """
    peak = float(np.max(np.abs(audio.data)))
    if peak == 0.0:
        return AudioBuffer(data=audio.data.copy(), sample_rate=audio.sample_rate)

    target_linear = db_to_linear(target_db)
    gain = target_linear / peak
    normalized: AudioArray = (audio.data * gain).astype(np.float32)
    return AudioBuffer(data=normalized, sample_rate=audio.sample_rate)


def pad_to_length(audio: AudioBuffer, target_samples: int) -> AudioBuffer:
    """Zero-pad or truncate *audio* to exactly *target_samples*.

    Parameters
    ----------
    audio:
        Source audio buffer.
    target_samples:
        Desired number of samples (last axis).

    Returns
    -------
    AudioBuffer
        A new buffer with the adjusted length.
    """
    current = audio.num_samples

    if current == target_samples:
        return AudioBuffer(data=audio.data.copy(), sample_rate=audio.sample_rate)

    if current > target_samples:
        # Truncate
        if audio.data.ndim == 1:
            trimmed = audio.data[:target_samples].copy()
        else:
            trimmed = audio.data[:, :target_samples].copy()
        return AudioBuffer(data=trimmed, sample_rate=audio.sample_rate)

    # Pad with zeros
    pad_amount = target_samples - current
    if audio.data.ndim == 1:
        padded = np.pad(audio.data, (0, pad_amount), mode="constant").astype(
            np.float32
        )
    else:
        padded = np.pad(
            audio.data, ((0, 0), (0, pad_amount)), mode="constant"
        ).astype(np.float32)
    return AudioBuffer(data=padded, sample_rate=audio.sample_rate)


def mono_below(
    audio: AudioArray,
    sample_rate: int,
    freq: float = 100.0,
) -> AudioArray:
    """Collapse stereo content below *freq* Hz to mono.

    Uses a Linkwitz-Riley (LR4) crossover to split the signal into low
    and high bands.  The low band is summed to mono and recombined with
    the unmodified stereo high band, ensuring club-system mono
    compatibility without losing stereo width above the crossover.

    Parameters
    ----------
    audio:
        Stereo float32 input ``(2, N)``.  Mono input is returned as-is.
    sample_rate:
        Sample rate in Hz.
    freq:
        Crossover frequency in Hz (default 100).

    Returns
    -------
    AudioArray
        Stereo ``(2, N)`` float32 with mono'd low end.
    """
    if audio.ndim != 2 or audio.shape[0] != 2:
        return audio

    nyq = sample_rate / 2.0
    norm_freq = float(np.clip(freq / nyq, 1e-6, 1.0 - 1e-6))

    # LR4: 2nd-order Butterworth applied twice.
    sos_lp = scipy_signal.butter(2, norm_freq, btype="low", output="sos")
    sos_hp = scipy_signal.butter(2, norm_freq, btype="high", output="sos")

    left = audio[0].astype(np.float64)
    right = audio[1].astype(np.float64)

    low_l = scipy_signal.sosfilt(sos_lp, scipy_signal.sosfilt(sos_lp, left))
    low_r = scipy_signal.sosfilt(sos_lp, scipy_signal.sosfilt(sos_lp, right))
    high_l = scipy_signal.sosfilt(sos_hp, scipy_signal.sosfilt(sos_hp, left))
    high_r = scipy_signal.sosfilt(sos_hp, scipy_signal.sosfilt(sos_hp, right))

    low_mono = (low_l + low_r) * 0.5

    out_l = low_mono + high_l
    out_r = low_mono + high_r
    return np.stack([out_l, out_r]).astype(np.float32)


# ---------------------------------------------------------------------------
# Track
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Track:
    """A single track inside a :class:`Mixer`.

    Parameters
    ----------
    name:
        Unique identifier for the track.
    audio:
        The audio content of this track.
    gain_db:
        Track fader level in dB (0.0 = unity).
    pan:
        Stereo pan position from ``-1.0`` (hard left) to ``1.0`` (hard right).
    mute:
        Whether this track is muted.
    solo:
        Whether this track is solo'd.
    """

    name: str
    audio: AudioBuffer
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False


# ---------------------------------------------------------------------------
# Mixer
# ---------------------------------------------------------------------------

class Mixer:
    """Multi-track mixer with gain staging, equal-power panning, and sidechain.

    Parameters
    ----------
    config:
        Engine-wide configuration (sample rate, channels, etc.).
    """

    def __init__(self, config: EngineConfig) -> None:
        self.config: EngineConfig = config
        self._tracks: dict[str, Track] = {}

    # -- track management ------------------------------------------------------

    def add_track(self, track: Track) -> None:
        """Add a :class:`Track` to the mixer.

        If a track with the same name already exists it will be replaced.
        """
        self._tracks[track.name] = track

    def remove_track(self, name: str) -> None:
        """Remove the track identified by *name*.

        Raises
        ------
        KeyError
            If no track with the given name exists.
        """
        del self._tracks[name]

    def set_gain(self, name: str, gain_db: float) -> None:
        """Set the gain of track *name* to *gain_db*.

        Raises
        ------
        KeyError
            If no track with the given name exists.
        """
        self._tracks[name].gain_db = gain_db

    def set_pan(self, name: str, pan: float) -> None:
        """Set the pan of track *name*.

        Parameters
        ----------
        pan:
            ``-1.0`` = hard left, ``0.0`` = center, ``1.0`` = hard right.

        Raises
        ------
        KeyError
            If no track with the given name exists.
        """
        self._tracks[name].pan = pan

    # -- mixdown ---------------------------------------------------------------

    def mixdown(self) -> AudioBuffer:
        """Sum all active tracks to a stereo :class:`AudioBuffer`.

        Equal-power panning law::

            left_gain  = cos(pan * pi/4 + pi/4)
            right_gain = sin(pan * pi/4 + pi/4)

        Solo logic: when *any* track has ``solo=True``, only solo'd (and
        non-muted) tracks are included in the mix.  Muted tracks are always
        excluded.

        Returns
        -------
        AudioBuffer
            Stereo (2, N) float32 buffer at the engine sample rate.
        """
        if not self._tracks:
            silence = np.zeros((2, self.config.buffer_size), dtype=np.float32)
            return AudioBuffer(data=silence, sample_rate=self.config.sample_rate)

        # Determine the longest track to set the mix length.
        max_samples = max(t.audio.num_samples for t in self._tracks.values())

        mix = np.zeros((2, max_samples), dtype=np.float64)

        any_solo = any(t.solo for t in self._tracks.values())

        for track in self._tracks.values():
            # Skip muted tracks always.
            if track.mute:
                continue
            # If any track is solo'd, only include solo'd tracks.
            if any_solo and not track.solo:
                continue

            # Prepare mono source from the track audio.
            data = track.audio.data.astype(np.float64)
            if data.ndim == 1:
                mono = data
            else:
                # Down-mix multi-channel to mono by averaging.
                mono = np.mean(data, axis=0)

            # Pad to mix length if shorter.
            if mono.shape[0] < max_samples:
                mono = np.pad(mono, (0, max_samples - mono.shape[0]), mode="constant")

            # Apply gain.
            linear_gain = db_to_linear(track.gain_db)
            mono = mono * linear_gain

            # Equal-power panning.
            angle = track.pan * (math.pi / 4.0) + (math.pi / 4.0)
            left_gain = math.cos(angle)
            right_gain = math.sin(angle)

            mix[0] += mono * left_gain
            mix[1] += mono * right_gain

        stereo: AudioArray = mix.astype(np.float32)
        return AudioBuffer(data=stereo, sample_rate=self.config.sample_rate)

    # -- sidechain compression -------------------------------------------------

    def apply_sidechain(
        self,
        target: str,
        sidechain_source: str,
        threshold_db: float = -20.0,
        ratio: float = 4.0,
        attack_ms: float = 1.0,
        release_ms: float = 100.0,
    ) -> AudioBuffer:
        """Apply sidechain compression to *target* driven by *sidechain_source*.

        The envelope of the source track modulates the gain of the target
        track, creating the classic "pumping" effect used in electronic music.

        Parameters
        ----------
        target:
            Name of the track to compress.
        sidechain_source:
            Name of the track whose envelope drives the compressor.
        threshold_db:
            Compressor threshold in dB.
        ratio:
            Compression ratio (e.g. 4.0 means 4:1).
        attack_ms:
            Attack time in milliseconds.
        release_ms:
            Release time in milliseconds.

        Returns
        -------
        AudioBuffer
            The processed target audio as a new buffer.

        Raises
        ------
        KeyError
            If either track name is not found.
        """
        target_track = self._tracks[target]
        source_track = self._tracks[sidechain_source]

        sr = self.config.sample_rate

        # Get mono representations.
        target_data = target_track.audio.data.astype(np.float64)
        source_data = source_track.audio.data.astype(np.float64)

        if target_data.ndim > 1:
            target_mono = np.mean(target_data, axis=0)
        else:
            target_mono = target_data.copy()

        if source_data.ndim > 1:
            source_mono = np.mean(source_data, axis=0)
        else:
            source_mono = source_data.copy()

        # Ensure same length.
        length = max(target_mono.shape[0], source_mono.shape[0])
        if target_mono.shape[0] < length:
            target_mono = np.pad(
                target_mono, (0, length - target_mono.shape[0]), mode="constant"
            )
        if source_mono.shape[0] < length:
            source_mono = np.pad(
                source_mono, (0, length - source_mono.shape[0]), mode="constant"
            )

        # Compute envelope of the sidechain source using peak follower.
        attack_coeff = math.exp(-1.0 / (attack_ms * 0.001 * sr))
        release_coeff = math.exp(-1.0 / (release_ms * 0.001 * sr))

        envelope = np.zeros(length, dtype=np.float64)
        abs_source = np.abs(source_mono)
        env_val = 0.0
        for i in range(length):
            sample = abs_source[i]
            if sample > env_val:
                env_val = attack_coeff * env_val + (1.0 - attack_coeff) * sample
            else:
                env_val = release_coeff * env_val + (1.0 - release_coeff) * sample
            envelope[i] = env_val

        # Convert envelope to dB and compute gain reduction.
        threshold_linear = db_to_linear(threshold_db)
        gain_reduction = np.ones(length, dtype=np.float64)

        above_mask = envelope > threshold_linear
        if np.any(above_mask):
            env_db = np.where(
                envelope > 0.0,
                20.0 * np.log10(np.maximum(envelope, 1e-10)),
                -200.0,
            )
            overshoot_db = env_db - threshold_db
            reduction_db = np.where(
                above_mask,
                overshoot_db * (1.0 - 1.0 / ratio),
                0.0,
            )
            gain_reduction = np.power(10.0, -reduction_db / 20.0)

        # Apply gain reduction to target.
        processed = (target_mono * gain_reduction).astype(np.float32)
        return AudioBuffer(data=processed, sample_rate=sr)

    # -- send / return ---------------------------------------------------------

    def create_send(
        self,
        name: str,
        tracks: list[str],
        send_levels: list[float],
        effect: object,
        pre_effect_hp_hz: float | None = None,
        sidechain_source: str | None = None,
        sidechain_depth_db: float = -6.0,
    ) -> Track:
        """Create a send/return bus with an effect and add it as a new track.

        Mixes the specified tracks at the given send levels, optionally
        high-pass filters the mix (to keep low-end out of reverbs), runs
        the result through *effect*, and optionally sidechains the wet
        signal.  The processed audio is added to the mixer as a new track.

        Parameters
        ----------
        name:
            Name for the new send-return track.
        tracks:
            Names of source tracks to feed into the send.
        send_levels:
            Per-track send level in dB (same length as *tracks*).
        effect:
            Any object with a ``.process(audio)`` method (e.g.
            :class:`PlateReverb`, :class:`StereoDelay`, :class:`Chorus`).
        pre_effect_hp_hz:
            If set, apply a highpass filter at this frequency before the
            effect to prevent low-frequency build-up.
        sidechain_source:
            If set, apply sidechain compression to the wet signal driven
            by this track's envelope.
        sidechain_depth_db:
            Compressor threshold for the sidechain (dB).

        Returns
        -------
        Track
            The new send-return track (also added to the mixer).

        Raises
        ------
        ValueError
            If *tracks* and *send_levels* have different lengths.
        KeyError
            If any track name is not found.
        """
        if len(tracks) != len(send_levels):
            raise ValueError("tracks and send_levels must have the same length")

        sr = self.config.sample_rate

        # Mix selected tracks at send levels.
        max_samples = max(self._tracks[t].audio.num_samples for t in tracks)
        send_mix = np.zeros(max_samples, dtype=np.float64)

        for track_name, level in zip(tracks, send_levels):
            track = self._tracks[track_name]
            data = track.audio.data.astype(np.float64)
            mono = np.mean(data, axis=0) if data.ndim > 1 else data
            if len(mono) < max_samples:
                mono = np.pad(mono, (0, max_samples - len(mono)), mode="constant")
            send_mix += mono * db_to_linear(level)

        # Optional highpass before the effect.
        if pre_effect_hp_hz is not None:
            nyq = sr / 2.0
            hp_norm = float(np.clip(pre_effect_hp_hz / nyq, 1e-6, 1.0 - 1e-6))
            sos_hp = scipy_signal.butter(4, hp_norm, btype="high", output="sos")
            send_mix = scipy_signal.sosfilt(sos_hp, send_mix)

        # Run through the effect.
        wet = effect.process(send_mix.astype(np.float32))

        # Optional sidechain on the wet signal.
        if sidechain_source is not None and sidechain_source in self._tracks:
            wet_buf = AudioBuffer(
                data=np.asarray(wet, dtype=np.float32), sample_rate=sr,
            )
            temp_name = f"__send_temp_{name}"
            self._tracks[temp_name] = Track(name=temp_name, audio=wet_buf)
            sc_result = self.apply_sidechain(
                target=temp_name,
                sidechain_source=sidechain_source,
                threshold_db=sidechain_depth_db,
                ratio=4.0,
                attack_ms=1.0,
                release_ms=100.0,
            )
            del self._tracks[temp_name]
            wet = sc_result.data

        send_buf = AudioBuffer(
            data=np.asarray(wet, dtype=np.float32), sample_rate=sr,
        )
        send_track = Track(name=name, audio=send_buf)
        self._tracks[name] = send_track
        return send_track

    # -- export ----------------------------------------------------------------

    def export(self, path: str | Path, format: str = "wav") -> None:
        """Render the current mixdown and write it to *path*.

        Parameters
        ----------
        path:
            Destination file path.
        format:
            Audio format string accepted by :mod:`soundfile`
            (e.g. ``"wav"``, ``"flac"``).
        """
        buf = self.mixdown()
        # soundfile expects shape (samples, channels).
        data = buf.data
        if data.ndim == 2:
            data = data.T
        sf.write(str(path), data, buf.sample_rate, format=format)
