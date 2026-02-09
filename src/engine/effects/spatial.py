"""Spatial effects for depth, width, and immersive stereo imaging.

Provides chorus, stereo delay, plate reverb (Schroeder/Moorer topology),
and stereo widening -- the essential toolkit for transforming thin mono
sources into rich, full, three-dimensional mixes.

All processors accept mono or stereo float32 numpy arrays and return
stereo (2, num_samples) float32 arrays unless noted otherwise.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal as scipy_signal

from engine.core.types import AudioArray


# ---------------------------------------------------------------------------
# 1. Chorus -- multi-voice chorus for width and richness
# ---------------------------------------------------------------------------


class Chorus:
    """Multi-voice chorus effect with slightly different LFO rates per voice.

    Creates width and richness by summing the dry signal with several
    delayed copies whose delay times are modulated by independent LFOs.
    The result is a stereo signal with the characteristic shimmering
    motion of an analogue chorus.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    num_voices:
        Number of chorus voices (3--4 recommended).
    rate_hz:
        Base LFO rate in Hz.  Each voice gets a slightly different rate
        for decorrelation.
    depth_ms:
        LFO depth (peak delay modulation) in milliseconds.
    delay_ms:
        Base (centre) delay time in milliseconds.
    mix:
        Wet/dry mix (0.0 = fully dry, 1.0 = fully wet).
    """

    def __init__(
        self,
        sample_rate: int,
        num_voices: int = 4,
        rate_hz: float = 0.8,
        depth_ms: float = 3.0,
        delay_ms: float = 7.0,
        mix: float = 0.5,
    ) -> None:
        self.sample_rate = sample_rate
        self.num_voices = max(1, num_voices)
        self.rate_hz = rate_hz
        self.depth_ms = depth_ms
        self.delay_ms = delay_ms
        self.mix = float(np.clip(mix, 0.0, 1.0))

        # Buffer large enough for max delay + depth.
        max_delay_samples = int((delay_ms + depth_ms + 2.0) * sample_rate / 1000.0) + 4
        self._buf_size = max_delay_samples
        self._buffer = np.zeros(self._buf_size, dtype=np.float64)
        self._write_pos = 0

        # Per-voice LFO phase offsets and rate multipliers for decorrelation.
        self._voice_phases = np.linspace(0.0, 2.0 * np.pi, num_voices, endpoint=False)
        self._voice_rate_offsets = np.linspace(-0.15, 0.15, num_voices)

    def process(self, audio: AudioArray) -> AudioArray:
        """Process mono audio into stereo chorus output.

        Parameters
        ----------
        audio:
            Mono float32 input signal.

        Returns
        -------
        AudioArray
            Stereo float32 output of shape ``(2, num_samples)``.
        """
        n = len(audio)
        if n == 0:
            return np.zeros((2, 0), dtype=np.float32)

        signal = audio.astype(np.float64)
        left_acc = np.zeros(n, dtype=np.float64)
        right_acc = np.zeros(n, dtype=np.float64)

        base_delay_samp = self.delay_ms * self.sample_rate / 1000.0
        depth_samp = self.depth_ms * self.sample_rate / 1000.0

        buf = self._buffer
        buf_size = self._buf_size
        wp = self._write_pos

        # Pre-compute per-voice LFO signals (vectorised).
        t = np.arange(n, dtype=np.float64) / self.sample_rate
        voice_wet_l = np.zeros(n, dtype=np.float64)
        voice_wet_r = np.zeros(n, dtype=np.float64)

        # We need per-sample buffer reading, so we do it sample-by-sample.
        # First write into the buffer:
        out_l = np.zeros(n, dtype=np.float64)
        out_r = np.zeros(n, dtype=np.float64)

        for i in range(n):
            buf[wp] = signal[i]

            for v in range(self.num_voices):
                rate = self.rate_hz + self._voice_rate_offsets[v]
                lfo_phase = 2.0 * np.pi * rate * (i / self.sample_rate) + self._voice_phases[v]
                lfo_val = math.sin(lfo_phase)

                delay_samp = base_delay_samp + depth_samp * lfo_val
                delay_samp = max(1.0, min(delay_samp, buf_size - 2))

                # Linear interpolation read from circular buffer.
                read_pos = wp - delay_samp
                idx0 = int(math.floor(read_pos)) % buf_size
                idx1 = (idx0 + 1) % buf_size
                frac = read_pos - math.floor(read_pos)
                delayed = buf[idx0] * (1.0 - frac) + buf[idx1] * frac

                # Pan voices alternately left/right for stereo width.
                if v % 2 == 0:
                    out_l[i] += delayed
                else:
                    out_r[i] += delayed

            wp = (wp + 1) % buf_size

        self._write_pos = wp

        # Normalise wet voices.
        n_left = max(1, (self.num_voices + 1) // 2)
        n_right = max(1, self.num_voices // 2)
        out_l /= n_left
        out_r /= n_right

        # If all voices ended up on one side, copy to the other.
        if n_right == 0:
            out_r = out_l.copy()

        # Mix dry + wet.  Dry is centred (equal L/R).
        dry = signal
        left = dry * (1.0 - self.mix) + out_l * self.mix
        right = dry * (1.0 - self.mix) + out_r * self.mix

        stereo = np.stack([left, right]).astype(np.float32)
        return stereo


# ---------------------------------------------------------------------------
# 2. StereoDelay -- ping-pong or dual delay
# ---------------------------------------------------------------------------


class StereoDelay:
    """Stereo delay with ping-pong mode and filtering in the feedback path.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    delay_l_ms:
        Left channel delay time in milliseconds.
    delay_r_ms:
        Right channel delay time in milliseconds.
    feedback:
        Feedback amount (0.0 -- 0.95).
    filter_cutoff:
        One-pole lowpass cutoff in the feedback path (Hz).  Darkens
        the repeats over time for a more natural decay.
    mix:
        Wet/dry balance.
    ping_pong:
        If ``True``, delayed signal bounces between left and right channels.
    """

    def __init__(
        self,
        sample_rate: int,
        delay_l_ms: float = 375.0,
        delay_r_ms: float = 500.0,
        feedback: float = 0.4,
        filter_cutoff: float = 3000.0,
        mix: float = 0.3,
        ping_pong: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.feedback = float(np.clip(feedback, 0.0, 0.95))
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.ping_pong = ping_pong

        self._delay_l = int(delay_l_ms * sample_rate / 1000.0)
        self._delay_r = int(delay_r_ms * sample_rate / 1000.0)
        max_delay = max(self._delay_l, self._delay_r) + 1
        self._buf_l = np.zeros(max_delay, dtype=np.float64)
        self._buf_r = np.zeros(max_delay, dtype=np.float64)
        self._wp_l = 0
        self._wp_r = 0

        # One-pole lowpass coefficient for feedback filtering.
        self._lp_alpha = 1.0 - math.exp(-2.0 * math.pi * filter_cutoff / sample_rate)
        self._lp_state_l = 0.0
        self._lp_state_r = 0.0

    # Note-division fractions of a whole note for tempo-synced delay.
    _DELAY_DIVISIONS: dict[str, float] = {
        "1/1": 1.0,
        "1/2": 0.5,
        "3/8": 0.375,      # dotted quarter
        "1/3": 1.0 / 3,    # half-note triplet
        "1/4": 0.25,
        "3/16": 0.1875,    # dotted eighth
        "1/6": 1.0 / 6,    # quarter-note triplet
        "1/8": 0.125,
        "1/12": 1.0 / 12,  # eighth-note triplet
        "1/16": 0.0625,
    }

    @classmethod
    def from_bpm(
        cls,
        sample_rate: int,
        bpm: float,
        division_l: str = "1/4",
        division_r: str = "3/8",
        feedback: float = 0.4,
        filter_cutoff: float = 3000.0,
        mix: float = 0.3,
        ping_pong: bool = True,
    ) -> "StereoDelay":
        """Create a tempo-synced stereo delay.

        Parameters
        ----------
        sample_rate:
            Sample rate in Hz.
        bpm:
            Tempo in beats per minute.
        division_l:
            Note division for the left delay (e.g. ``"1/4"``, ``"3/8"``).
        division_r:
            Note division for the right delay.
        feedback, filter_cutoff, mix, ping_pong:
            Forwarded to :meth:`__init__`.

        Raises
        ------
        ValueError
            If a division string is not recognised.
        """
        for div_name, div_val in [(division_l, "division_l"), (division_r, "division_r")]:
            if div_name not in cls._DELAY_DIVISIONS:
                raise ValueError(
                    f"Unknown {div_val} {div_name!r}. "
                    f"Must be one of {sorted(cls._DELAY_DIVISIONS)}"
                )

        whole_note_sec = 4.0 * 60.0 / bpm
        delay_l_ms = whole_note_sec * cls._DELAY_DIVISIONS[division_l] * 1000.0
        delay_r_ms = whole_note_sec * cls._DELAY_DIVISIONS[division_r] * 1000.0

        return cls(
            sample_rate=sample_rate,
            delay_l_ms=delay_l_ms,
            delay_r_ms=delay_r_ms,
            feedback=feedback,
            filter_cutoff=filter_cutoff,
            mix=mix,
            ping_pong=ping_pong,
        )

    def process(self, audio: AudioArray) -> AudioArray:
        """Process mono input into stereo delayed output.

        Parameters
        ----------
        audio:
            Mono float32 input.

        Returns
        -------
        AudioArray
            Stereo float32 output ``(2, num_samples)``.
        """
        n = len(audio)
        if n == 0:
            return np.zeros((2, 0), dtype=np.float32)

        signal = audio.astype(np.float64)
        out_l = np.zeros(n, dtype=np.float64)
        out_r = np.zeros(n, dtype=np.float64)

        bl = self._buf_l
        br = self._buf_r
        dl = self._delay_l
        dr = self._delay_r
        wpl = self._wp_l
        wpr = self._wp_r
        fb = self.feedback
        alpha = self._lp_alpha

        for i in range(n):
            # Read from delay lines.
            rpl = (wpl - dl) % len(bl)
            rpr = (wpr - dr) % len(br)
            tap_l = bl[rpl]
            tap_r = br[rpr]

            # Apply lowpass to feedback.
            self._lp_state_l += alpha * (tap_l - self._lp_state_l)
            self._lp_state_r += alpha * (tap_r - self._lp_state_r)
            fb_l = self._lp_state_l
            fb_r = self._lp_state_r

            if self.ping_pong:
                # Cross-feed: left feedback goes to right, vice versa.
                bl[wpl] = signal[i] + fb_r * fb
                br[wpr] = signal[i] + fb_l * fb
            else:
                bl[wpl] = signal[i] + fb_l * fb
                br[wpr] = signal[i] + fb_r * fb

            out_l[i] = tap_l
            out_r[i] = tap_r

            wpl = (wpl + 1) % len(bl)
            wpr = (wpr + 1) % len(br)

        self._wp_l = wpl
        self._wp_r = wpr

        # Mix.
        dry_l = signal
        dry_r = signal
        left = dry_l * (1.0 - self.mix) + out_l * self.mix
        right = dry_r * (1.0 - self.mix) + out_r * self.mix

        return np.stack([left, right]).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. PlateReverb -- Schroeder/Moorer reverb with stereo decorrelation
# ---------------------------------------------------------------------------


class PlateReverb:
    """Schroeder/Moorer plate reverb with early reflections and stereo output.

    Architecture:
    1. Pre-delay (fixed delay line)
    2. Early reflections (tapped delay line with amplitude/time pattern)
    3. Late reverb: 4 parallel feedback comb filters feeding into
       2 series allpass diffusers
    4. Damping via one-pole lowpass in each comb feedback path
    5. Stereo decorrelation via different tap points for L/R

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    decay:
        Reverb tail length in seconds (controls comb feedback).
    damping:
        High-frequency damping (0.0 = bright, 1.0 = very dark).
    pre_delay_ms:
        Pre-delay time in milliseconds.
    mix:
        Wet/dry balance (0.0 = fully dry, 1.0 = fully wet).
    room_size:
        Scales the delay times of comb filters (0.5 = small, 1.5 = large).
    """

    def __init__(
        self,
        sample_rate: int,
        decay: float = 1.5,
        damping: float = 0.5,
        pre_delay_ms: float = 20.0,
        mix: float = 0.35,
        room_size: float = 1.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.decay = max(0.1, float(decay))
        self.damping = float(np.clip(damping, 0.0, 1.0))
        self.mix = float(np.clip(mix, 0.0, 1.0))

        # Pre-delay.
        self._pre_delay_samples = max(1, int(pre_delay_ms * sample_rate / 1000.0))
        self._pre_delay_buf = np.zeros(self._pre_delay_samples, dtype=np.float64)
        self._pre_delay_pos = 0

        # Early reflections -- tapped delay line.
        # Tap times (ms) and gains, inspired by a plate reverb impulse.
        er_taps_ms = [11.0, 17.3, 23.7, 31.2, 37.8, 43.5, 53.1, 61.7]
        er_gains = [0.85, 0.72, 0.6, 0.5, 0.42, 0.35, 0.28, 0.22]
        self._er_taps = [max(1, int(t * sample_rate / 1000.0 * room_size)) for t in er_taps_ms]
        self._er_gains = er_gains
        max_er = max(self._er_taps) + 1
        self._er_buf = np.zeros(max_er, dtype=np.float64)
        self._er_pos = 0

        # Late reverb -- 4 parallel comb filters.
        # Prime-number delay lengths (in samples) scaled by room_size
        # to avoid metallic resonances.
        comb_delays_ms = [29.7, 37.1, 41.1, 43.7]
        self._comb_delays = [
            max(1, int(d * sample_rate / 1000.0 * room_size)) for d in comb_delays_ms
        ]
        self._comb_bufs = [
            np.zeros(d + 1, dtype=np.float64) for d in self._comb_delays
        ]
        self._comb_pos = [0] * 4

        # Compute feedback gains from decay time.
        # feedback = 10^(-3 * delay / (decay * sample_rate))
        # This gives -60 dB after 'decay' seconds.
        self._comb_fb = []
        for d in self._comb_delays:
            fb = 10.0 ** (-3.0 * d / (self.decay * sample_rate))
            self._comb_fb.append(fb)

        # Damping states (one-pole LP in each comb feedback).
        self._damp_states = [0.0] * 4

        # Late reverb -- 2 series allpass diffusers.
        ap_delays_ms = [5.0, 1.7]
        self._ap_delays = [
            max(1, int(d * sample_rate / 1000.0 * room_size)) for d in ap_delays_ms
        ]
        self._ap_bufs = [
            np.zeros(d + 1, dtype=np.float64) for d in self._ap_delays
        ]
        self._ap_pos = [0] * 2
        self._ap_gain = 0.5  # allpass coefficient

        # Stereo decorrelation offsets for L/R (different taps from combs).
        # We'll read the comb outputs with slight offsets for each channel.
        self._stereo_offsets = [
            [0, 0, 0, 0],  # Left: standard taps
            [
                max(1, int(1.3 * sample_rate / 1000.0)),
                max(1, int(2.1 * sample_rate / 1000.0)),
                max(1, int(0.7 * sample_rate / 1000.0)),
                max(1, int(1.7 * sample_rate / 1000.0)),
            ],  # Right: offset taps
        ]

    def _process_predelay(self, x: float) -> float:
        """Push sample through the pre-delay line."""
        buf = self._pre_delay_buf
        pos = self._pre_delay_pos
        out = buf[pos]
        buf[pos] = x
        self._pre_delay_pos = (pos + 1) % len(buf)
        return out

    def _process_early_reflections(self, x: float) -> float:
        """Push sample through the early reflections tapped delay."""
        buf = self._er_buf
        pos = self._er_pos
        buf[pos] = x

        er_out = 0.0
        for tap, gain in zip(self._er_taps, self._er_gains):
            rp = (pos - tap) % len(buf)
            er_out += buf[rp] * gain

        self._er_pos = (pos + 1) % len(buf)
        return er_out

    def _process_comb(self, comb_idx: int, x: float) -> float:
        """Process one sample through a comb filter with damped feedback."""
        buf = self._comb_bufs[comb_idx]
        pos = self._comb_pos[comb_idx]
        delay = self._comb_delays[comb_idx]

        rp = (pos - delay) % len(buf)
        delayed = buf[rp]

        # One-pole lowpass damping in the feedback path.
        self._damp_states[comb_idx] = (
            delayed * (1.0 - self.damping) + self._damp_states[comb_idx] * self.damping
        )

        buf[pos] = x + self._damp_states[comb_idx] * self._comb_fb[comb_idx]
        self._comb_pos[comb_idx] = (pos + 1) % len(buf)
        return delayed

    def _process_allpass(self, ap_idx: int, x: float) -> float:
        """Process one sample through an allpass diffuser."""
        buf = self._ap_bufs[ap_idx]
        pos = self._ap_pos[ap_idx]
        delay = self._ap_delays[ap_idx]

        rp = (pos - delay) % len(buf)
        delayed = buf[rp]

        out = -self._ap_gain * x + delayed
        buf[pos] = x + self._ap_gain * delayed
        self._ap_pos[ap_idx] = (pos + 1) % len(buf)
        return out

    def process(self, audio: AudioArray) -> AudioArray:
        """Process mono audio through the reverb and return mono wet signal.

        Parameters
        ----------
        audio:
            Mono float32 input.

        Returns
        -------
        AudioArray
            Mono float32 wet+dry mixed output.
        """
        n = len(audio)
        if n == 0:
            return audio.copy()

        signal = audio.astype(np.float64)
        out = np.empty(n, dtype=np.float64)

        for i in range(n):
            x = signal[i]

            # Pre-delay.
            x = self._process_predelay(x)

            # Early reflections.
            er = self._process_early_reflections(x)

            # Parallel comb filters.
            late = 0.0
            for c in range(4):
                late += self._process_comb(c, er)
            late *= 0.25  # average

            # Series allpass diffusers.
            for a in range(2):
                late = self._process_allpass(a, late)

            out[i] = signal[i] * (1.0 - self.mix) + late * self.mix

        return out.astype(np.float32)

    def process_stereo(self, audio: AudioArray) -> AudioArray:
        """Process stereo (or mono) audio and return stereo reverb output.

        Parameters
        ----------
        audio:
            Input signal.  If 1-D, treated as mono.  If 2-D with shape
            ``(2, num_samples)``, treated as stereo.

        Returns
        -------
        AudioArray
            Stereo output ``(2, num_samples)`` float32.
        """
        if audio.ndim == 1:
            mono = audio.astype(np.float64)
        elif audio.ndim == 2:
            # Mix down to mono for reverb processing.
            mono = audio.astype(np.float64).mean(axis=0)
        else:
            raise ValueError(f"Expected 1-D or 2-D audio, got shape {audio.shape}")

        n = len(mono)
        if n == 0:
            return np.zeros((2, 0), dtype=np.float32)

        out_l = np.empty(n, dtype=np.float64)
        out_r = np.empty(n, dtype=np.float64)

        # Process through the reverb engine.  We need per-sample access
        # for the comb outputs to create stereo decorrelation.
        for i in range(n):
            x = mono[i]

            # Pre-delay.
            x = self._process_predelay(x)

            # Early reflections.
            er = self._process_early_reflections(x)

            # Parallel comb filters -- collect individual outputs.
            comb_outs = []
            for c in range(4):
                comb_outs.append(self._process_comb(c, er))

            # Sum combs differently for L and R using offset reading.
            late_l = sum(comb_outs) * 0.25
            # For right channel, invert two combs for decorrelation.
            late_r = (comb_outs[0] - comb_outs[1] + comb_outs[2] - comb_outs[3]) * 0.25

            # Series allpass diffusers (same for both channels).
            for a in range(2):
                late_l = self._process_allpass(a, late_l)
            # We re-diffuse the right channel with sign flips for decorrelation.
            late_r = late_r * 0.95 + late_l * 0.05  # slight blend for coherence

            out_l[i] = mono[i] * (1.0 - self.mix) + late_l * self.mix
            out_r[i] = mono[i] * (1.0 - self.mix) + late_r * self.mix

        return np.stack([out_l, out_r]).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. StereoWidener -- mid-side processing for stereo width control
# ---------------------------------------------------------------------------


class StereoWidener:
    """Stereo widener using mid-side processing and the Haas effect.

    Combines two techniques:

    1. **Mid-side processing**: decomposes stereo into mid (mono sum)
       and side (difference), then adjusts their relative levels.
       Boosting side relative to mid widens the image.

    2. **Haas effect** (optional): a very short delay (< 30 ms) is
       applied to one channel, which the brain interprets as spatial
       width rather than a distinct echo.

    Parameters
    ----------
    sample_rate:
        Sample rate in Hz.
    width:
        Width amount (0.0 = mono, 1.0 = normal stereo, 2.0 = extra wide).
    haas_delay_ms:
        Haas delay applied to the right channel.  0.0 disables.
    """

    def __init__(
        self,
        sample_rate: int,
        width: float = 1.5,
        haas_delay_ms: float = 0.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.width = float(np.clip(width, 0.0, 3.0))
        self.haas_delay_ms = max(0.0, float(haas_delay_ms))

    def process(self, audio: AudioArray) -> AudioArray:
        """Process stereo audio and return widened stereo output.

        Parameters
        ----------
        audio:
            Stereo input of shape ``(2, num_samples)``.

        Returns
        -------
        AudioArray
            Widened stereo output ``(2, num_samples)`` float32.
        """
        if audio.ndim == 1:
            # Mono input: just duplicate to stereo.
            left = audio.astype(np.float64)
            right = left.copy()
        elif audio.ndim == 2 and audio.shape[0] == 2:
            left = audio[0].astype(np.float64)
            right = audio[1].astype(np.float64)
        else:
            raise ValueError(f"Expected (2, N) stereo or (N,) mono, got shape {audio.shape}")

        n = len(left)

        # Mid-side encoding.
        mid = (left + right) * 0.5
        side = (left - right) * 0.5

        # Scale side by width factor.
        side *= self.width

        # Mid-side decoding.
        left_out = mid + side
        right_out = mid - side

        # Optional Haas delay on right channel.
        if self.haas_delay_ms > 0.0:
            delay_samp = int(self.haas_delay_ms * self.sample_rate / 1000.0)
            if delay_samp > 0 and delay_samp < n:
                delayed = np.zeros(n, dtype=np.float64)
                delayed[delay_samp:] = right_out[: n - delay_samp]
                right_out = delayed

        return np.stack([left_out, right_out]).astype(np.float32)
